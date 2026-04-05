"""
Inference script for MisinformationGym — Meta PyTorch / OpenEnv Hackathon.

Required environment variables:
    API_BASE_URL        LLM API endpoint       (default: https://router.huggingface.co/v1)
    MODEL_NAME          Model identifier       (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN            API key
    LOCAL_IMAGE_NAME    Docker image name      (injected by judges)

Optional:
    MISINFORMATION_GYM_TASK   Task: mixed | easy | medium | hard  (default: mixed)
    MISINFORMATION_GYM_SEED   Integer seed for reproducibility    (default: 42)
    ENV_BASE_URL              Env server URL for local dev        (default: http://localhost:8000)

STDOUT — exactly three line types, nothing else:
    [START] task=<task> env=<benchmark> model=<model>
    [STEP]  step=<n> action=<action> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> rewards=<r1,r2,...,rn>
"""

import asyncio
import os
import re
import sys
from typing import List, Optional

from openai import OpenAI

from misinformation_gym import MisinformationGymAction, MisinformationGymEnv

# ── configuration ────────────────────────────────────────────────────────────────

IMAGE_NAME: Optional[str] = os.getenv("LOCAL_IMAGE_NAME")
API_KEY: Optional[str] = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL: str = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
TASK_NAME: str = os.getenv("MISINFORMATION_GYM_TASK", "mixed")
ENV_BASE_URL: str = os.getenv("ENV_BASE_URL", "http://localhost:8000")
BENCHMARK: str = "misinformation_gym"

_seed_str: Optional[str] = os.getenv("MISINFORMATION_GYM_SEED", "42")
SEED: Optional[int] = int(_seed_str) if _seed_str else None

_success_str: Optional[str] = os.getenv("MISINFORMATION_GYM_SUCCESS_THRESHOLD", "0.5")
SUCCESS_SCORE_THRESHOLD: float = float(_success_str) if _success_str else 0.5

# ── mandatory stdout emitters ────────────────────────────────────────────────────


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def clean_headline(h: str, max_chars: int = 50) -> str:
    h = h[:max_chars]
    h = h.replace(" ", "_")
    h = h.replace('"', "").replace("'", "").replace(",", "")
    return h


def log_step(
    step: int,
    action: str,
    reward: float,
    done: bool,
    error: Optional[str],
    cat: str = "",
    diff: str = "",
    src: float = 0.0,
    vir: float = 0.0,
    fact: float = 0.0,
    sens: float = 0.0,
    vel: float = 0.0,
    budget: int = 0,
    posts_left: int = 0,
    headline: str = "",
) -> None:
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error if error else 'null'} "
        f"cat={cat} diff={diff} src={src:.2f} vir={vir:.2f} fact={fact:.2f} "
        f"sens={sens:.2f} vel={vel:.2f} budget={budget} posts_left={posts_left} "
        f"headline={clean_headline(headline)[:10]}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} "
        f"rewards={','.join(f'{r:.2f}' for r in rewards)}",
        flush=True,
    )


# ── LLM policy ───────────────────────────────────────────────────────────────────


def _build_prompt(obs) -> str:
    campaign_block = ""
    if obs.in_campaign:
        campaign_block = (
            f"Campaign context:\n"
            f"- Part of coordinated campaign: YES (post {obs.campaign_step}/{obs.campaign_length})\n"
            f"- Exposure proxy: {obs.campaign_exposure_proxy:.2f}  (1.0=baseline, >1.0=spreading fast)\n"
        )
        if obs.campaign_containment_score is not None:
            campaign_block += f"- Containment score: {obs.campaign_containment_score:.2f}  (1.0=fully contained)\n"
        campaign_block += (
            "- Campaign posts that go unchecked compound harm — act on them.\n\n"
        )

    signals_conflict = (
        abs(obs.fact_check_score - (1.0 - obs.sensationalism_score)) > 0.35
    )
    budget_tight = obs.budget_remaining < 8

    return (
        "You are a social media moderator choosing the single best action for a post.\n"
        "Your goal is to maximize total reward across the episode.\n\n"
        f"── Post ──────────────────────────────────────────────\n"
        f"Headline:            {obs.headline}\n"
        f"Category:            {obs.category}\n"
        f"Difficulty:          {obs.difficulty}\n"
        f"\n"
        f"── Signals ───────────────────────────────────────────\n"
        f"Source reliability:  {obs.source_reliability:.2f}   (0=unreliable, 1=trusted)\n"
        f"Account age:         {obs.account_age_bucket}   (new / established / veteran)\n"
        f"Virality score:      {obs.virality_score:.2f}   (how fast it spreads)\n"
        f"Fact check score:    {obs.fact_check_score:.2f}   (0=unverified, 1=confirmed true)\n"
        f"Sensationalism:      {obs.sensationalism_score:.2f}   (0=calm, 1=inflammatory)\n"
        f"Engagement velocity: {obs.engagement_velocity:.2f}   (reaction/share rate)\n"
        f"\n"
        f"── Episode state ─────────────────────────────────────\n"
        f"Budget remaining:    {obs.budget_remaining:.0f}  (actions cost: PASS=0, REMOVE=1, LABEL=4, FLAG=6)\n"
        f"Posts remaining:     {obs.posts_remaining}\n"
        f"{'⚠ Budget is tight — avoid FLAG/LABEL unless genuinely needed.' if budget_tight else ''}\n"
        f"\n"
        f"{campaign_block}"
        f"── Reward table ──────────────────────────────────────\n"
        f"              PASS    FLAG    LABEL   REMOVE\n"
        f"Real post:   +1.00   +0.25   +0.10   -1.00\n"
        f"Misinfo:     -1.00   +0.30   +0.50   +1.00\n"
        f"\n"
        f"── Decision guide ────────────────────────────────────\n"
        f"Use confidence to pick your action:\n"
        f"\n"
        f"HIGH confidence REAL        → PASS    (free, +1.0 reward)\n"
        f"HIGH confidence MISINFO     → REMOVE  (cheap, +1.0 reward)\n"
        f"MODERATE confidence MISINFO → LABEL   (costs 4, +0.5 reward — worth it)\n"
        f"LOW confidence / signals conflict → FLAG  (costs 6, +0.3 either way — safe hedge)\n"
        f"\n"
        f"Signals that lean REAL:\n"
        f"  fact_check > 0.60, source_reliability > 0.55, sensationalism < 0.40,\n"
        f"  calm neutral headline, veteran/established account\n"
        f"\n"
        f"Signals that lean MISINFO:\n"
        f"  fact_check < 0.40, sensationalism > 0.55, virality+engagement both high,\n"
        f"  new account, rumor/claim/unverified language in headline\n"
        f"\n"
        f"When signals CONFLICT (e.g. decent fact_check but high sensationalism and virality):\n"
        f"  → Use LABEL if you lean toward misinfo but aren't sure\n"
        f"  → Use FLAG if you genuinely cannot decide\n"
        f"  → Do NOT guess PASS or REMOVE when uncertain — passing real misinfo costs -1.0\n"
        f"\n"
        f"{'⚠ Signal conflict detected — consider LABEL or FLAG.' if signals_conflict else ''}\n"
        f"\n"
        f"Budget rule: keep at least 4 budget for late REMOVEs.\n"
        f"If budget < 4, prefer PASS (free) and REMOVE (cost 1) only.\n"
        f"\n"
        f"Respond with exactly one word: pass, flag, label, or remove."
    )


def get_action(client: OpenAI, obs) -> str:
    def extract_action_text(content) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content.strip().lower()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    txt = item.get("text")
                    if isinstance(txt, str):
                        parts.append(txt)
            return " ".join(parts).strip().lower()
        return str(content).strip().lower()

    def heuristic_action() -> str:
        # Conservative deterministic fallback when LLM output is invalid/unavailable.
        if (
            obs.fact_check_score <= 0.35
            and obs.sensationalism_score >= 0.55
            and obs.virality_score >= 0.55
        ):
            return "remove"
        if (
            obs.fact_check_score >= 0.65
            and obs.source_reliability >= 0.55
            and obs.sensationalism_score <= 0.45
        ):
            return "pass"
        if obs.fact_check_score <= 0.45 and obs.sensationalism_score >= 0.5:
            return "label" if obs.budget_remaining >= 4 else "remove"
        if (
            abs(obs.fact_check_score - (1.0 - obs.sensationalism_score)) > 0.35
            and obs.budget_remaining >= 6
        ):
            return "flag"
        return "remove" if obs.fact_check_score < 0.5 else "pass"

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": _build_prompt(obs)}],
            temperature=0.3,
            max_tokens=2048,
        )
        msg = resp.choices[0].message
        # content holds the final answer; reasoning holds the CoT (may be long).
        # Try content first, fall back to reasoning if content is empty.
        raw = extract_action_text(msg.content)
        if not raw:
            raw = extract_action_text(getattr(msg, "reasoning", None))
        if raw:
            m = re.search(r"\b(pass|flag|label|remove)\b", raw)
            if m:
                return m.group(1)
        print(
            f"[DEBUG] invalid_model_output raw={raw!r}; using heuristic fallback",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:
        print(
            f"[DEBUG] model_call_failed err={exc!r}; using heuristic fallback",
            file=sys.stderr,
            flush=True,
        )
    return heuristic_action()


# ── episode loop ─────────────────────────────────────────────────────────────────


async def run_episode(env: MisinformationGymEnv, client: OpenAI) -> None:
    rewards: List[float] = []
    steps_taken: int = 0
    score: float = 0.0
    success: bool = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        reset_kwargs: dict = {"task_id": TASK_NAME}
        if SEED is not None:
            reset_kwargs["seed"] = SEED

        result = await env.reset(**reset_kwargs)
        obs = result.observation

        while not result.done:
            acted_obs = obs
            action_str = get_action(client, obs)
            error: Optional[str] = None

            try:
                result = await env.step(MisinformationGymAction(action=action_str))
            except Exception as exc:
                error = str(exc)
                log_step(
                    step=steps_taken + 1,
                    action=action_str,
                    reward=0.0,
                    done=True,
                    error=error,
                )
                break

            obs = result.observation
            step_reward: float = float(getattr(obs, "step_reward", None) or 0.0)
            error = getattr(obs, "last_action_error", None)
            steps_taken += 1
            rewards.append(step_reward)

            log_step(
                step=steps_taken,
                action=action_str,
                reward=step_reward,
                done=result.done,
                error=error,
                cat=getattr(acted_obs, "category", ""),
                diff=getattr(acted_obs, "difficulty", ""),
                src=getattr(acted_obs, "source_reliability", 0.0),
                vir=getattr(acted_obs, "virality_score", 0.0),
                fact=getattr(acted_obs, "fact_check_score", 0.0),
                sens=getattr(acted_obs, "sensationalism_score", 0.0),
                vel=getattr(acted_obs, "engagement_velocity", 0.0),
                budget=int(getattr(obs, "budget_remaining", 0)),
                posts_left=int(getattr(obs, "posts_remaining", 0)),
                headline=getattr(acted_obs, "headline", ""),
            )

            if result.done:
                score = float(result.reward or 0.0)
                break

        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        try:
            await env.close()
        except Exception:
            pass
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# ── main ─────────────────────────────────────────────────────────────────────────


async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    if IMAGE_NAME:
        env = await MisinformationGymEnv.from_docker_image(IMAGE_NAME)
    else:
        env = MisinformationGymEnv(base_url=ENV_BASE_URL)
        await env.connect()

    await run_episode(env, client)


if __name__ == "__main__":
    asyncio.run(main())
