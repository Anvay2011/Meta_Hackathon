"""
Inference script for MisinformationGym — Meta PyTorch / OpenEnv Hackathon.

Required environment variables:
    API_BASE_URL        LLM API endpoint       (default: https://router.huggingface.co/v1)
    MODEL_NAME          Model identifier       (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN            API key
    LOCAL_IMAGE_NAME    Docker image name      (injected by judges)

Optional:
    MISINFORMATION_GYM_TASK   Task: all | mixed | easy | medium | hard  (default: all)
    MISINFORMATION_GYM_SEED   Integer seed for reproducibility    (default: 42)
    ENV_BASE_URL              Env server URL for local dev        (default: http://localhost:8000)

STDOUT — exactly three line types, nothing else:
    [START] task=<task> env=<benchmark> model=<model>
    [STEP]  step=<n> action=<action> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   task=<task> success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>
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
TASK_NAME: str = os.getenv("MISINFORMATION_GYM_TASK", "all")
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


def log_end(
    task: str, success: bool, steps: int, score: float, rewards: List[float]
) -> None:
    print(
        f"[END] task={task} success={str(success).lower()} steps={steps} score={score:.3f} "
        f"rewards={','.join(f'{r:.2f}' for r in rewards)}",
        flush=True,
    )


# ── LLM policy ───────────────────────────────────────────────────────────────────


def _build_prompt(obs) -> str:
    campaign_block = ""
    if obs.in_campaign:
        campaign_block = (
            f"── Campaign ──────────────────────────────────────────\n"
            f"Coordinated campaign post {obs.campaign_step}/{obs.campaign_length}.\n"
            f"Campaign exposure proxy: {obs.campaign_exposure_proxy:.2f}  (1.0=baseline, >1.0=spreading)\n"
        )
        if obs.campaign_containment_score is not None:
            campaign_block += f"Containment score: {obs.campaign_containment_score:.2f}  (1.0=fully contained)\n"
        campaign_block += "\n"

    return (
        "You are a social media content moderator. Choose ONE action for this post.\n"
        "Your goal is to maximize total cumulative reward across the full episode.\n\n"
        f"── Post ──────────────────────────────────────────────\n"
        f"Headline:            {obs.headline}\n"
        f"Category:            {obs.category}\n"
        f"Difficulty:          {obs.difficulty}\n\n"
        f"── Signals ───────────────────────────────────────────\n"
        f"source_reliability:  {obs.source_reliability:.2f}  (0=untrusted, 1=trusted)\n"
        f"account_age:         {obs.account_age_bucket}\n"
        f"fact_check_score:    {obs.fact_check_score:.2f}  (0=unverified, 1=confirmed true)\n"
        f"sensationalism:      {obs.sensationalism_score:.2f}  (0=calm, 1=inflammatory)\n"
        f"virality_score:      {obs.virality_score:.2f}\n"
        f"engagement_velocity: {obs.engagement_velocity:.2f}\n\n"
        f"── Episode state ─────────────────────────────────────\n"
        f"Step:            {obs.episode_step} / {obs.max_steps}\n"
        f"Budget remaining: {obs.budget_remaining:.0f}\n"
        f"Posts remaining:  {obs.posts_remaining}\n\n"
        f"{campaign_block}"
        f"── Actions ───────────────────────────────────────────\n"
        f"  Action  | Cost | Reward if real | Reward if misinfo\n"
        f"  --------|------|----------------|------------------\n"
        f"  pass    |  0   |    +1.00       |    -1.00\n"
        f"  remove  |  1   |    -1.00       |    +1.00\n"
        f"  flag    |  2   |    +0.40       |    +0.40\n"
        f"  label   |  3   |    +0.10       |    +0.50\n\n"
        f"If budget reaches 0 before all posts are processed, the episode ends early\n"
        f"and you receive -0.75 for each remaining post.\n\n"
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
        # Budget-aware deterministic fallback.
        # Reserve 1 unit per remaining post (cheapest action = remove, cost=1).
        budget_surplus = obs.budget_remaining - obs.posts_remaining
        can_flag = budget_surplus >= 2    # flag costs 2
        can_label = budget_surplus >= 3   # label costs 3

        diff = getattr(obs, "difficulty", "medium")

        if diff == "hard":
            # Hard mode: adversarial signals defeat single-threshold classifiers.
            # Flag (cost=2, +0.4 on both) is the safe hedge for uncertain posts.
            if (
                obs.fact_check_score <= 0.38
                and obs.sensationalism_score >= 0.65
                and obs.virality_score >= 0.50
            ):
                return "remove"
            if (
                obs.fact_check_score >= 0.65
                and obs.source_reliability >= 0.60
                and obs.sensationalism_score <= 0.40
            ):
                return "pass"
            # Uncertain — flag cheaply rather than risking -1.0 on a wrong remove/pass
            return "flag" if can_flag else "pass"

        # Easy / medium: budget-aware heuristic using all 4 actions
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
            return "label" if can_label else "remove"
        # Flag as a cheap hedge on genuinely uncertain posts
        if (
            abs(obs.fact_check_score - (1.0 - obs.sensationalism_score)) > 0.25
            and can_flag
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


async def run_episode(env: MisinformationGymEnv, client: OpenAI, task_name: str) -> None:
    rewards: List[float] = []
    steps_taken: int = 0
    score: float = 0.0
    success: bool = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        reset_kwargs: dict = {"task_id": task_name}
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
                score = max(0.01, min(0.99, float(result.reward or 0.0)))
                break

        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        try:
            await env.close()
        except Exception:
            pass
        log_end(
            task=task_name,
            success=success,
            steps=steps_taken,
            score=score,
            rewards=rewards,
        )


# ── main ─────────────────────────────────────────────────────────────────────────


ALL_TASKS = ["easy", "medium", "hard", "mixed"]


async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    tasks = ALL_TASKS if TASK_NAME == "all" else [TASK_NAME]

    for task_name in tasks:
        if IMAGE_NAME:
            env = await MisinformationGymEnv.from_docker_image(IMAGE_NAME)
        else:
            env = MisinformationGymEnv(base_url=ENV_BASE_URL)
            await env.connect()

        await run_episode(env, client, task_name)


if __name__ == "__main__":
    asyncio.run(main())
