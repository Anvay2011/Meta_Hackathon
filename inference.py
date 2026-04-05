"""
Inference script for MisinformationGym — Meta PyTorch / OpenEnv Hackathon.

Required environment variables:
    API_BASE_URL        LLM API endpoint       (default: https://router.huggingface.co/v1)
    MODEL_NAME          Model identifier       (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN            API key
    LOCAL_IMAGE_NAME    Docker image name

Optional:
    MISINFORMATION_GYM_TASK   Task: mixed | easy | medium | hard  (default: mixed)
    MISINFORMATION_GYM_SEED   Integer seed for reproducibility    (default: 42)
    ENV_BASE_URL              Env server URL for local dev        (default: http://localhost:8000)

STDOUT FORMAT (mandatory — judges parse these lines):
    [START] task=<task> env=misinformation_gym model=<model>
    [STEP]  step=<n> action=<action> reward=<r> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>
"""

import asyncio
import os
import sys
import time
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

_success_threshold_str: Optional[str] = os.getenv("MISINFORMATION_GYM_SUCCESS_THRESHOLD", "0.5")
SUCCESS_SCORE_THRESHOLD: float = float(_success_threshold_str) if _success_threshold_str else 0.5

# ── mandatory stdout helpers ─────────────────────────────────────────────────────


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── human-readable display helpers ───────────────────────────────────────────────

W = 76  # display width


def _display(*args, **kwargs) -> None:
    """Print human-readable output to stderr so stdout stays clean for judges."""
    print(*args, **kwargs, file=sys.stderr)


def _box(title: str) -> str:
    inner = W - 2
    return f"╔{'═' * inner}╗\n║  {title:<{inner - 2}}║\n╚{'═' * inner}╝"


def _diff_header(diff: str, w: int = W) -> str:
    label = f"  {diff.upper()}  "
    bar = "─" * ((w - len(label)) // 2)
    return f"\n{bar}{label}{bar}"


def _outcome_symbol(reward: float, action: str) -> str:
    if reward == 1.0:
        return "✓"
    if reward == -1.0 and action == "remove":
        return "✗ FP"
    if reward == -1.0 and action == "pass":
        return "✗ FN"
    if reward < 0:
        return "✗"
    return "~"


def _trunc(text: str, limit: int = 80) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _summary(
    total: float,
    steps: int,
    diff_stats: dict,
    fpr: float,
    fnr: float,
    fp: int,
    total_real: int,
    fn: int,
    total_misinfo: int,
    budget_spent: float,
    budget_start: float,
    missed: int,
    score: float,
    elapsed: float,
    campaign_peak: Optional[float],
    campaign_final: Optional[float],
    campaign_ttc: Optional[int],
    campaign_missed_harm: Optional[float],
    campaign_score: Optional[float],
) -> str:
    inner = W - 2

    def row(label: str, value: str) -> str:
        return f"│  {label:<28}{value:<{inner - 30}}│"

    lines = [f"┌{'─' * inner}┐"]
    lines.append(row("Total reward :", f"{total:+.2f}  ({steps} steps)"))
    for d in ("easy", "medium", "hard"):
        s = diff_stats[d]
        if s["steps"] > 0:
            avg = s["reward"] / s["steps"]
            lines.append(row(f"{d.capitalize()} :", f"{s['reward']:+.2f}  ({s['steps']} steps)  avg {avg:+.2f}/step"))
    lines.append(row("False positive rate :", f"{fpr:.2f}  ({fp}/{total_real})"))
    lines.append(row("False negative rate :", f"{fnr:.2f}  ({fn}/{total_misinfo})"))
    lines.append(row("Budget :", f"{budget_spent:.0f}/{budget_start:.0f} spent  ({budget_start - budget_spent:.0f} left)"))
    if missed > 0:
        lines.append(row("Missed posts :", f"{missed}  (budget exhausted)"))
    if campaign_peak is not None:
        lines.append(row("Campaign peak exposure :", f"{campaign_peak:.3f}"))
    if campaign_final is not None:
        lines.append(row("Campaign final exposure :", f"{campaign_final:.3f}"))
    if campaign_ttc is not None:
        lines.append(row("Time to containment :", f"step {campaign_ttc}"))
    if campaign_missed_harm is not None and campaign_missed_harm > 0:
        lines.append(row("Campaign missed harm :", f"{campaign_missed_harm:.3f}"))
    if campaign_score is not None:
        lines.append(row("Containment score :", f"{campaign_score:.3f}"))
    lines.append(row("Rubric score (0–1) :", f"{score:.3f}"))
    lines.append(row("Elapsed :", f"{elapsed:.1f}s"))
    lines.append(f"└{'─' * inner}┘")
    return "\n".join(lines)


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
        campaign_block += "- Campaign posts that go unchecked compound harm — act on them.\n\n"

    # Compute a rough uncertainty signal to hint the model
    signals_conflict = abs(obs.fact_check_score - (1.0 - obs.sensationalism_score)) > 0.35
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
        f"HIGH confidence REAL     → PASS   (free, +1.0 reward)\n"
        f"HIGH confidence MISINFO  → REMOVE (cheap, +1.0 reward)\n"
        f"MODERATE confidence MISINFO → LABEL (costs 4, but +0.5 reward — worth it)\n"
        f"LOW confidence / signals conflict → FLAG (costs 6, but +0.3 either way — safe hedge)\n"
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
        f"  → Do NOT guess PASS or REMOVE when you're uncertain — PASS on real misinfo costs -1.0\n"
        f"\n"
        f"{'Signal conflict detected — consider LABEL or FLAG.' if signals_conflict else ''}\n"
        f"\n"
        f"Budget rule: keep at least 4 budget for late REMOVEs.\n"
        f"If budget < 4, prefer PASS (free) and REMOVE (cost 1) only.\n"
        f"\n"
        f"Respond with exactly one word: pass, flag, label, or remove."
    )


def get_action(client: OpenAI, obs) -> str:
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": _build_prompt(obs)}],
            temperature=0.3,
            max_tokens=256,
        )
        raw = (resp.choices[0].message.content or "").strip().lower()
        if raw in ("pass", "flag", "label", "remove"):
            return raw
        for a in ("remove", "label", "flag", "pass"):
            if a in raw:
                return a
    except Exception as exc:
        _display(f"[DEBUG] LLM error: {exc}", flush=True)
    return "pass"


# ── episode loop ─────────────────────────────────────────────────────────────────

ACTION_COST = {"pass": 0, "remove": 1, "label": 4, "flag": 6}


async def run_episode(env: MisinformationGymEnv, client: OpenAI) -> None:
    rewards: List[float] = []
    steps_taken: int = 0
    score: float = 0.0
    success: bool = False
    t_start = time.time()

    diff_stats: dict = {d: {"reward": 0.0, "steps": 0} for d in ("easy", "medium", "hard")}
    prev_diff: Optional[str] = None
    budget_start: float = 0.0
    false_positives: int = 0
    false_negatives: int = 0
    total_real: int = 0
    total_misinfo: int = 0

    # Terminal campaign fields (filled from done observation)
    campaign_peak: Optional[float] = None
    campaign_final: Optional[float] = None
    campaign_ttc: Optional[int] = None
    campaign_missed_harm: Optional[float] = None
    campaign_score: Optional[float] = None

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)
    _display(f"\n{_box(f'MisinformationGym  |  task={TASK_NAME}  |  model={MODEL_NAME}')}")

    try:
        reset_kwargs: dict = {"task_id": TASK_NAME}
        if SEED is not None:
            reset_kwargs["seed"] = SEED

        result = await env.reset(**reset_kwargs)
        obs = result.observation
        budget_start = obs.budget_remaining

        while not result.done:
            # ── difficulty section header ─────────────────────────────────────
            if obs.difficulty != prev_diff:
                _display(_diff_header(obs.difficulty))
                prev_diff = obs.difficulty

            action_str = get_action(client, obs)
            cost = ACTION_COST[action_str]
            acted_obs = obs
            error: Optional[str] = None

            try:
                result = await env.step(MisinformationGymAction(action=action_str))
            except Exception as exc:
                error = str(exc)
                log_step(step=steps_taken + 1, action=action_str, reward=0.0, done=True, error=error)
                break

            obs = result.observation
            step_reward: float = float(getattr(obs, "step_reward", None) or 0.0)
            steps_taken += 1
            rewards.append(step_reward)

            diff_stats[acted_obs.difficulty]["reward"] += step_reward
            diff_stats[acted_obs.difficulty]["steps"] += 1

            # Infer ground truth from reward (best signal available without shadow env)
            if step_reward == 1.0 and action_str in ("pass", "remove"):
                gt = "real" if action_str == "pass" else "misinfo"
            elif step_reward == -1.0 and action_str == "remove":
                gt = "real"
                false_positives += 1
            elif step_reward == -1.0 and action_str == "pass":
                gt = "misinfo"
                false_negatives += 1
            elif action_str in ("flag", "label"):
                gt = None  # uncertain from reward alone
            else:
                gt = None

            if gt == "real":
                total_real += 1
            elif gt == "misinfo":
                total_misinfo += 1

            outcome = _outcome_symbol(step_reward, action_str)

            # ── mandatory [STEP] line ─────────────────────────────────────────
            log_step(step=steps_taken, action=action_str, reward=step_reward, done=result.done, error=error)

            # ── human-readable step line ──────────────────────────────────────
            camp_tag = f" [campaign {acted_obs.campaign_step}/{acted_obs.campaign_length}]" if acted_obs.in_campaign else ""
            _display(
                f"  {steps_taken:2d} │ {acted_obs.category:<13} {acted_obs.difficulty:<6}"
                f"{camp_tag}"
            )
            _display(f"     │ {_trunc(acted_obs.headline)!r}")
            _display(
                f"     │ src={acted_obs.source_reliability:.2f} age={acted_obs.account_age_bucket:<12}"
                f" vir={acted_obs.virality_score:.2f} fact={acted_obs.fact_check_score:.2f}"
                f" sens={acted_obs.sensationalism_score:.2f} vel={acted_obs.engagement_velocity:.2f}"
            )
            _display(
                f"     │ → {action_str.upper():<6} cost={cost}  reward={step_reward:+.1f}"
                f"  budget={obs.budget_remaining:.0f}  posts_left={obs.posts_remaining}"
                f"  {outcome}"
            )

            if result.done:
                score = float(result.reward or 0.0)
                campaign_peak = getattr(obs, "campaign_peak_exposure", None)
                campaign_final = getattr(obs, "campaign_final_exposure", None)
                campaign_ttc = getattr(obs, "campaign_time_to_containment", None)
                campaign_missed_harm = getattr(obs, "campaign_missed_harm", None)
                campaign_score = getattr(obs, "campaign_containment_score", None)
                break

        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        elapsed = time.time() - t_start
        budget_spent = budget_start - (obs.budget_remaining if not result.done else obs.budget_remaining)
        missed = int(obs.posts_remaining) if result.done and obs.budget_remaining <= 0 and obs.posts_remaining > 0 else 0
        fpr = false_positives / total_real if total_real > 0 else 0.0
        fnr = false_negatives / total_misinfo if total_misinfo > 0 else 0.0

        _display(
            f"\n{_summary(sum(rewards), steps_taken, diff_stats, fpr, fnr, false_positives, total_real, false_negatives, total_misinfo, budget_spent, budget_start, missed, score, elapsed, campaign_peak, campaign_final, campaign_ttc, campaign_missed_harm, campaign_score)}"
        )

        try:
            await env.close()
        except Exception as exc:
            _display(f"[DEBUG] env.close() error: {exc}")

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
