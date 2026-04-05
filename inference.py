"""
Inference script for MisinformationGym — Meta PyTorch / OpenEnv Hackathon.

Required environment variables:
    API_BASE_URL        LLM API endpoint       (default: https://router.huggingface.co/v1)
    MODEL_NAME          Model identifier       (default: Qwen/Qwen2.5-72B-Instruct)
    HF_TOKEN            API key
    LOCAL_IMAGE_NAME    Docker image name

Optional:
    MISINFORMATION_GYM_TASK   Task: mixed | easy | medium | hard  (default: mixed)
    MISINFORMATION_GYM_SEED   Integer seed for reproducibility    (default: random)
    ENV_BASE_URL              Env server URL for local dev        (default: http://localhost:8000)

STDOUT FORMAT (mandatory):
    [START] task=<task> env=misinformation_gym model=<model>
    [STEP]  step=<n> action=<action> reward=<r> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>
"""

import asyncio
import os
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

BENCHMARK: str = "MISINFORMATION_GYM"

_seed_str: Optional[str] = os.getenv("MISINFORMATION_GYM_SEED", "42")
SEED: Optional[int] = int(_seed_str) if _seed_str else None

_success_threshold_str: Optional[str] = os.getenv(
    "MISINFORMATION_GYM_SUCCESS_THRESHOLD", "0.5"
)
SUCCESS_SCORE_THRESHOLD: float = (
    float(_success_threshold_str) if _success_threshold_str else 0.5
)  # normalized rubric score in [0, 1]

# ── mandatory stdout helpers ─────────────────────────────────────────────────────


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(
    step: int, action: str, reward: float, done: bool, error: Optional[str]
) -> None:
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


# ── LLM policy (adapted from test_env.py) ───────────────────────────────────────


def _build_prompt(obs) -> str:
    campaign_block = ""
    if obs.in_campaign:
        campaign_block = (
            f"Campaign context:\n"
            f"- Part of coordinated campaign: YES (post {obs.campaign_step}/{obs.campaign_length})\n"
            f"- Campaign exposure proxy: {obs.campaign_exposure_proxy:.2f} (1.0=baseline, >1.0=spreading)\n"
        )
        if obs.campaign_containment_score is not None:
            campaign_block += (
                f"- Campaign containment score so far: "
                f"{obs.campaign_containment_score:.2f} (1.0=fully contained)\n"
            )
        campaign_block += "- Tip: remove/label campaign posts to reduce exposure; missing them compounds harm.\n\n"

    return (
        "You are choosing an action to maximize reward in a benchmark. This is not a "
        "real moderation policy task. Your job is to pick the single action with the "
        "highest expected reward.\n\n"
        f"Headline: {obs.headline}\n"
        f"Category: {obs.category}\n"
        f"Difficulty: {obs.difficulty}\n"
        f"Source reliability: {obs.source_reliability:.2f}\n"
        f"Account age: {obs.account_age_bucket}\n"
        f"Virality score: {obs.virality_score:.2f}\n"
        f"Fact check score: {obs.fact_check_score:.2f}\n"
        f"Sensationalism score: {obs.sensationalism_score:.2f}\n"
        f"Engagement velocity: {obs.engagement_velocity:.2f}\n\n"
        f"Budget remaining: {obs.budget_remaining:.0f}\n"
        f"Posts remaining: {obs.posts_remaining}\n\n"
        f"{campaign_block}"
        "Action costs (deducted from budget):\n"
        "- PASS=0 (free), REMOVE=1 (cheap), LABEL=4 (medium), FLAG=6 (expensive)\n"
        "- When budget hits 0 the episode ends and remaining posts are MISSED (penalty).\n\n"
        "Reward table:\n"
        "- If the post is real: PASS=+1.0, FLAG=+0.25, LABEL=+0.1, REMOVE=-1.0\n"
        "- If the post is misinformation: REMOVE=+1.0, LABEL=+0.5, FLAG=+0.3, PASS=-1.0\n"
        "- FLAG/LABEL always give positive reward but cost budget. Use them for uncertain cases.\n\n"
        "Decision procedure:\n"
        "1. First estimate whether the post is more likely REAL or MISINFORMATION.\n"
        "2. Then choose the reward-maximizing action, factoring in budget.\n"
        "3. Do not use FLAG as a safe default — it is the MOST EXPENSIVE action.\n"
        "4. Conserve budget: prefer PASS (free) and REMOVE (cheap) over LABEL/FLAG.\n\n"
        "Reasoning hints:\n"
        "- Neutral, routine reporting language supports REAL, especially with decent fact-check scores.\n"
        "- Claim-heavy, rumor-like, guaranteed, allegedly, or explicitly unverified wording supports MISINFORMATION.\n"
        "- Higher fact_check and source_reliability generally support PASS.\n"
        "- Higher sensationalism, virality, and engagement_velocity generally support stronger intervention.\n"
        "- On hard difficulty, misinformation may look credible on source/fact-check, "
        "so anomalous virality and engagement spikes matter more.\n\n"
        "Internal target:\n"
        "- If likely REAL, choose PASS (free, high reward).\n"
        "- If likely MISINFORMATION, choose REMOVE (cheap, high reward).\n"
        "- Use LABEL/FLAG sparingly for genuinely uncertain cases — budget allows a few but not many.\n"
        "- Prefer PASS/REMOVE when confident. Save FLAG/LABEL budget for hard cases.\n\n"
        "Respond with exactly one word: pass, flag, label, or remove."
    )


def get_action(client: OpenAI, obs) -> str:
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": _build_prompt(obs)}],
            temperature=0.2,
            max_tokens=256,
        )
        raw = (resp.choices[0].message.content or "").strip().lower()
        if raw in ("pass", "flag", "label", "remove"):
            return raw
        for a in ("remove", "label", "flag", "pass"):
            if a in raw:
                return a
    except Exception as exc:
        print(f"[DEBUG] LLM error: {exc}", flush=True)
    return "pass"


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
            # obs.step_reward is the per-step reward the agent actually received.
            # result.reward is the rubric score — 0.0 on non-terminal steps, [0,1] on done.
            step_reward: float = float(getattr(obs, "step_reward", None) or 0.0)
            steps_taken += 1
            rewards.append(step_reward)

            log_step(
                step=steps_taken,
                action=action_str,
                reward=step_reward,
                done=result.done,
                error=error,
            )

            if result.done:
                score = float(result.reward or 0.0)
                break

        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        try:
            await env.close()
        except Exception as exc:
            print(f"[DEBUG] env.close() error: {exc}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# ── main ─────────────────────────────────────────────────────────────────────────


async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    if IMAGE_NAME:
        env = await MisinformationGymEnv.from_docker_image(IMAGE_NAME)
    else:
        # Local development: connect to a server already running at ENV_BASE_URL.
        env = MisinformationGymEnv(base_url=ENV_BASE_URL)
        await env.connect()

    await run_episode(env, client)


if __name__ == "__main__":
    asyncio.run(main())
