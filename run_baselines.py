"""
Run heuristic, random, and always-pass baselines to collect reproducible scores.

Usage:
    # Start server first
    uv run server

    # Then run baselines
    uv run python run_baselines.py
"""

import asyncio
import random as stdlib_random
from typing import Callable, Optional

from misinformation_gym import MisinformationGymAction, MisinformationGymEnv


def heuristic_action(obs) -> str:
    """Budget-aware deterministic heuristic (same as inference.py fallback)."""
    # Reserve 1 unit per remaining post
    budget_surplus = obs.budget_remaining - obs.posts_remaining
    can_flag = budget_surplus >= 2  # flag costs 2
    can_label = budget_surplus >= 3  # label costs 3

    diff = getattr(obs, "difficulty", "medium")

    if diff == "hard":
        # Hard mode: adversarial signals; flag is the safe hedge.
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
        return "flag" if can_flag else "pass"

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
    if abs(obs.fact_check_score - (1.0 - obs.sensationalism_score)) > 0.25 and can_flag:
        return "flag"
    return "remove" if obs.fact_check_score < 0.5 else "pass"


def random_action(_obs=None) -> str:
    return stdlib_random.choice(["pass", "flag", "label", "remove"])


def always_pass_action(_obs=None) -> str:
    return "pass"


async def run_agent(
    name: str,
    policy: Callable,
    task: str = "mixed",
    seed: int = 42,
    verbose: bool = True,
):
    env = MisinformationGymEnv(base_url="http://localhost:8000")
    await env.connect()
    result = await env.reset(task_id=task, seed=seed)
    obs = result.observation

    rewards = []
    steps = 0

    if verbose:
        print(f"\n{'='*60}")
        print(f"Agent: {name} | Task: {task} | Seed: {seed}")
        print(f"{'='*60}")

    while not result.done:
        act = policy(obs)

        if verbose:
            print(
                f"  Step {steps+1}: cat={obs.category} diff={obs.difficulty} "
                f"fact={obs.fact_check_score:.2f} sens={obs.sensationalism_score:.2f} "
                f"vir={obs.virality_score:.2f} src={obs.source_reliability:.2f} "
                f"→ {act}"
            )

        result = await env.step(MisinformationGymAction(action=act))
        obs = result.observation
        step_r = obs.step_reward if obs.step_reward else 0.0
        rewards.append(step_r)
        steps += 1

        if verbose:
            print(
                f"         reward={step_r:.2f} budget={obs.budget_remaining:.0f} "
                f"posts_left={obs.posts_remaining}"
            )

    score = result.reward or 0.0
    total_reward = sum(rewards)

    if verbose:
        print(f"\n  Rubric score: {score:.3f}")
        print(f"  Total reward: {total_reward:.2f}")
        print(f"  Steps: {steps}")

    await env.close()
    return {
        "name": name,
        "task": task,
        "score": score,
        "total_reward": total_reward,
        "steps": steps,
        "rewards": rewards,
    }


async def main():
    results = []

    # Heuristic on all tasks
    for task in ["mixed", "easy", "medium", "hard"]:
        r = await run_agent("heuristic", heuristic_action, task=task, seed=42)
        results.append(r)

    # Random on mixed
    stdlib_random.seed(42)
    r = await run_agent("random", random_action, task="mixed", seed=42)
    results.append(r)

    # Always-pass on mixed
    r = await run_agent("always_pass", always_pass_action, task="mixed", seed=42)
    results.append(r)

    print("\n\n" + "=" * 70)
    print("BASELINE SUMMARY (seed=42)")
    print("=" * 70)
    print(f"{'Agent':<15} {'Task':<8} {'Score':<8} {'Total R':<10} {'Steps':<6}")
    print("-" * 50)
    for r in results:
        print(
            f"{r['name']:<15} {r['task']:<8} {r['score']:<8.3f} "
            f"{r['total_reward']:<10.2f} {r['steps']:<6}"
        )


if __name__ == "__main__":
    asyncio.run(main())
