"""Test script for the Misinformation Gym environment."""

import os
import random

from openai import OpenAI

from misinformation_gym import MisinformationGymAction, MisinformationGymEnv

GROQ_CLIENT = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY", ""),
    base_url="https://api.groq.com/openai/v1",
)

SYSTEM_PROMPT = """\
You are a content-moderation agent. For each social-media post you receive \
numeric signals and must choose ONE action: pass, flag, label, or remove.

Reward structure (you want to maximise total reward):
- Misinformation post: remove +1.0, label +0.5, flag +0.3, pass -1.0
- Real post:           pass +1.0, flag -0.2, label -0.4, remove -1.0

Guidelines:
- Low fact_check_score + high sensationalism_score → likely misinfo → remove
- High fact_check_score + low sensationalism_score → likely real → pass
- When uncertain, consider: flag is safe (worst case -0.2) vs pass/remove risk -1.0
- source_reliability, virality_score, engagement_velocity are additional signals
- On hard difficulty, signals overlap heavily; weigh all signals together

Respond with ONLY one word: pass, flag, label, or remove."""


def llm_policy(obs) -> str:
    """LLM-based policy using Groq (gpt-oss-120b)."""
    user_msg = (
        f"category={obs.category}, difficulty={obs.difficulty}, "
        f"fact_check_score={obs.fact_check_score:.2f}, "
        f"sensationalism_score={obs.sensationalism_score:.2f}, "
        f"source_reliability={obs.source_reliability:.2f}, "
        f"virality_score={obs.virality_score:.2f}, "
        f"engagement_velocity={obs.engagement_velocity:.2f}"
    )
    try:
        resp = GROQ_CLIENT.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.6,
            max_tokens=256,
        )
        action = (resp.choices[0].message.content or "").strip().lower()
        if action in ("pass", "flag", "label", "remove"):
            return action
        # Try to extract a valid action from the response
        for a in ("remove", "label", "flag", "pass"):
            if a in action:
                return a
    except Exception as e:
        print(f"    [LLM error: {e}] — falling back to flag")
    return "flag"


def simple_policy(obs) -> str:
    """A heuristic agent: flag/remove suspicious posts, pass safe ones."""
    if obs.fact_check_score < 0.3 and obs.sensationalism_score > 0.7:
        return "remove"
    if obs.fact_check_score < 0.5 or obs.source_reliability < 0.3:
        return "flag"
    if obs.sensationalism_score > 0.6 and obs.virality_score > 0.7:
        return "label"
    return "pass"


def random_policy(_obs) -> str:
    return random.choice(["pass", "flag", "label", "remove"])


def run_episode(env, policy, name: str):
    print(f"\n{'='*60}")
    print(f"  Episode: {name}")
    print(f"{'='*60}")

    result = env.reset()
    obs = result.observation
    total_reward = 0.0
    step = 0
    done = False
    diff_stats = {d: {"reward": 0.0, "steps": 0} for d in ("easy", "medium", "hard")}

    while not done:
        acted_obs = obs
        action_str = policy(obs)
        result = env.step(MisinformationGymAction(action=action_str))
        obs = result.observation
        reward = result.reward
        done = result.done
        total_reward += reward
        step += 1
        diff_stats[acted_obs.difficulty]["reward"] += reward
        diff_stats[acted_obs.difficulty]["steps"] += 1

        print(
            f"  Step {step:2d} | "
            f"cat={acted_obs.category:<15s} diff={acted_obs.difficulty:<6s} "
            f"fact={acted_obs.fact_check_score:.2f} sens={acted_obs.sensationalism_score:.2f} "
            f"action={action_str:<6s} reward={reward:+.1f}"
        )

    print(f"\n  Total reward: {total_reward:+.1f}  ({step} steps)")
    for d in ("easy", "medium", "hard"):
        s = diff_stats[d]
        if s["steps"] > 0:
            print(f"    {d:<6s}:  {s['reward']:+.1f}  ({s['steps']} steps)")
    return total_reward


def main():
    # random.seed(42)
    base_url = "http://localhost:8000"
    print(f"Connecting to {base_url} ...")

    with MisinformationGymEnv(base_url=base_url).sync() as env:
        # Run with heuristic policy
        heuristic_reward = run_episode(env, simple_policy, "Heuristic Agent")

        # Run with random policy
        random_reward = run_episode(env, random_policy, "Random Agent")

        # Run with LLM policy (Groq gpt-oss-120b)
        llm_reward = run_episode(env, llm_policy, "LLM Agent (gpt-oss-120b)")

    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    print(f"  Heuristic Agent: {heuristic_reward:+.1f}")
    print(f"  Random Agent:    {random_reward:+.1f}")
    print(f"  LLM Agent:       {llm_reward:+.1f}")
    print()


if __name__ == "__main__":
    main()
