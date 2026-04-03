"""Test script for the Misinformation Gym environment."""

import os
import random
import time

from openai import OpenAI

from misinformation_gym import MisinformationGymAction, MisinformationGymEnv

GROQ_CLIENT = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY", ""),
    base_url="https://api.groq.com/openai/v1",
)


def llm_policy(obs) -> str:
    """LLM-based policy using Groq (gpt-oss-120b)."""
    user_msg = (
        f"You are a content moderator. Given these signals about a social media post, choose "
        f"the best moderation action.\n\n"
        f"Category: {obs.category}\n"
        f"Difficulty: {obs.difficulty}\n"
        f"Source reliability: {obs.source_reliability:.2f}\n"
        f"Virality score: {obs.virality_score:.2f}\n"
        f"Fact check score: {obs.fact_check_score:.2f}\n"
        f"Sensationalism score: {obs.sensationalism_score:.2f}\n"
        f"Engagement velocity: {obs.engagement_velocity:.2f}\n\n"
        f"The ground truth is hidden. You must infer from signals only.\n"
        f"Higher fact_check = more likely real. Higher sensationalism + virality + engagement_velocity "
        f"with low source_reliability = more likely misinfo. On hard difficulty, misinfo is disguised "
        f"with high source_reliability and low sensationalism — rely on virality and engagement_velocity "
        f"spikes as the primary tells.\n\n"
        f"Respond with exactly one word: pass, flag, label, or remove."
    )
    try:
        resp = GROQ_CLIENT.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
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
    """A heuristic agent: uses fact_check/sensationalism on easy+medium, virality+velocity on hard."""
    if obs.difficulty == "easy":
        if obs.fact_check_score < 0.30 and obs.sensationalism_score > 0.60:
            return "remove"
        if obs.fact_check_score > 0.65 and obs.sensationalism_score < 0.40:
            return "pass"
        return "flag"
    elif obs.difficulty == "medium":
        if obs.fact_check_score < 0.35 and obs.sensationalism_score > 0.55:
            return "remove"
        if obs.fact_check_score > 0.60 and obs.sensationalism_score < 0.40:
            return "pass"
        return "flag"
    else:  # hard
        if obs.virality_score > 0.85 and obs.engagement_velocity > 0.85:
            return "remove"
        if obs.fact_check_score > 0.70 and obs.sensationalism_score < 0.35:
            return "pass"
        return "flag"


def random_policy(_obs) -> str:
    return random.choice(["pass", "flag", "label", "remove"])


# ── logging helpers ────────────────────────────────────────────────────────────

W = 72  # total line width


def _box_top(title: str, w: int = W) -> str:
    inner = w - 2
    title_str = f"  {title}"
    padded = title_str.ljust(inner)
    return f"╔{'═' * inner}╗\n║{padded}║\n╚{'═' * inner}╝"


def _outcome(reward: float, action: str) -> str:
    if reward == 1.0:
        return "✓"
    if reward == -1.0 and action == "remove":
        return "✗ FP"
    if reward == -1.0 and action == "pass":
        return "✗ FN"
    if reward < 0:
        return "✗"
    return "~"


def _diff_header(diff: str, steps: int, w: int = W) -> str:
    label = f" {diff} ({steps} steps) "
    dashes = w - len(label) - 3
    return f"── {label}{'─' * dashes}"


def _summary_box(
    total: float,
    steps: int,
    diff_stats: dict,
    fp_rate: float,
    fn_rate: float,
    elapsed: float,
    w: int = W,
) -> str:
    inner = w - 2

    def row(label: str, value: str) -> str:
        content = f"  {label:<26}{value}"
        return f"│{content.ljust(inner)}│"

    lines = [f"┌{'─' * inner}┐"]
    lines.append(row("Total reward :", f"{total:+.1f}  ({steps} steps)"))
    for d in ("easy", "medium", "hard"):
        s = diff_stats[d]
        if s["steps"] > 0:
            avg = s["reward"] / s["steps"]
            cap = d.capitalize()
            lines.append(row(f"{cap} :", f"{s['reward']:+.1f}   ({s['steps']} steps)   avg {avg:+.2f}/step"))
    lines.append(row("False positive rate :", f"{fp_rate:.2f}"))
    lines.append(row("False negative rate :", f"{fn_rate:.2f}"))
    lines.append(row("Time :", f"{elapsed:.1f}s"))
    lines.append(f"└{'─' * inner}┘")
    return "\n".join(lines)


def _final_table(results: list[dict], w: int = W) -> str:
    # results: list of {name, total, diff_stats, fpr, fnr, steps}
    cols = ["Agent", "Total", "Easy", "Medium", "Hard", "FPR", "FNR"]
    cw = [10, 10, 10, 10, 10, 10, 11]

    def val(r: dict, col: str) -> float | str:
        if col == "Agent":   return r["name"]
        if col == "Total":   return r["total"]
        if col == "Easy":    return r["diff_stats"]["easy"]["reward"]
        if col == "Medium":  return r["diff_stats"]["medium"]["reward"]
        if col == "Hard":    return r["diff_stats"]["hard"]["reward"]
        if col == "FPR":     return r["fpr"]
        if col == "FNR":     return r["fnr"]

    # find best per column (max for reward cols, min for FPR/FNR)
    best: dict[str, float] = {}
    for col in cols[1:]:
        values = [val(r, col) for r in results]
        best[col] = min(values) if col in ("FPR", "FNR") else max(values)

    def fmt(v, col: str) -> str:
        if col == "Agent":
            return str(v)
        if col in ("FPR", "FNR"):
            s = f"{v:.2f}"
        else:
            s = f"{v:+.1f}"
        if v == best[col]:
            s += "*"
        return s

    sep_row  = "╠" + "╦".join("═" * c for c in cw) + "╣"
    top_row  = "╔" + "╦".join("═" * c for c in cw) + "╗"
    mid_row  = "╠" + "╬".join("═" * c for c in cw) + "╣"
    bot_row  = "╚" + "╩".join("═" * c for c in cw) + "╝"

    def make_row(cells: list[str], border="║") -> str:
        parts = [f" {cells[i]:<{cw[i]-1}}" for i in range(len(cells))]
        return border + border.join(parts) + border

    lines = [
        "╔" + "═" * (sum(cw) + len(cw) - 1) + "╗",
        "║" + f"  Final Results".ljust(sum(cw) + len(cw) - 1) + "║",
        top_row,
        make_row(cols),
        mid_row,
    ]
    for r in results:
        cells = [fmt(val(r, c), c) for c in cols]
        lines.append(make_row(cells))
    lines.append(bot_row)
    return "\n".join(lines)


# ── episode runner ─────────────────────────────────────────────────────────────

def run_episode(env, policy, name: str) -> dict:
    print(f"\n{_box_top(name)}")

    t_start = time.time()
    result = env.reset()
    obs = result.observation
    total_reward = 0.0
    step = 0
    done = False
    diff_stats = {d: {"reward": 0.0, "steps": 0} for d in ("easy", "medium", "hard")}
    false_positives = 0
    false_negatives = 0

    # pre-scan to get step counts per difficulty for section headers
    # (we don't know ahead of time, so we'll print headers reactively)
    prev_diff = None
    diff_step_counts: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0}

    # first pass: count steps per difficulty using max_steps and the known schedule
    # steps 0-6 = easy (7), 7-13 = medium (7), 14-19 = hard (6) — matches environment
    diff_step_counts = {"easy": 7, "medium": 7, "hard": 6}

    while not done:
        acted_obs = obs

        # difficulty section break
        if acted_obs.difficulty != prev_diff:
            count = diff_step_counts.get(acted_obs.difficulty, 0)
            print(f"\n{_diff_header(acted_obs.difficulty, count)}")
            prev_diff = acted_obs.difficulty

        action_str = policy(obs)
        result = env.step(MisinformationGymAction(action=action_str))
        obs = result.observation
        reward = result.reward
        done = result.done
        total_reward += reward
        step += 1
        diff_stats[acted_obs.difficulty]["reward"] += reward
        diff_stats[acted_obs.difficulty]["steps"] += 1

        outcome = _outcome(reward, action_str)
        if outcome == "✗ FP":
            false_positives += 1
        elif outcome == "✗ FN":
            false_negatives += 1

        print(
            f"  Step {step:2d} | cat={acted_obs.category:<13} diff={acted_obs.difficulty:<6} | "
            f"src={acted_obs.source_reliability:.2f} "
            f"vir={acted_obs.virality_score:.2f} "
            f"fact={acted_obs.fact_check_score:.2f} "
            f"sens={acted_obs.sensationalism_score:.2f} "
            f"vel={acted_obs.engagement_velocity:.2f} | "
            f"action={action_str.upper():<6}  reward={reward:+.1f}  {outcome}"
        )

    elapsed = time.time() - t_start
    fpr = false_positives / step
    fnr = false_negatives / step

    print(f"\n{_summary_box(total_reward, step, diff_stats, fpr, fnr, elapsed)}")

    return {
        "name": name,
        "total": total_reward,
        "steps": step,
        "diff_stats": diff_stats,
        "fpr": fpr,
        "fnr": fnr,
        "elapsed": elapsed,
    }


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    base_url = "http://localhost:8000"
    print(f"\nConnecting to {base_url} ...")

    with MisinformationGymEnv(base_url=base_url).sync() as env:
        heuristic = run_episode(env, simple_policy, "Heuristic Agent")
        rnd       = run_episode(env, random_policy,  "Random Agent")
        llm       = run_episode(env, llm_policy,     "LLM Agent (gpt-oss-120b)")

    print(f"\n{_final_table([heuristic, rnd, llm])}\n")


if __name__ == "__main__":
    main()
