"""Test script for the Misinformation Gym environment."""

import os
import random
import time

from openai import OpenAI

from misinformation_gym import MisinformationGymAction, MisinformationGymEnv
from server.generator import PostGenerator
from server.grader import ACTION_COST

GROQ_CLIENT = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY", ""),
    base_url="https://api.groq.com/openai/v1",
)


def llm_policy(obs) -> str:
    """LLM-based policy using Groq (gpt-oss-120b)."""
    user_msg = (
        f"You are choosing an action to maximize reward in a benchmark. This is not a "
        f"real moderation policy task. Your job is to pick the single action with the "
        f"highest expected reward.\n\n"
        f"Headline: {obs.headline}\n"
        f"Category: {obs.category}\n"
        f"Difficulty: {obs.difficulty}\n"
        f"Source reliability: {obs.source_reliability:.2f}\n"
        f"Virality score: {obs.virality_score:.2f}\n"
        f"Fact check score: {obs.fact_check_score:.2f}\n"
        f"Sensationalism score: {obs.sensationalism_score:.2f}\n"
        f"Engagement velocity: {obs.engagement_velocity:.2f}\n\n"
        f"Budget remaining: {obs.budget_remaining:.0f}\n"
        f"Posts remaining: {obs.posts_remaining}\n\n"
        f"Action costs (deducted from budget):\n"
        f"- PASS=0 (free), REMOVE=1 (cheap), LABEL=4 (medium), FLAG=6 (expensive)\n"
        f"- When budget hits 0 the episode ends and remaining posts are MISSED (penalty).\n\n"
        f"Reward table:\n"
        f"- If the post is real: PASS=+1.0, FLAG=+0.25, LABEL=+0.1, REMOVE=-1.0\n"
        f"- If the post is misinformation: REMOVE=+1.0, LABEL=+0.5, FLAG=+0.3, PASS=-1.0\n"
        f"- FLAG/LABEL always give positive reward but cost budget. Use them for uncertain cases.\n\n"
        f"Decision procedure:\n"
        f"1. First estimate whether the post is more likely REAL or MISINFORMATION.\n"
        f"2. Then choose the reward-maximizing action, factoring in budget.\n"
        f"3. Do not use FLAG as a safe default — it is the MOST EXPENSIVE action.\n"
        f"4. Conserve budget: prefer PASS (free) and REMOVE (cheap) over LABEL/FLAG.\n\n"
        f"Reasoning hints:\n"
        f"- Neutral, routine reporting language supports REAL, especially with decent fact-check scores.\n"
        f"- Claim-heavy, rumor-like, guaranteed, allegedly, or explicitly unverified wording supports MISINFORMATION.\n"
        f"- Higher fact_check and source_reliability generally support PASS.\n"
        f"- Higher sensationalism, virality, and engagement_velocity generally support stronger intervention.\n"
        f"- On hard difficulty, misinformation may look credible on source/fact-check, so anomalous virality "
        f"and engagement spikes matter more.\n\n"
        f"Internal target:\n"
        f"- If likely REAL, choose PASS (free, high reward).\n"
        f"- If likely MISINFORMATION, choose REMOVE (cheap, high reward).\n"
        f"- Use LABEL/FLAG sparingly for genuinely uncertain cases — budget allows a few but not many.\n"
        f"- Prefer PASS/REMOVE when confident. Save FLAG/LABEL budget for hard cases.\n\n"
        f"Respond with exactly one word: pass, flag, label, or remove."
    )
    try:
        resp = GROQ_CLIENT.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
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
        print(f"    [LLM error: {e}] — falling back to pass")
    return "pass"


def simple_policy(obs) -> str:
    """A budget-aware heuristic agent.

    Uses fact_check/sensationalism thresholds. Uses FLAG/LABEL sparingly
    when uncertain and budget allows.
    """
    can_flag = obs.budget_remaining >= 12  # keep enough for future REMOVEs
    can_label = obs.budget_remaining >= 10

    if obs.difficulty == "easy":
        if obs.fact_check_score < 0.30 and obs.sensationalism_score > 0.60:
            return "remove"
        if obs.fact_check_score > 0.65:
            return "pass"
        return "label" if can_label else "pass"
    elif obs.difficulty == "medium":
        if obs.fact_check_score < 0.35 and obs.sensationalism_score > 0.55:
            return "remove"
        if obs.fact_check_score > 0.60 and obs.sensationalism_score < 0.40:
            return "pass"
        return "label" if can_label else "pass"
    else:  # hard
        if obs.fact_check_score < 0.40 and obs.sensationalism_score > 0.50:
            return "remove"
        if obs.fact_check_score > 0.65:
            return "pass"
        return "flag" if can_flag else "pass"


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


def _truncate_text(text: str, limit: int = 120) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _summary_box(
    total: float,
    steps: int,
    diff_stats: dict,
    fp_rate: float,
    fn_rate: float,
    false_positives: int,
    total_real: int,
    false_negatives: int,
    total_misinfo: int,
    elapsed: float,
    budget_spent: float = 0.0,
    budget_start: float = 0.0,
    missed_posts: int = 0,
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
            lines.append(
                row(
                    f"{cap} :",
                    f"{s['reward']:+.1f}   ({s['steps']} steps)   avg {avg:+.2f}/step",
                )
            )
    lines.append(
        row("False positive rate :", f"{fp_rate:.2f} ({false_positives}/{total_real})")
    )
    lines.append(
        row(
            "False negative rate :",
            f"{fn_rate:.2f} ({false_negatives}/{total_misinfo})",
        )
    )
    lines.append(row("Total misinfo posts :", str(total_misinfo)))
    lines.append(row("Total real posts :", str(total_real)))
    budget_rem = budget_start - budget_spent
    lines.append(
        row(
            "Budget :",
            f"{budget_spent:.0f}/{budget_start:.0f} spent  ({budget_rem:.0f} remaining)",
        )
    )
    if missed_posts > 0:
        lines.append(row("Missed posts :", f"{missed_posts} (budget exhausted)"))
    lines.append(row("Time :", f"{elapsed:.1f}s"))
    lines.append(f"└{'─' * inner}┘")
    return "\n".join(lines)


_SHORT_NAMES = {
    "Heuristic Agent": "Heuristic",
    "Random Agent": "Random",
    "LLM Agent (gpt-oss-120b)": "LLM (gpt-oss-120b)",
}

# Column widths (total chars including padding)
_CW = [21, 9, 9, 9, 9, 7, 7]


def _compute_max_reward(seed: int) -> dict:
    """Compute max possible reward per difficulty for a given seed."""
    from server.grader import Grader as _Grader
    gen = PostGenerator(seed=seed)
    grader = _Grader()
    diffs = ["easy"] * 7 + ["medium"] * 7 + ["hard"] * 6
    totals = {d: 0.0 for d in ("easy", "medium", "hard")}
    for d in diffs:
        post = gen.generate(d)
        best = "remove" if post["ground_truth"] == "misinfo" else "pass"
        totals[d] += grader.grade(post["ground_truth"], best)
    totals["total"] = sum(totals.values())
    return totals


def _final_table(results: list[dict], max_reward: dict | None = None) -> str:
    cw = _CW
    top_border = "┌" + "┬".join("─" * w for w in cw) + "┐"
    separator = "├" + "┼".join("─" * w for w in cw) + "┤"
    bot_border = "└" + "┴".join("─" * w for w in cw) + "┘"
    inner_w = sum(cw) + len(cw) - 1

    def make_row(cells: list[str]) -> str:
        return "│" + "│".join(cells) + "│"

    def agent_cell(name: str) -> str:
        short = _SHORT_NAMES.get(name, name)
        return (" " + short).ljust(cw[0])

    def num_cell(v: float, width: int, is_rate: bool, star: bool) -> str:
        s = f"{v:.2f}" if is_rate else f"{v:+.1f}"
        if star:
            s += "*"
        # rjust into (width - 2) then pad 1 space each side
        return " " + s.rjust(width - 2) + " "

    def dash_cell(width: int) -> str:
        return " " + "-".rjust(width - 2) + " "

    # Find best per numeric column
    col_keys = ["total", "easy", "medium", "hard", "fpr", "fnr"]
    is_rate = [False, False, False, False, True, True]
    col_vals = {
        "total": [r["total"] for r in results],
        "easy": [r["diff_stats"]["easy"]["reward"] for r in results],
        "medium": [r["diff_stats"]["medium"]["reward"] for r in results],
        "hard": [r["diff_stats"]["hard"]["reward"] for r in results],
        "fpr": [r["fpr"] for r in results],
        "fnr": [r["fnr"] for r in results],
    }
    best = {k: (min(v) if k in ("fpr", "fnr") else max(v)) for k, v in col_vals.items()}

    # Header row
    hdr_cells = [
        " Agent".ljust(cw[0]),
        " Total".rjust(cw[1]),
        " Easy".rjust(cw[2]),
        " Medium".rjust(cw[3]),
        " Hard".rjust(cw[4]),
        " FPR".rjust(cw[5]),
        " FNR".rjust(cw[6]),
    ]

    lines = [
        top_border,
        "│" + "  FINAL RESULTS".ljust(inner_w) + "│",
        separator,
        make_row(hdr_cells),
        separator,
    ]

    for r in results:
        vals = {
            "total": r["total"],
            "easy": r["diff_stats"]["easy"]["reward"],
            "medium": r["diff_stats"]["medium"]["reward"],
            "hard": r["diff_stats"]["hard"]["reward"],
            "fpr": r["fpr"],
            "fnr": r["fnr"],
        }
        cells = [agent_cell(r["name"])]
        for key, w, rate in zip(col_keys, cw[1:], is_rate):
            cells.append(num_cell(vals[key], w, rate, vals[key] == best[key]))
        lines.append(make_row(cells))

    # Max possible row
    lines.append(separator)
    mr = max_reward or {"total": 0, "easy": 0, "medium": 0, "hard": 0}
    max_cells = [
        " Max possible".ljust(cw[0]),
        num_cell(mr["total"], cw[1], False, False),
        num_cell(mr["easy"], cw[2], False, False),
        num_cell(mr["medium"], cw[3], False, False),
        num_cell(mr["hard"], cw[4], False, False),
        dash_cell(cw[5]),
        dash_cell(cw[6]),
    ]
    lines.append(make_row(max_cells))
    lines.append(bot_border)

    return "\n".join(lines)


# ── episode runner ─────────────────────────────────────────────────────────────


def run_episode(env, policy, name: str, seed: int | None = None) -> dict:
    print(f"\n{_box_top(name)}")

    t_start = time.time()
    if seed is not None and name == "Random Agent":
        random.seed(seed)
    result = env.reset(seed=seed)
    obs = result.observation
    total_reward = 0.0
    step = 0
    done = False
    diff_stats = {d: {"reward": 0.0, "steps": 0} for d in ("easy", "medium", "hard")}
    false_positives = 0
    false_negatives = 0
    total_real = 0
    total_misinfo = 0
    shadow_generator = PostGenerator(seed=seed) if seed is not None else None

    budget_start = obs.budget_remaining

    # pre-scan to get step counts per difficulty for section headers
    prev_diff = None
    diff_step_counts = {"easy": 7, "medium": 7, "hard": 6}

    while not done:
        acted_obs = obs

        # difficulty section break
        if acted_obs.difficulty != prev_diff:
            count = diff_step_counts.get(acted_obs.difficulty, 0)
            print(f"\n{_diff_header(acted_obs.difficulty, count)}")
            prev_diff = acted_obs.difficulty

        expected_post = None
        if shadow_generator is not None:
            expected_post = shadow_generator.generate(acted_obs.difficulty)
            if expected_post["headline"] != acted_obs.headline:
                raise RuntimeError(
                    "Shadow generator desynced from environment; exact metrics are unreliable."
                )

        action_str = policy(obs)
        action_cost = ACTION_COST[action_str]
        result = env.step(MisinformationGymAction(action=action_str))
        obs = result.observation
        reward = result.reward
        done = result.done
        total_reward += reward
        step += 1
        diff_stats[acted_obs.difficulty]["reward"] += reward
        diff_stats[acted_obs.difficulty]["steps"] += 1

        outcome = _outcome(reward, action_str)
        if expected_post is None:
            raise RuntimeError(
                "run_episode requires a seed so metrics can use exact ground truth."
            )
        is_misinfo = expected_post["ground_truth"] == "misinfo"
        if is_misinfo:
            total_misinfo += 1
            if action_str == "pass":
                false_negatives += 1
        else:
            total_real += 1
            if action_str in ("flag", "label", "remove"):
                false_positives += 1

        budget_after = obs.budget_remaining
        posts_after = obs.posts_remaining
        print(
            f"  Step {step:2d} | cat={acted_obs.category:<13} diff={acted_obs.difficulty:<6} | "
            f"headline={_truncate_text(acted_obs.headline)!r}"
        )
        print(
            f"           src={acted_obs.source_reliability:.2f} "
            f"vir={acted_obs.virality_score:.2f} "
            f"fact={acted_obs.fact_check_score:.2f} "
            f"sens={acted_obs.sensationalism_score:.2f} "
            f"vel={acted_obs.engagement_velocity:.2f} | "
            f"action={action_str.upper():<6}  cost={action_cost}  reward={reward:+.1f}  "
            f"budget={budget_after:.0f}  posts_left={posts_after}  {outcome}"
        )

    elapsed = time.time() - t_start
    fpr = false_positives / total_real if total_real > 0 else 0.0
    fnr = false_negatives / total_misinfo if total_misinfo > 0 else 0.0
    budget_spent = budget_start - obs.budget_remaining  # derive from env state
    missed_posts = obs.posts_remaining if obs.budget_remaining <= 0 and obs.posts_remaining > 0 else 0

    print(
        f"\n{_summary_box(total_reward, step, diff_stats, fpr, fnr, false_positives, total_real, false_negatives, total_misinfo, elapsed, budget_spent=budget_spent, budget_start=budget_start, missed_posts=missed_posts)}"
    )

    return {
        "name": name,
        "total": total_reward,
        "steps": step,
        "diff_stats": diff_stats,
        "fpr": fpr,
        "fnr": fnr,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "total_real": total_real,
        "total_misinfo": total_misinfo,
        "elapsed": elapsed,
        "budget_spent": budget_spent,
        "budget_start": budget_start,
        "missed_posts": missed_posts,
    }


# ── main ───────────────────────────────────────────────────────────────────────


def main():
    base_url = "http://localhost:8000"
    print(f"\nConnecting to {base_url} ...")
    episode_seed = 42

    max_reward = _compute_max_reward(episode_seed)

    with MisinformationGymEnv(base_url=base_url).sync() as env:
        heuristic = run_episode(env, simple_policy, "Heuristic Agent", seed=episode_seed)
        rnd = run_episode(env, random_policy, "Random Agent", seed=episode_seed)
        llm = run_episode(env, llm_policy, "LLM Agent (gpt-oss-120b)", seed=episode_seed)

    print(f"\n{_final_table([heuristic, rnd, llm], max_reward=max_reward)}\n")


if __name__ == "__main__":
    main()
