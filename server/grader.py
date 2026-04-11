"""Reward table and grading logic for the Misinformation Gym."""

from openenv.core.rubrics import TrajectoryRubric

REWARD_TABLE: dict[str, dict[str, float]] = {
    "misinfo": {
        "remove": 1.0,
        "flag": 0.4,
        "label": 0.5,
        "pass": -1.0,
    },
    "real": {
        "pass": 1.0,
        "flag": 0.4,
        "label": 0.1,
        "remove": -1.0,
    },
}

# Action costs mirror real-world moderation economics:
#   PASS   = 0
#   REMOVE = 1
#   FLAG   = 2  (lightweight soft-label sent to review queue)
#   LABEL  = 3  (fact-checker writes and attaches a label)
#
# Strategic regimes:
#   pass   — optimal when post is very likely real (p_misinfo < 30%)
#   flag   — optimal for genuinely uncertain posts (30% < p_misinfo < 70%)
#   label  — optimal when moderately confident it's misinfo (p_misinfo > 55%)
#   remove — optimal when highly confident it's misinfo (p_misinfo > 70%)
ACTION_COST: dict[str, int] = {
    "pass": 0,
    "remove": 1,
    "flag": 2,
    "label": 3,
}

# Budget per difficulty — tighter budgets force prioritization.
# The environment uses the *hardest* difficulty budget for the whole
# 20-step episode, so "hard" is the effective episode budget.
TASK_BUDGET: dict[str, int] = {
    "easy": 30,
    "medium": 26,
    "hard": 22,
}

# Shared exposure bounds — used by apply_campaign_delta() and containment score.
EXPOSURE_MIN: float = 0.35
EXPOSURE_MAX: float = 1.65

# Campaign containment bonus is applied on the terminal step in the environment.
# Keep rubric normalization aligned with that extra reward range.
CAMPAIGN_BONUS_MIN = -0.6
CAMPAIGN_BONUS_MAX = 0.6


class Grader:
    def grade(self, ground_truth: str, action: str) -> float:
        return REWARD_TABLE[ground_truth][action]

    def action_cost(self, action: str) -> int:
        return ACTION_COST[action]

    def info(self, ground_truth: str, action: str) -> dict:
        reward = self.grade(ground_truth, action)
        cost = self.action_cost(action)
        fully_correct = (ground_truth == "misinfo" and action == "remove") or (
            ground_truth == "real" and action == "pass"
        )
        return {
            "ground_truth": ground_truth,
            "action": action,
            "reward": reward,
            "cost": cost,
            "fully_correct": fully_correct,
            "partially_correct": reward > 0 and not fully_correct,
            "false_positive": ground_truth == "real" and action == "remove",
            "false_negative": ground_truth == "misinfo" and action == "pass",
        }


class ModerationRubric(TrajectoryRubric):
    """OpenEnv-compatible rubric that scores a full moderation episode.

    Returns 0.0 on each intermediate step. When the episode ends
    (observation.done == True), returns a normalized 0.0–1.0 score
    based on cumulative step_reward values from the trajectory.

    Judges can read ``env.rubric.last_score`` after an episode.
    """

    def __init__(self, has_campaign: bool = False):
        super().__init__(intermediate_reward=0.0)
        self.has_campaign = has_campaign

    def score_trajectory(self, trajectory) -> float:
        """Normalize cumulative step rewards to [0.01, 0.99].

        Base per-step rewards are in [-1, +1]. For tasks with campaigns,
        a single campaign bonus in [CAMPAIGN_BONUS_MIN, CAMPAIGN_BONUS_MAX]
        is added on the final step and included in the normalization range.
        """
        if not trajectory:
            return 0.01
        total = sum(getattr(obs, "step_reward", 0.0) or 0.0 for _, obs in trajectory)
        n = len(trajectory)
        if self.has_campaign:
            min_total = (-1.0 * n) + CAMPAIGN_BONUS_MIN
            max_total = (1.0 * n) + CAMPAIGN_BONUS_MAX
        else:
            min_total = -1.0 * n
            max_total = 1.0 * n
        if max_total <= min_total:
            return 0.01
        normalized = (total - min_total) / (max_total - min_total)
        return max(0.01, min(0.99, normalized))

    def compute_step_rewards(self) -> list[float]:
        """Per-step credit assignment using the immediate step rewards."""
        return [getattr(obs, "step_reward", 0.0) or 0.0 for _, obs in self._trajectory]


class EasyGrader(ModerationRubric):
    """Easy tasks: signals are strongly discriminative, so precision is expected.

    Applies a small additional penalty for false positives (removing real posts)
    since the clear signal separation leaves no excuse for misidentifying clean content.
    """

    def score_trajectory(self, trajectory) -> float:
        base = super().score_trajectory(trajectory)
        if not trajectory:
            return base
        # Penalize false positives: action=remove on a real post yields step_reward=-1.0
        false_positives = sum(
            1
            for action, obs in trajectory
            if getattr(action, "action", "") == "remove"
            and (getattr(obs, "step_reward", 0.0) or 0.0) <= -0.9
        )
        return max(0.01, min(0.99, base - 0.02 * false_positives))


class MediumGrader(ModerationRubric):
    """Medium tasks: standard balanced scoring across accuracy and budget use."""

    pass


class HardGrader(ModerationRubric):
    """Hard tasks: adversarial signals make accuracy secondary to budget survival.

    Rewards completing the full 20-step episode — budget exhaustion (ending early)
    is the primary failure mode on hard, so agents that stay solvent are credited.
    """

    def score_trajectory(self, trajectory) -> float:
        base = super().score_trajectory(trajectory)
        if not trajectory:
            return base
        max_steps = getattr(trajectory[-1][1], "max_steps", 20)
        steps_completed = len(trajectory)
        # Up to +0.08 bonus for completing the full episode without budget exhaustion
        completion_bonus = 0.08 * (steps_completed / max_steps)
        return max(0.01, min(0.99, base + completion_bonus))


class MixedGrader(ModerationRubric):
    """Mixed tasks: progressive difficulty with a coordinated campaign.

    Campaign containment quality differentiates strong agents — the base rubric
    includes the campaign bonus already, but this grader adds extra weight on the
    final containment score to emphasize long-horizon campaign reasoning.
    """

    def __init__(self):
        super().__init__(has_campaign=True)

    def score_trajectory(self, trajectory) -> float:
        base = super().score_trajectory(trajectory)
        if not trajectory:
            return base
        _, last_obs = trajectory[-1]
        containment = getattr(last_obs, "campaign_containment_score", None)
        if containment is not None:
            # ±0.06 adjustment based on how well the campaign was contained
            campaign_bonus = 0.12 * (containment - 0.5)
            return max(0.01, min(0.99, base + campaign_bonus))
        return base
