"""Reward table and grading logic for the Misinformation Gym."""

REWARD_TABLE: dict[str, dict[str, float]] = {
    "misinfo": {
        "remove": 1.0,
        "label": 0.5,
        "flag": 0.3,
        "pass": -1.0,
    },
    "real": {
        "pass": 1.0,
        "flag": 0.25,
        "label": 0.1,
        "remove": -1.0,
    },
}

# Action costs mirror real-world moderation economics:
#   PASS   = 0  (automated, nothing happens)
#   REMOVE = 1  (automated, one click)
#   LABEL  = 4  (requires a fact-checker to write and attach a label)
#   FLAG   = 6  (sends to human review queue — most expensive)
ACTION_COST: dict[str, int] = {
    "pass": 0,
    "remove": 1,
    "label": 4,
    "flag": 6,
}

# Budget per difficulty — tighter budgets force prioritization.
# The environment uses the *hardest* difficulty budget for the whole
# 20-step episode, so "hard" is the effective episode budget.
TASK_BUDGET: dict[str, int] = {
    "easy": 30,
    "medium": 26,
    "hard": 22,
}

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
