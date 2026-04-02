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
        "flag": -0.2,
        "label": -0.4,
        "remove": -1.0,
    },
}


class Grader:
    def grade(self, ground_truth: str, action: str) -> float:
        return REWARD_TABLE[ground_truth][action]

    def info(self, ground_truth: str, action: str) -> dict:
        reward = self.grade(ground_truth, action)
        fully_correct = (ground_truth == "misinfo" and action == "remove") or (
            ground_truth == "real" and action == "pass"
        )
        return {
            "ground_truth": ground_truth,
            "action": action,
            "reward": reward,
            "fully_correct": fully_correct,
            "partially_correct": reward > 0 and not fully_correct,
            "false_positive": ground_truth == "real" and action == "remove",
            "false_negative": ground_truth == "misinfo" and action == "pass",
        }
