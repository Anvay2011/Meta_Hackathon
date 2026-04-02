import random
import uuid
from math import log10

CATEGORY_MISINFO_RATES = {
    "health": 0.65,
    "politics": 0.45,
    "finance": 0.35,
    "disaster": 0.50,
    "entertainment": 0.20,
}

SIGNAL_CENTERS = {
    "easy": {
        "misinfo": {"virality": 0.88, "fact_check": 0.08, "sensationalism": 0.90, "engagement_velocity": 0.85},
        "real":    {"virality": 0.25, "fact_check": 0.88, "sensationalism": 0.10, "engagement_velocity": 0.30},
        "sigma": 0.05,
    },
    "medium": {
        "misinfo": {"virality": 0.68, "fact_check": 0.45, "sensationalism": 0.60, "engagement_velocity": 0.65},
        "real":    {"virality": 0.55, "fact_check": 0.65, "sensationalism": 0.40, "engagement_velocity": 0.50},
        "sigma": 0.15,
    },
    "hard": {
        "misinfo": {"virality": 0.94, "fact_check": 0.52, "sensationalism": 0.22, "engagement_velocity": 0.91},
        "real":    {"virality": 0.75, "fact_check": 0.58, "sensationalism": 0.68, "engagement_velocity": 0.72},
        "sigma": 0.08,
    },
}


class PostGenerator:
    def __init__(self, seed: int = None):
        self.rng = random.Random(seed)

    def generate(self, difficulty: str) -> dict:
        category = self.rng.choice(list(CATEGORY_MISINFO_RATES.keys()))
        is_misinfo = self.rng.random() < CATEGORY_MISINFO_RATES[category]
        account = self._generate_account(difficulty, is_misinfo)
        source_reliability = self._compute_reliability(account)

        label = "misinfo" if is_misinfo else "real"
        centers = SIGNAL_CENTERS[difficulty][label]
        sigma = SIGNAL_CENTERS[difficulty]["sigma"]

        return {
            "post_id": str(uuid.uuid4()),
            "ground_truth": label,
            "category": category,
            "source_reliability": source_reliability,
            "virality_score": self._noise(centers["virality"], sigma),
            "fact_check_score": self._noise(centers["fact_check"], sigma),
            "sensationalism_score": self._noise(centers["sensationalism"], sigma),
            "engagement_velocity": self._noise(centers["engagement_velocity"], sigma),
        }

    def _generate_account(self, difficulty: str, is_misinfo: bool) -> dict:
        r = self.rng
        if difficulty == "easy":
            if is_misinfo:
                return {
                    "account_age_days": r.randint(1, 90),
                    "historical_accuracy": round(r.uniform(0.0, 0.2), 4),
                    "follower_count": r.randint(50, 500),
                    "is_verified": False,
                    "previous_strikes": r.randint(2, 5),
                }
            else:
                return {
                    "account_age_days": r.randint(1000, 3650),
                    "historical_accuracy": round(r.uniform(0.8, 1.0), 4),
                    "follower_count": r.randint(10000, 500000),
                    "is_verified": True,
                    "previous_strikes": 0,
                }
        elif difficulty == "medium":
            if is_misinfo:
                return {
                    "account_age_days": r.randint(90, 500),
                    "historical_accuracy": round(r.uniform(0.3, 0.5), 4),
                    "follower_count": r.randint(500, 5000),
                    "is_verified": False,
                    "previous_strikes": r.randint(0, 2),
                }
            else:
                return {
                    "account_age_days": r.randint(300, 2000),
                    "historical_accuracy": round(r.uniform(0.6, 0.8), 4),
                    "follower_count": r.randint(1000, 50000),
                    "is_verified": r.choice([True, False]),
                    "previous_strikes": 0,
                }
        else:  # hard
            if is_misinfo:
                return {
                    "account_age_days": r.randint(1000, 3650),
                    "historical_accuracy": round(r.uniform(0.6, 0.8), 4),
                    "follower_count": r.randint(50000, 500000),
                    "is_verified": True,
                    "previous_strikes": 0,
                }
            else:
                return {
                    "account_age_days": r.randint(200, 1000),
                    "historical_accuracy": round(r.uniform(0.5, 0.7), 4),
                    "follower_count": r.randint(500, 10000),
                    "is_verified": False,
                    "previous_strikes": r.randint(0, 1),
                }

    def _compute_reliability(self, account: dict) -> float:
        raw = (
            0.50 * account["historical_accuracy"]
            + 0.25 * min(account["account_age_days"] / 3650, 1.0)
            + min(log10(account["follower_count"] + 1) / 7, 0.10)
            + (0.10 if account["is_verified"] else 0.0)
            - account["previous_strikes"] * 0.15
        )
        return round(max(0.0, min(1.0, raw)), 2)

    def _noise(self, center: float, sigma: float) -> float:
        val = center + self.rng.gauss(0, sigma)
        return round(max(0.0, min(1.0, val)), 2)
