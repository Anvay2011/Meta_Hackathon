import random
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
        "misinfo": {
            "virality": 0.72,
            "fact_check": 0.25,
            "sensationalism": 0.68,
            "engagement_velocity": 0.70,
        },
        "real": {
            "virality": 0.40,
            "fact_check": 0.68,
            "sensationalism": 0.32,
            "engagement_velocity": 0.38,
        },
        "sigma": 0.15,
    },
    "medium": {
        "misinfo": {
            "virality": 0.58,
            "fact_check": 0.42,
            "sensationalism": 0.56,
            "engagement_velocity": 0.57,
        },
        "real": {
            "virality": 0.47,
            "fact_check": 0.56,
            "sensationalism": 0.44,
            "engagement_velocity": 0.45,
        },
        "sigma": 0.18,
    },
    "hard": {
        # Key design: no single signal reliably separates misinfo from real.
        # Misinfo has HIGH source_reliability and fact_check (looks credible)
        # but the *combination* of elevated virality + engagement_velocity
        # with moderate sensationalism is the tell — only cross-signal reasoning
        # catches it.  Individual signals heavily overlap with real.
        "misinfo": {
            "virality": 0.58,
            "fact_check": 0.55,
            "sensationalism": 0.45,
            "engagement_velocity": 0.57,
        },
        "real": {
            "virality": 0.50,
            "fact_check": 0.55,
            "sensationalism": 0.42,
            "engagement_velocity": 0.48,
        },
        "sigma": 0.18,
    },
}

# ~50% of hard posts are adversarial: high-credibility misinfo or suspicious-looking real
ADVERSARIAL_RATE = 0.50


class PostGenerator:
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def _random_uuid(self) -> str:
        return "%08x-%04x-%04x-%04x-%012x" % (
            self.rng.getrandbits(32),
            self.rng.getrandbits(16),
            self.rng.getrandbits(16),
            self.rng.getrandbits(16),
            self.rng.getrandbits(48),
        )

    def generate(self, difficulty: str) -> dict:
        if difficulty not in SIGNAL_CENTERS:
            raise ValueError(f"Unknown difficulty: {difficulty!r}")
        category = self.rng.choice(list(CATEGORY_MISINFO_RATES.keys()))
        is_misinfo = self.rng.random() < CATEGORY_MISINFO_RATES[category]
        adversarial = difficulty in ("medium", "hard") and self.rng.random() < (
            ADVERSARIAL_RATE if difficulty == "hard" else ADVERSARIAL_RATE * 0.3
        )
        account = self._generate_account(difficulty, is_misinfo, adversarial)
        source_reliability = self._compute_reliability(account)

        label = "misinfo" if is_misinfo else "real"
        centers = SIGNAL_CENTERS[difficulty][label]
        sigma = SIGNAL_CENTERS[difficulty]["sigma"]

        if adversarial:
            # Flip the signal profile: misinfo gets real-looking signals and vice versa
            anti_label = "real" if is_misinfo else "misinfo"
            anti_centers = SIGNAL_CENTERS[difficulty][anti_label]
            # Stronger blend on hard so individual signals are truly misleading
            blend = 0.80 if difficulty == "hard" else 0.60
            blended = {k: blend * anti_centers[k] + (1 - blend) * centers[k] for k in centers}
            centers = blended

        return {
            "post_id": self._random_uuid(),
            "ground_truth": label,
            "category": category,
            "source_reliability": source_reliability,
            "virality_score": self._noise(centers["virality"], sigma),
            "fact_check_score": self._noise(centers["fact_check"], sigma),
            "sensationalism_score": self._noise(centers["sensationalism"], sigma),
            "engagement_velocity": self._noise(centers["engagement_velocity"], sigma),
        }

    def _generate_account(
        self, difficulty: str, is_misinfo: bool, adversarial: bool = False
    ) -> dict:
        r = self.rng
        if difficulty == "easy":
            if is_misinfo:
                return {
                    "account_age_days": r.randint(90, 300),
                    "historical_accuracy": round(r.uniform(0.25, 0.45), 4),
                    "follower_count": r.randint(3000, 8000),
                    "is_verified": r.random() < 0.05,
                    "previous_strikes": r.randint(0, 2),
                }
            else:
                return {
                    "account_age_days": r.randint(500, 3650),
                    "historical_accuracy": round(r.uniform(0.6, 1.0), 4),
                    "follower_count": r.randint(5000, 500000),
                    "is_verified": r.random() < 0.8,
                    "previous_strikes": r.randint(0, 1),
                }
        elif difficulty == "medium":
            if is_misinfo:
                return {
                    "account_age_days": r.randint(60, 800),
                    "historical_accuracy": round(r.uniform(0.2, 0.55), 4),
                    "follower_count": r.randint(200, 15000),
                    "is_verified": r.random() < 0.25,
                    "previous_strikes": r.randint(0, 2),
                }
            else:
                return {
                    "account_age_days": r.randint(200, 2500),
                    "historical_accuracy": round(r.uniform(0.45, 0.85), 4),
                    "follower_count": r.randint(800, 80000),
                    "is_verified": r.random() < 0.55,
                    "previous_strikes": r.randint(0, 1),
                }
        else:  # hard
            if adversarial:
                if is_misinfo:
                    # High-credibility source spreading misinfo
                    return {
                        "account_age_days": r.randint(800, 3650),
                        "historical_accuracy": round(r.uniform(0.65, 0.90), 4),
                        "follower_count": r.randint(50000, 500000),
                        "is_verified": True,
                        "previous_strikes": 0,
                    }
                else:
                    # Legitimate post from sketchy-looking account
                    return {
                        "account_age_days": r.randint(10, 180),
                        "historical_accuracy": round(r.uniform(0.15, 0.40), 4),
                        "follower_count": r.randint(50, 1000),
                        "is_verified": False,
                        "previous_strikes": r.randint(1, 3),
                    }
            else:
                # Non-adversarial hard: nearly identical ranges so source_reliability
                # cannot separate misinfo from real
                if is_misinfo:
                    return {
                        "account_age_days": r.randint(200, 2200),
                        "historical_accuracy": round(r.uniform(0.35, 0.75), 4),
                        "follower_count": r.randint(800, 90000),
                        "is_verified": r.random() < 0.48,
                        "previous_strikes": r.randint(0, 1),
                    }
                else:
                    return {
                        "account_age_days": r.randint(200, 2200),
                        "historical_accuracy": round(r.uniform(0.35, 0.75), 4),
                        "follower_count": r.randint(800, 90000),
                        "is_verified": r.random() < 0.50,
                        "previous_strikes": r.randint(0, 1),
                    }

    def _compute_reliability(self, account: dict) -> float:
        follower_norm = min(log10(max(0, account["follower_count"]) + 1) / log10(500_001), 1.0)
        raw = (
            0.50 * account["historical_accuracy"]
            + 0.25 * min(account["account_age_days"] / 3650, 1.0)
            + 0.10 * follower_norm
            + (0.10 if account["is_verified"] else 0.0)
            - 0.08 * account["previous_strikes"]
        )
        return round(max(0.05, min(1.0, raw)), 2)

    def _noise(self, center: float, sigma: float) -> float:
        val = center + self.rng.gauss(0, sigma)
        return round(max(0.0, min(1.0, val)), 2)
