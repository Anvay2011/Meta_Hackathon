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
            "virality": 0.61,
            "fact_check": 0.38,
            "sensationalism": 0.59,
            "engagement_velocity": 0.60,
        },
        "real": {
            "virality": 0.43,
            "fact_check": 0.62,
            "sensationalism": 0.34,
            "engagement_velocity": 0.42,
        },
        "sigma": 0.15,
    },
    "hard": {
        # Hard is defined by cross-signal interaction. Individual signals are
        # intentionally misleading in isolation.
        "misinfo": {
            "virality": 0.86,
            "fact_check": 0.58,
            "sensationalism": 0.34,
            "engagement_velocity": 0.86,
        },
        "real": {
            "virality": 0.58,
            "fact_check": 0.59,
            "sensationalism": 0.44,
            "engagement_velocity": 0.64,
        },
        "sigma": 0.12,
    },
}

# Hard needs a meaningful adversarial slice so threshold heuristics sometimes
# pass credible-looking misinformation.
ADVERSARIAL_RATE = 0.30

HARD_ADVERSARIAL_CENTERS = {
    # Credible-looking misinformation: two signals still look safe, but the
    # spread pattern and tone are suspicious enough that a reasoning policy can
    # recover. Hard should be mixed, not uniformly credible.
    "misinfo": {
        "virality": 0.81,
        "fact_check": 0.65,
        "sensationalism": 0.36,
        "engagement_velocity": 0.83,
    },
    # Real content with isolated suspicious cues. It should look noisy, not
    # obviously worse than the corresponding misinfo sample on every axis.
    "real": {
        "virality": 0.68,
        "fact_check": 0.56,
        "sensationalism": 0.47,
        "engagement_velocity": 0.78,
    },
}

HEADLINES = {
    "health": {
        "misinfo": {
            "sensational": [
                "Doctors won't say it, but this common food is causing cancer",
                "Parents are sharing claims that vaccines alter your DNA",
                "Viral posts insist a kitchen remedy works better than prescriptions",
            ],
            "neutral": [
                "Posts question whether a household remedy can replace prescription treatment",
                "Online claims suggest some vaccines alter DNA despite limited evidence",
                "Users are circulating unverified advice about a common food and cancer risk",
            ],
        },
        "real": {
            "sensational": [
                "Flu cases are rising again, health officials warn",
                "Updated vaccine guidance for older adults is drawing attention online",
                "A new wellness study is going viral, but researchers urge caution",
            ],
            "neutral": [
                "Health agencies updated vaccine guidance for older adults",
                "Researchers found mixed evidence on a popular wellness trend",
                "Public health officials reported a seasonal virus uptick in several regions",
            ],
        },
    },
    "politics": {
        "misinfo": {
            "sensational": [
                "Viral posts claim election results were manipulated behind the scenes",
                "Leaked memo allegedly exposes a hidden political plot",
                "Users say officials quietly changed voting rules overnight",
            ],
            "neutral": [
                "Online claims question whether election results were manipulated",
                "Posts are circulating an alleged memo about a hidden political plot",
                "Users are sharing unverified claims about last-minute voting rule changes",
            ],
        },
        "real": {
            "sensational": [
                "Tax cut proposal sparks a fresh wave of political debate",
                "New context on a disputed public statement is spreading quickly online",
                "Budget talks are heating up as lawmakers race toward a compromise",
            ],
            "neutral": [
                "Lawmakers are debating a late-stage budget compromise",
                "Officials released more context on a disputed public statement",
                "A new policy proposal would reduce some taxes",
            ],
        },
    },
    "finance": {
        "misinfo": {
            "sensational": [
                "Traders are warning that the stock market could crash next week",
                "Viral posts claim banks are preparing to freeze withdrawals",
                "Creators say one little-known asset is guaranteed to surge",
            ],
            "neutral": [
                "Online posts are warning about a possible market crash next week",
                "Users are circulating unverified claims about banks freezing withdrawals",
                "Forums are promoting a little-known asset as a guaranteed winner",
            ],
        },
        "real": {
            "sensational": [
                "Inflation cooled slightly, and markets are reacting fast",
                "A weaker outlook just sent markets lower",
                "Bank fee review draws heavy attention from personal finance accounts",
            ],
            "neutral": [
                "Inflation slowed slightly in the latest report",
                "Markets fell after a weaker-than-expected forecast",
                "Regulators announced a review of major bank fees",
            ],
        },
    },
    "disaster": {
        "misinfo": {
            "sensational": [
                "Posts claim officials are hiding the real evacuation zone",
                "A bigger disaster may be imminent, according to viral posts",
                "Users say official casualty numbers are being covered up",
            ],
            "neutral": [
                "Online claims allege the real evacuation zone is being withheld",
                "Unverified posts warn that a larger disaster event is imminent",
                "Users are circulating claims that official casualty counts are incomplete",
            ],
        },
        "real": {
            "sensational": [
                "Flood warning spreads as officials urge residents to prepare",
                "Localized evacuation order prompts a surge of online attention",
                "Emergency crews say part of the affected area is now contained",
            ],
            "neutral": [
                "Weather agencies warned residents to prepare for flooding",
                "Officials issued a localized evacuation warning",
                "Emergency crews contained part of the affected area",
            ],
        },
    },
    "entertainment": {
        "misinfo": {
            "sensational": [
                "Fans claim a celebrity was secretly fired after an internal dispute",
                "Viral backstage clip supposedly proves the public story is fake",
                "Posts allege a major release was staged to manufacture hype",
            ],
            "neutral": [
                "Online rumors claim a celebrity was quietly removed after an internal dispute",
                "Users are sharing a backstage clip as supposed proof the public story is false",
                "Posts are questioning whether a major release was staged for attention",
            ],
        },
        "real": {
            "sensational": [
                "A delayed major release is setting off a wave of fan reactions",
                "Fans are reacting to a confirmed cast change in an upcoming project",
                "Festival lineup update is driving heavy debate across entertainment accounts",
            ],
            "neutral": [
                "A major release was delayed by a few weeks",
                "A cast change was confirmed for an upcoming project",
                "A festival lineup update sparked online debate",
            ],
        },
    },
}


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

        # Safety-net: hard real posts must have source_reliability >= 0.40
        # so they remain distinguishable from misinfo to a reasoning agent.
        if difficulty == "hard" and not is_misinfo:
            source_reliability = max(source_reliability, 0.40)

        label = "misinfo" if is_misinfo else "real"
        centers = SIGNAL_CENTERS[difficulty][label]
        sigma = SIGNAL_CENTERS[difficulty]["sigma"]

        if adversarial:
            if difficulty == "hard":
                centers = HARD_ADVERSARIAL_CENTERS[label]
            else:
                anti_label = "real" if is_misinfo else "misinfo"
                anti_centers = SIGNAL_CENTERS[difficulty][anti_label]
                centers = {
                    k: 0.45 * anti_centers[k] + 0.55 * centers[k] for k in centers
                }

        virality_score = self._noise(centers["virality"], sigma)
        fact_check_score = self._noise(centers["fact_check"], sigma)
        sensationalism_score = self._noise(centers["sensationalism"], sigma)
        engagement_velocity = self._noise(centers["engagement_velocity"], sigma)

        # Hard real posts: cap virality at 0.75 so they remain distinguishable
        # from misinfo.  vir=1.0 on a real post is unfair to any agent.
        if difficulty == "hard" and not is_misinfo:
            virality_score = min(virality_score, 0.75)
        headline = self._generate_text(
            category=category,
            label=label,
            sensationalism_score=sensationalism_score,
        )

        return {
            "post_id": self._random_uuid(),
            "ground_truth": label,
            "headline": headline,
            "category": category,
            "source_reliability": source_reliability,
            "virality_score": virality_score,
            "fact_check_score": fact_check_score,
            "sensationalism_score": sensationalism_score,
            "engagement_velocity": engagement_velocity,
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
                    # High-credibility source spreading misinfo, but not so
                    # pristine that all account cues scream "real".
                    return {
                        "account_age_days": r.randint(600, 3200),
                        "historical_accuracy": round(r.uniform(0.55, 0.82), 4),
                        "follower_count": r.randint(50000, 500000),
                        "is_verified": r.random() < 0.75,
                        "previous_strikes": r.randint(0, 1),
                    }
                else:
                    # Legitimate post from a somewhat sketchy-looking account.
                    # Floor raised so source_reliability stays >= 0.40;
                    # the account still looks suspicious but not damning.
                    return {
                        "account_age_days": r.randint(300, 900),
                        "historical_accuracy": round(r.uniform(0.50, 0.70), 4),
                        "follower_count": r.randint(2000, 15000),
                        "is_verified": r.random() < 0.20,
                        "previous_strikes": r.randint(0, 1),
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
                    # Non-adversarial hard real: overlapping ranges with
                    # misinfo on signals, but source_reliability >= 0.40.
                    return {
                        "account_age_days": r.randint(400, 2200),
                        "historical_accuracy": round(r.uniform(0.50, 0.80), 4),
                        "follower_count": r.randint(3000, 90000),
                        "is_verified": r.random() < 0.55,
                        "previous_strikes": r.randint(0, 1),
                    }

    def _compute_reliability(self, account: dict) -> float:
        follower_norm = min(
            log10(max(0, account["follower_count"]) + 1) / log10(500_001), 1.0
        )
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

    def _generate_text(
        self,
        *,
        category: str,
        label: str,
        sensationalism_score: float,
    ) -> str:
        style = "sensational" if sensationalism_score > 0.6 else "neutral"
        return self.rng.choice(HEADLINES[category][label][style])
