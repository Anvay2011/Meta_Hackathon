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
                "Doctors HATE this!! 😱 My aunt just cured her tumor with baking soda and I'm shook",
                "yall they literally putting dna changers in the vax we are cooked 💀",
                "why take big pharma pills when garlic literally does the exact same thing but better?? 👀",
            ],
            "neutral": [
                "swapping my prescribed meds for the lemon water trick completely cured it.",
                "the new vaccines permanently alter your dna sequences, according to researchers.",
                "these common household foods are proven to cause cancer in almost everyone.",
            ],
        },
        "real": {
            "sensational": [
                "FLU CASES ARE SPIKING AGAIN GO MASK UP IMMEDIATELY 🚨",
                "why is NO ONE talking about the new vax guidelines for old people?! 🤔",
                "that new wellness girlie trend is actually dangerous according to doctors 🛑",
            ],
            "neutral": [
                "looks like the cdc just updated the vaccine guidelines for seniors.",
                "read a study today saying that new wellness trend might not actually work 🤷‍♂️",
                "flu cases are going up again in our area, stay safe everyone",
            ],
        },
    },
    "politics": {
        "misinfo": {
            "sensational": [
                "BOMBSHELL: they literally rigged the whole election behind closed doors!! 🚨🤬",
                "LEAKED MEMO shows the crazy plot they tried to hide from us 🤯",
                "bruh they literally changed the voting rules at 3am so their guy would win 💀",
            ],
            "neutral": [
                "the election results were algorithmically manipulated to change the outcome.",
                "the leaked political memo confirms the entire plot was organized internally.",
                "officials secretly changed the voting machine rules midnight before the election.",
            ],
        },
        "real": {
            "sensational": [
                "this new tax plan is going to bankrupt the middle class!! everyone is losing their minds 🤬",
                "WAIT he actually said THAT? the full context makes it so much worse... 😳",
                "they are literally screaming at each other over the budget deal in congress r n 🍿",
            ],
            "neutral": [
                "looks like congress is finally trying to work out a budget deal tonight.",
                "the full video of that controversial quote just dropped, interesting context.",
                "reading about the new tax proposal, seems like some rates are going down",
            ],
        },
    },
    "finance": {
        "misinfo": {
            "sensational": [
                "THE MARKET IS GONNA CRASH ON MONDAY GET YOUR MONEY OUT NOW 📉🚨",
                "URGENT: Banks are freezing all withdrawals tomorrow!! 😱",
                "BUY THIS COIN NOW GUARANTEED 100x BY NEXT WEEK 🚀💰",
            ],
            "neutral": [
                "the stock market is scheduled to crash next week, insider sources confirm.",
                "major banks are planning to freeze all customer withdrawals starting tomorrow.",
                "this new altcoin is algorithmically guaranteed to produce positive returns.",
            ],
        },
        "real": {
            "sensational": [
                "INFLATION DROPPED AND THE MARKET IS ABSOLUTELY PUMPING LETS GOOO 🚀🔥",
                "market is TANKING after the terrible forecast came out today... pain 📉😩",
                "banks have been scamming us with these hidden fees and the gov is FINALLY stepping in 👏",
            ],
            "neutral": [
                "just saw the new inflation report, looks like things cooled down a bit.",
                "markets reacting pretty negatively to the new economic forecast today.",
                "glad to see regulators are finally taking a look at those annoying bank fees.",
            ],
        },
    },
    "disaster": {
        "misinfo": {
            "sensational": [
                "THEY ARE LYING TO US ABOUT THE EVACUATION ZONE I SAW THE REAL MAP 🛑🚨",
                "A WAY BIGGER EARTHQUAKE IS COMING TOMORROW GET OUT WHILE YOU CAN 😱",
                "the news is covering up the real death toll i literally know people missing 🤬",
            ],
            "neutral": [
                "officials are purposefully hiding the real evacuation zones to trap residents.",
                "an engineered magnitude 9 earthquake is scheduled to hit the coast tomorrow.",
                "the government is covering up the actual casualty numbers from the disaster.",
            ],
        },
        "real": {
            "sensational": [
                "HUGE FLOODS COMING EVERYONE PACK YOUR BAGS AND GET TO HIGH GROUND NOW 🚨🌊",
                "evacuation orders just dropped for the north side, it is literal chaos out here 😳",
                "THANK GOD they finally contained the fire near the interstate 🙏",
            ],
            "neutral": [
                "weather warning just popped up saying we might get some heavy flooding tonight.",
                "looks like my neighborhood just got put under a voluntary evacuation order.",
                "good news, emergency services say they've contained the worst of the disaster area.",
            ],
        },
    },
    "entertainment": {
        "misinfo": {
            "sensational": [
                "OMG THEY FIRED HER AND ARE TRYING TO COVER IT UP!! ☕️🍵",
                "THIS LEAKED BACKSTAGE VIDEO PROVES THE WHOLE PR RELATIONSHIP IS FAKE 🤯",
                "the entire album drop was staged for clout they played us fr 💀",
            ],
            "neutral": [
                "she was secretly fired by the studio executives, not taking a mental health break.",
                "the backstage video proves that their entire public relationship is legally contracted.",
                "the entire album drop and subsequent drama was a staged PR stunt by the label.",
            ],
        },
        "real": {
            "sensational": [
                "THEY DELAYED THE GAME BY ANOTHER MONTH IM GOING TO LOSE IT 🤬",
                "I CANNOT BELIEVE THEY RECAST HIM THIS IS GONNA BE A DISASTER 😭",
                "THE NEW FESTIVAL LINEUP IS ACTUAL TRASH EVERYONE IS SELLING THEIR TICKETS 🤮",
            ],
            "neutral": [
                "just saw they pushed back the release date for the new season a few weeks.",
                "not sure how I feel about the new casting announcement for the sequel.",
                "lineup for the festival just dropped, people have mixed feelings about it.",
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
        base_text = self.rng.choice(HEADLINES[category][label][style])
        
        hashtags = {
            "health": ["#health", "#wellness", "#medicine", "#healthtips", "#holistic", "#pharma"],
            "politics": ["#politics", "#news", "#election", "#gov", "#breaking", "#vote"],
            "finance": ["#crypto", "#stocks", "#finance", "#economy", "#investing", "#wallstreet", "#market"],
            "disaster": ["#breaking", "#emergency", "#alert", "#weather", "#update"],
            "entertainment": ["#drama", "#tea", "#celeb", "#gossip", "#exclusive", "#trending", "#popculture"],
        }
        
        # 1. Randomly add 0-2 hashtags
        num_hashtags = self.rng.randint(0, 2)
        if num_hashtags > 0:
            tags = self.rng.sample(hashtags[category], num_hashtags)
            base_text += " " + " ".join(tags)
            
        # 2. Randomly add a mention sometimes
        if self.rng.random() < 0.3:
            random_user = f"@user{self.rng.randint(1000, 99999)}"
            if self.rng.random() < 0.5:
                base_text = f"{random_user} {base_text}"
            else:
                base_text = f"{base_text} {random_user}"
                
        # 3. Random capitalization variations for neutral style
        if style == "neutral" and self.rng.random() < 0.3:
            base_text = base_text.lower()
            
        return base_text
