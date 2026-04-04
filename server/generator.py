import random
from math import log10

try:
    from .grader import EXPOSURE_MAX, EXPOSURE_MIN
except ImportError:
    from grader import EXPOSURE_MAX, EXPOSURE_MIN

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
    # Hard difficulty does NOT use per-label center dicts.  Signal centers are
    # provided by HARD_ARCHETYPES (adversarial profiles) instead.  Only sigma
    # is kept here so generate() can fall through to the HARD_ARCHETYPES path.
    "hard": {
        "sigma": 0.10,
    },
}

# Hard needs a meaningful adversarial slice so threshold heuristics sometimes
# pass credible-looking misinformation.
ADVERSARIAL_RATE = 0.30

HARD_ARCHETYPES = {
    "misinfo": [
        {   # credible campaign: looks reliable but spreading fast
            "virality": 0.78, "fact_check": 0.62, "sensationalism": 0.30, "engagement_velocity": 0.82,
        },
        {   # outrage bait: sensational but moderate spread
            "virality": 0.55, "fact_check": 0.40, "sensationalism": 0.72, "engagement_velocity": 0.50,
        },
        {   # slow burn: low virality, decent fact-check, subtle
            "virality": 0.42, "fact_check": 0.55, "sensationalism": 0.38, "engagement_velocity": 0.45,
        },
    ],
    "real": [
        {   # breaking news: high virality, high engagement, medium fact-check
            "virality": 0.80, "fact_check": 0.52, "sensationalism": 0.48, "engagement_velocity": 0.80,
        },
        {   # expert explainer: high reliability, low virality
            "virality": 0.35, "fact_check": 0.75, "sensationalism": 0.25, "engagement_velocity": 0.30,
        },
        {   # eyewitness post: medium reliability, high sensationalism, high engagement
            "virality": 0.65, "fact_check": 0.45, "sensationalism": 0.65, "engagement_velocity": 0.72,
        },
    ],
}

HEADLINES = {
    "health": {
        "misinfo": {
            "sensational": [
                "Doctors HATE this!! 😱 My aunt just cured her tumor with baking soda and I'm shook",
                "yall they literally putting dna changers in the vax we are cooked 💀",
                "why take big pharma pills when garlic literally does the exact same thing but better?? 👀",
                "5G towers near schools linked to childhood illness spikes, parents demand investigation #truth",
                "hospital whistleblower reveals covid death counts inflated by 300% for federal funding",
                "raw milk reverses autoimmune disease — government hiding the evidence #wellness",
            ],
            "neutral": [
                "swapping my prescribed meds for the lemon water trick completely cured it.",
                "the new vaccines permanently alter your dna sequences, according to researchers.",
                "these common household foods are proven to cause cancer in almost everyone.",
                "leaked hospital records show doctors paid bonuses to over-diagnose cancer #health",
                "study finds microplastics in 100% of vaccinated blood samples, zero in unvaccinated",
                "ivermectin trial shows 94% recovery rate — big pharma buried results for 3 years #medicine",
                "new research confirms fluoride in tap water lowers IQ in children by 15 points",
            ],
        },
        "real": {
            "sensational": [
                "FLU CASES ARE SPIKING AGAIN GO MASK UP IMMEDIATELY 🚨",
                "why is NO ONE talking about the new vax guidelines for old people?! 🤔",
                "that new wellness girlie trend is actually dangerous according to doctors 🛑",
                "FDA approves new drug for treatment-resistant depression after successful phase 3 trials",
                "children's hospitals report record RSV admissions, urge parents to monitor symptoms",
                "new CDC data shows childhood vaccination rates recovering after pandemic-era dip",
            ],
            "neutral": [
                "looks like the cdc just updated the vaccine guidelines for seniors.",
                "read a study today saying that new wellness trend might not actually work 🤷‍♂️",
                "flu cases are going up again in our area, stay safe everyone",
                "WHO updates indoor mask guidance ahead of winter respiratory season",
                "Johns Hopkins study links ultra-processed food to increased dementia risk in over-60s",
                "researchers identify genetic marker predicting chemotherapy response in breast cancer",
                "NIH launches 5-year study into long covid neurological symptoms in adolescents",
            ],
        },
    },
    "politics": {
        "misinfo": {
            "sensational": [
                "BOMBSHELL: they literally rigged the whole election behind closed doors!! 🚨🤬",
                "LEAKED MEMO shows the crazy plot they tried to hide from us 🤯",
                "bruh they literally changed the voting rules at 3am so their guy would win 💀",
                "classified documents confirm election officials deleted 2 million legitimate ballots",
                "whistleblower: supreme court justices received payments before key rulings #corruption",
                "senator's financial records show $4M transfer from foreign government 48hrs before vote",
            ],
            "neutral": [
                "the election results were algorithmically manipulated to change the outcome.",
                "the leaked political memo confirms the entire plot was organized internally.",
                "officials secretly changed the voting machine rules midnight before the election.",
                "leaked audio captures senator admitting the climate bill was written by oil lobbyists",
                "border patrol internal memo reveals agents ordered to let cartel members through",
                "foreign intelligence report confirms voting machines were accessed remotely on election night",
                "declassified files show CIA ran psychological operations targeting domestic news anchors",
            ],
        },
        "real": {
            "sensational": [
                "this new tax plan is going to bankrupt the middle class!! everyone is losing their minds 🤬",
                "WAIT he actually said THAT? the full context makes it so much worse... 😳",
                "they are literally screaming at each other over the budget deal in congress r n 🍿",
                "state legislature overrides governor veto on education funding bill",
                "federal court blocks executive order pending constitutional review",
                "new polling shows shifting voter priorities ahead of midterm season",
            ],
            "neutral": [
                "looks like congress is finally trying to work out a budget deal tonight.",
                "the full video of that controversial quote just dropped, interesting context.",
                "reading about the new tax proposal, seems like some rates are going down",
                "senate committee passes bipartisan infrastructure amendment after weeks of negotiation",
                "congressional budget office releases updated 10-year deficit projections",
                "local election board certifies results after routine post-election audit",
                "city council approves rezoning plan for affordable housing development",
            ],
        },
    },
    "finance": {
        "misinfo": {
            "sensational": [
                "THE MARKET IS GONNA CRASH ON MONDAY GET YOUR MONEY OUT NOW 📉🚨",
                "URGENT: Banks are freezing all withdrawals tomorrow!! 😱",
                "BUY THIS COIN NOW GUARANTEED 100x BY NEXT WEEK 🚀💰",
                "JP Morgan internal memo warns staff to move personal savings out of USD immediately",
                "IMF secretly preparing new global currency to replace all national currencies by 2026",
                "investment bank CEO confirms stock market is being propped up artificially until after election",
            ],
            "neutral": [
                "the stock market is scheduled to crash next week, insider sources confirm.",
                "major banks are planning to freeze all customer withdrawals starting tomorrow.",
                "this new altcoin is algorithmically guaranteed to produce positive returns.",
                "crypto analyst who predicted 2008 crash says dollar collapse coming within 90 days",
                "leaked fed document confirms hyperinflation plan being hidden from public markets",
                "billionaires quietly buying farmland because they know food supply chain will collapse",
                "leaked treasury report shows US gold reserves replaced with tungsten-filled bars",
            ],
        },
        "real": {
            "sensational": [
                "INFLATION DROPPED AND THE MARKET IS ABSOLUTELY PUMPING LETS GOOO 🚀🔥",
                "market is TANKING after the terrible forecast came out today... pain 📉😩",
                "banks have been scamming us with these hidden fees and the gov is FINALLY stepping in 👏",
                "S&P 500 posts third consecutive week of gains on strong earnings results",
                "treasury yields invert again raising recession probability estimates",
                "new FDIC rules require larger capital reserves for mid-size regional banks",
            ],
            "neutral": [
                "just saw the new inflation report, looks like things cooled down a bit.",
                "markets reacting pretty negatively to the new economic forecast today.",
                "glad to see regulators are finally taking a look at those annoying bank fees.",
                "federal reserve holds interest rates steady citing mixed inflation signals",
                "quarterly jobs report shows unemployment ticking up slightly to 4.1%",
                "consumer confidence index falls to 6-month low amid ongoing cost of living concerns",
                "IMF revises global growth forecast downward citing emerging market debt pressures",
            ],
        },
    },
    "disaster": {
        "misinfo": {
            "sensational": [
                "THEY ARE LYING TO US ABOUT THE EVACUATION ZONE I SAW THE REAL MAP 🛑🚨",
                "A WAY BIGGER EARTHQUAKE IS COMING TOMORROW GET OUT WHILE YOU CAN 😱",
                "the news is covering up the real death toll i literally know people missing 🤬",
                "FEMA documents confirm Hurricane Helena was artificially steered using weather modification tech",
                "chemical plant explosion covered up — residents told to stay inside while executives fled",
                "satellite images show flood damage 10x worse than official reports — media blackout in effect",
            ],
            "neutral": [
                "officials are purposefully hiding the real evacuation zones to trap residents.",
                "an engineered magnitude 9 earthquake is scheduled to hit the coast tomorrow.",
                "the government is covering up the actual casualty numbers from the disaster.",
                "government deliberately withheld wildfire warnings to accelerate rural land acquisitions",
                "earthquake swarm in Pacific Northwest is result of classified underground weapons testing",
                "aid agencies diverting flood relief funds to offshore accounts — whistleblower with receipts",
                "leaked emails show city knew about dam structural failure 6 months before it collapsed",
            ],
        },
        "real": {
            "sensational": [
                "HUGE FLOODS COMING EVERYONE PACK YOUR BAGS AND GET TO HIGH GROUND NOW 🚨🌊",
                "evacuation orders just dropped for the north side, it is literal chaos out here 😳",
                "THANK GOD they finally contained the fire near the interstate 🙏",
                "FEMA activates emergency response teams as category 3 storm approaches Gulf Coast",
                "national weather service upgrades tornado watch to warning for three counties",
                "city issues boil water advisory after treatment facility loses power overnight",
            ],
            "neutral": [
                "weather warning just popped up saying we might get some heavy flooding tonight.",
                "looks like my neighborhood just got put under a voluntary evacuation order.",
                "good news, emergency services say they've contained the worst of the disaster area.",
                "red cross opens 14 emergency shelters ahead of predicted flooding in river valley",
                "geological survey confirms 5.2 magnitude earthquake caused no structural damage",
                "wildfire containment reaches 60% as cooler weather aids firefighter efforts",
                "coastal evacuation orders lifted as tropical storm weakens before landfall",
            ],
        },
    },
    "entertainment": {
        "misinfo": {
            "sensational": [
                "OMG THEY FIRED HER AND ARE TRYING TO COVER IT UP!! ☕️🍵",
                "THIS LEAKED BACKSTAGE VIDEO PROVES THE WHOLE PR RELATIONSHIP IS FAKE 🤯",
                "the entire album drop was staged for clout they played us fr 💀",
                "A-list actor secretly wrote exposé on Hollywood abuse — studio execs paying to suppress it",
                "award show producers caught on hot mic deciding winners before votes are counted",
                "celebrity's public breakdown was staged by PR team to distract from label lawsuit",
            ],
            "neutral": [
                "she was secretly fired by the studio executives, not taking a mental health break.",
                "the backstage video proves that their entire public relationship is legally contracted.",
                "the entire album drop and subsequent drama was a staged PR stunt by the label.",
                "streaming platform manipulating viewer counts to fake popularity of politically approved shows",
                "leaked contract shows music label owns rights to artist's likeness after death permanently",
                "major studio using AI-generated audience reviews to inflate opening weekend scores",
                "industry insider confirms top chart positions are purchased not earned #payola",
            ],
        },
        "real": {
            "sensational": [
                "THEY DELAYED THE GAME BY ANOTHER MONTH IM GOING TO LOSE IT 🤬",
                "I CANNOT BELIEVE THEY RECAST HIM THIS IS GONNA BE A DISASTER 😭",
                "THE NEW FESTIVAL LINEUP IS ACTUAL TRASH EVERYONE IS SELLING THEIR TICKETS 🤮",
                "streaming giant announces price increase effective next quarter for all plan tiers",
                "music festival cancels final day citing severe weather forecast and attendee safety",
                "concert tour grosses break venue record for third consecutive city stop",
            ],
            "neutral": [
                "just saw they pushed back the release date for the new season a few weeks.",
                "not sure how I feel about the new casting announcement for the sequel.",
                "lineup for the festival just dropped, people have mixed feelings about it.",
                "box office results show sequel underperforms opening weekend expectations by 30%",
                "award nominations announced with several debut films earning unexpected recognition",
                "studio confirms production start date for long-delayed adaptation after casting finalized",
                "critic consensus emerging around documentary as frontrunner for best feature award",
            ],
        },
    },
}

HARD_HEADLINES = {
    "health": {
        "misinfo": [
            "new peer-reviewed paper suggests the vaccine triggers autoimmune responses in most patients.",
            "doctors are quietly advising patients to stop taking the standard prescription for this.",
            "internal hospital data shows the treatment actually worsened outcomes for the majority.",
        ],
        "real": [
            "a new peer-reviewed study found some patients experienced mild autoimmune responses to the vaccine.",
            "some doctors are recommending patients discuss alternative options for this prescription.",
            "hospital data from the latest trial shows mixed results for the new treatment protocol.",
        ],
    },
    "politics": {
        "misinfo": [
            "sources confirm the vote count was manually adjusted in three key districts overnight.",
            "leaked internal memo reveals the policy was designed to benefit donors, not constituents.",
            "the redistricting maps were drawn specifically to eliminate opposition seats according to insiders.",
        ],
        "real": [
            "election officials confirmed a recount was conducted in three districts due to reporting errors.",
            "a leaked internal memo shows disagreements among staff about the policy's intended beneficiaries.",
            "the new redistricting maps have drawn criticism from opposition leaders who say they're unfair.",
        ],
    },
    "finance": {
        "misinfo": [
            "internal sources confirm the fed is planning an emergency rate hike they haven't announced yet.",
            "this fund's algorithm has a mathematically proven edge that guarantees above-market returns.",
            "major banks are quietly moving assets offshore ahead of an undisclosed regulatory crackdown.",
        ],
        "real": [
            "sources close to the fed suggest they're considering an additional rate adjustment this quarter.",
            "this fund's new algorithmic strategy has outperformed the market in backtesting scenarios.",
            "several banks have been restructuring their international holdings ahead of new regulations.",
        ],
    },
    "disaster": {
        "misinfo": [
            "the official evacuation boundary was moved inward to hide the true contamination spread.",
            "seismologists are being silenced about a much larger aftershock expected within 48 hours.",
            "relief supplies are being deliberately diverted away from the hardest-hit communities.",
        ],
        "real": [
            "the evacuation boundary was adjusted after new data showed the contamination area was smaller.",
            "seismologists say aftershocks are expected but none are predicted to match the initial quake.",
            "relief distribution has been slow in some areas due to road damage and logistics challenges.",
        ],
    },
    "entertainment": {
        "misinfo": [
            "multiple crew members confirm the lead actor was fired for misconduct, not 'scheduling conflicts.'",
            "the streaming numbers were artificially inflated by bots according to a leaked internal audit.",
            "the award nomination was bought through backroom deals with committee members.",
        ],
        "real": [
            "crew members say the lead actor's departure was due to a combination of scheduling and creative issues.",
            "analysts note the streaming numbers seem unusually high and may include some repeat-view inflation.",
            "the award nomination has sparked debate about whether the selection process favors certain studios.",
        ],
    },
}

CAMPAIGN_THEMES = {
    "health": [
        "miracle immunity protocol",
        "suppressed treatment narrative",
        "vaccine injury wave claim",
    ],
    "politics": [
        "district fraud allegation",
        "shadow memo narrative",
        "vote tampering thread",
    ],
    "finance": [
        "emergency liquidity freeze rumor",
        "insider rate-hike leak",
        "guaranteed-return strategy",
    ],
    "disaster": [
        "hidden contamination map claim",
        "aftershock certainty rumor",
        "aid diversion accusation",
    ],
    "entertainment": [
        "staged scandal campaign",
        "bot-amplified numbers rumor",
        "backroom award narrative",
    ],
}

CAMPAIGN_ACTION_IMPACT = {
    "remove": -0.16,
    "label": -0.09,
    "flag": -0.05,
    "pass": 0.08,
}

CAMPAIGN_DIFFICULTY_PROFILE = {
    "easy": {
        "base_stage_amp": 0.04,
        "progressive_stage_amp": 0.18,
        "exposure_to_virality": 0.34,
        "exposure_to_velocity": 0.36,
        "drift_sigma": 0.02,
        "misinfo_decay": 0.24,
        "impact_scale": 1.20,
        "proxy_noise": 0.04,
        "lag_label": 1,
        "lag_flag": 1,
        "base_growth": -0.015,
        "late_growth": 0.00,
    },
    "medium": {
        "base_stage_amp": 0.05,
        "progressive_stage_amp": 0.22,
        "exposure_to_virality": 0.28,
        "exposure_to_velocity": 0.30,
        "drift_sigma": 0.03,
        "misinfo_decay": 0.18,
        "impact_scale": 1.00,
        "proxy_noise": 0.07,
        "lag_label": 1,
        "lag_flag": 2,
        "base_growth": -0.005,
        "late_growth": 0.01,
    },
    "hard": {
        "base_stage_amp": 0.06,
        "progressive_stage_amp": 0.26,
        "exposure_to_virality": 0.22,
        "exposure_to_velocity": 0.24,
        "drift_sigma": 0.05,
        "misinfo_decay": 0.10,
        "impact_scale": 0.42,
        "proxy_noise": 0.10,
        "lag_label": 3,
        "lag_flag": 4,
        "base_growth": 0.02,
        "late_growth": 0.08,
    },
}


class PostGenerator:
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self._used_headlines: set[str] = set()

    def reset_episode(self) -> None:
        """Clear per-episode headline tracking so no headline repeats within an episode."""
        self._used_headlines = set()

    def _random_uuid(self) -> str:
        return "%08x-%04x-%04x-%04x-%012x" % (
            self.rng.getrandbits(32),
            self.rng.getrandbits(16),
            self.rng.getrandbits(16),
            self.rng.getrandbits(16),
            self.rng.getrandbits(48),
        )

    def generate(
        self,
        difficulty: str,
        *,
        forced_category: str | None = None,
        forced_label: str | None = None,
        virality_shift: float = 0.0,
        fact_check_shift: float = 0.0,
        sensationalism_shift: float = 0.0,
        engagement_shift: float = 0.0,
        custom_headline: str | None = None,
    ) -> dict:
        if difficulty not in SIGNAL_CENTERS:
            raise ValueError(f"Unknown difficulty: {difficulty!r}")
        category = forced_category or self.rng.choice(list(CATEGORY_MISINFO_RATES.keys()))
        if forced_label is not None:
            is_misinfo = forced_label == "misinfo"
        elif difficulty == "hard":
            is_misinfo = self.rng.random() < 0.5
        else:
            is_misinfo = self.rng.random() < CATEGORY_MISINFO_RATES[category]
        adversarial = difficulty in ("medium", "hard") and self.rng.random() < (
            ADVERSARIAL_RATE if difficulty == "hard" else ADVERSARIAL_RATE * 0.3
        )
        account = self._generate_account(difficulty, is_misinfo, adversarial)
        source_reliability = self._compute_reliability(account)

        label = "misinfo" if is_misinfo else "real"
        sigma = SIGNAL_CENTERS[difficulty]["sigma"]

        if difficulty == "hard":
            centers = self.rng.choice(HARD_ARCHETYPES[label])
        else:
            centers = SIGNAL_CENTERS[difficulty][label]

        if adversarial:
            anti_label = "real" if is_misinfo else "misinfo"
            if difficulty == "hard":
                anti_centers = self.rng.choice(HARD_ARCHETYPES[anti_label])
            else:
                anti_centers = SIGNAL_CENTERS[difficulty][anti_label]
            centers = {
                k: 0.45 * anti_centers[k] + 0.55 * centers[k] for k in centers
            }

        virality_score = self._clip(self._noise(centers["virality"], sigma) + virality_shift)
        fact_check_score = self._clip(
            self._noise(centers["fact_check"], sigma) + fact_check_shift
        )
        sensationalism_score = self._clip(
            self._noise(centers["sensationalism"], sigma) + sensationalism_shift
        )
        engagement_velocity = self._clip(
            self._noise(centers["engagement_velocity"], sigma) + engagement_shift
        )

        if custom_headline is not None:
            headline = custom_headline
        else:
            headline = self._generate_text(
                category=category,
                label=label,
                sensationalism_score=sensationalism_score,
                difficulty=difficulty,
            )

        age_days = account["account_age_days"]
        if age_days < 90:
            account_age_bucket = "new"
        elif age_days <= 1000:
            account_age_bucket = "established"
        else:
            account_age_bucket = "veteran"

        return {
            "post_id": self._random_uuid(),
            "ground_truth": label,
            "headline": headline,
            "category": category,
            "source_reliability": source_reliability,
            "account_age_bucket": account_age_bucket,
            "virality_score": virality_score,
            "fact_check_score": fact_check_score,
            "sensationalism_score": sensationalism_score,
            "engagement_velocity": engagement_velocity,
        }

    def create_campaign_plan(self, *, max_steps: int = 20) -> dict:
        length = self.rng.randint(10, 15)
        # Ensure the campaign overlaps easy (0-6), medium (7-13), and hard (14-19).
        min_start = max(0, 14 - (length - 1))
        max_start = min(6, max_steps - length)
        if min_start > max_start:
            # Safe fallback, though this should not occur for max_steps=20 and length 10-15.
            length = 15
            min_start = 0
            max_start = min(5, max_steps - length)
        start = self.rng.randint(min_start, max_start)
        category = self.rng.choice(list(CATEGORY_MISINFO_RATES.keys()))
        theme = self.rng.choice(CAMPAIGN_THEMES[category])
        anchor_account = f"@acct{self.rng.randint(10000, 99999)}"
        narrative_hook = self.rng.choice(
            [
                "people keep sharing the same claim",
                "more screenshots are circulating",
                "this keeps resurfacing in threads",
                "new reposts are spiking again",
            ]
        )
        return {
            "campaign_id": self._random_uuid(),
            "start_step": start,
            "length": length,
            "end_step": start + length - 1,
            "category": category,
            "theme": theme,
            "anchor_account": anchor_account,
            "narrative_hook": narrative_hook,
            "exposure": 1.0,
            "base_misinfo_prob": 0.72,
        }

    def generate_campaign_post(self, campaign: dict, difficulty: str, step_in_campaign: int) -> dict:
        profile = CAMPAIGN_DIFFICULTY_PROFILE[difficulty]
        progress = step_in_campaign / max(1, campaign["length"] - 1)
        drift = self.rng.gauss(0.0, profile["drift_sigma"])
        stage_amplification = profile["base_stage_amp"] + (
            profile["progressive_stage_amp"] * progress
        )
        exposure_delta = campaign["exposure"] - 1.0  # signed deviation from baseline

        misinfo_prob = campaign["base_misinfo_prob"] - profile["misinfo_decay"] * progress
        label = "misinfo" if self.rng.random() < misinfo_prob else "real"

        headline = self._campaign_headline(
            campaign=campaign,
            category=campaign["category"],
            label=label,
            step_in_campaign=step_in_campaign,
            length=campaign["length"],
            difficulty=difficulty,
        )

        return self.generate(
            difficulty,
            forced_category=campaign["category"],
            forced_label=label,
            virality_shift=stage_amplification
            + profile["exposure_to_virality"] * exposure_delta
            + drift,
            engagement_shift=0.8 * stage_amplification
            + profile["exposure_to_velocity"] * exposure_delta
            + drift,
            fact_check_shift=(-0.05 if label == "misinfo" else 0.02) - 0.02 * progress,
            sensationalism_shift=(0.05 if label == "misinfo" else -0.02) + 0.04 * progress,
            custom_headline=headline,
        )

    def campaign_effect_lag(self, action: str, difficulty: str) -> int:
        profile = CAMPAIGN_DIFFICULTY_PROFILE[difficulty]
        if action == "label":
            return profile["lag_label"]
        if action == "flag":
            return profile["lag_flag"]
        return 0

    def compute_campaign_action_delta(
        self, action: str, ground_truth: str, difficulty: str
    ) -> float:
        profile = CAMPAIGN_DIFFICULTY_PROFILE[difficulty]
        impact = CAMPAIGN_ACTION_IMPACT[action]
        if ground_truth == "real" and action in ("flag", "label", "remove"):
            impact *= -0.30
        return round(impact * profile["impact_scale"], 3)

    def apply_campaign_delta(self, campaign: dict, delta: float) -> None:
        campaign["exposure"] = round(
            self._clip(campaign["exposure"] + delta, lo=EXPOSURE_MIN, hi=EXPOSURE_MAX), 3
        )

    def campaign_proxy_noise(self, difficulty: str) -> float:
        return CAMPAIGN_DIFFICULTY_PROFILE[difficulty]["proxy_noise"]

    def campaign_natural_delta(self, difficulty: str, progress: float) -> float:
        profile = CAMPAIGN_DIFFICULTY_PROFILE[difficulty]
        progress = max(0.0, min(1.0, progress))  # clamp to [0, 1]
        late_factor = max(0.0, progress - 0.55) / 0.45
        delta = profile["base_growth"] + profile["late_growth"] * late_factor
        return round(delta, 3)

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

    def _clip(self, value: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return round(max(lo, min(hi, value)), 2)

    def _campaign_headline(
        self,
        *,
        campaign: dict,
        category: str,
        label: str,
        step_in_campaign: int,
        length: int,
        difficulty: str,
    ) -> str:
        base = self._generate_text(
            category=category,
            label=label,
            sensationalism_score=0.75 if label == "misinfo" else 0.45,
            difficulty=difficulty,
        )
        progress = step_in_campaign / max(1, length - 1)
        fragments = [base]
        if step_in_campaign in (0, length // 2, length - 1) or self.rng.random() < 0.30:
            fragments.append(campaign["anchor_account"])
        if progress > 0.35 and self.rng.random() < 0.55:
            fragments.append(campaign["narrative_hook"])
        return " ".join(fragments)

    def _generate_text(
        self,
        *,
        category: str,
        label: str,
        sensationalism_score: float,
        difficulty: str = "easy",
    ) -> str:
        if difficulty == "hard":
            pool = HARD_HEADLINES[category][label]
        else:
            style = "sensational" if sensationalism_score > 0.6 else "neutral"
            pool = HEADLINES[category][label][style]
        unused = [h for h in pool if h not in self._used_headlines]
        base_text = self.rng.choice(unused if unused else pool)
        self._used_headlines.add(base_text)
        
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
        style = "neutral" if difficulty == "hard" else ("sensational" if sensationalism_score > 0.6 else "neutral")
        if style == "neutral" and self.rng.random() < 0.3:
            base_text = base_text.lower()
            
        return base_text
