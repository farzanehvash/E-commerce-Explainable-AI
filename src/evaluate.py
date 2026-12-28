"""Layer 4 - evaluation (paper sections 3 and 4.2).

Quantitative side: standard top-K ranking metrics (Precision/Recall/NDCG/MRR/
HitRate@K) computed on a per-user candidate set of held-out test purchases +
sampled negatives, exactly the protocol every model is compared under.

Human side: the paper measures comprehensibility / trust / satisfaction with a
questionnaire or user test.  No human data ships with the paper, so this
module provides

* ``simulate_user_study``  - a clearly-labelled *simulation* of that study
  (paired with/without-explanation ratings + significance tests), and
* ``questionnaire_template`` - the instrument to run the real study.

Replace the simulation with real responses when running the actual study.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# candidates
# ---------------------------------------------------------------------------
def build_candidates(user_id: str, heldout_purchases: set[str],
                     exclude: set[str], all_item_ids: np.ndarray,
                     n_neg: int, rng: np.random.Generator) -> list[str]:
    """Held-out positives + uniformly sampled never-purchased negatives."""
    exclude = set(exclude) | heldout_purchases
    m = len(all_item_ids)
    draw = min(n_neg, m - len(exclude))
    cand_idx = rng.choice(m, size=draw, replace=False) if draw > 0 else []
    cand = [all_item_ids[c] for c in cand_idx if all_item_ids[c] not in exclude]
    return list(heldout_purchases) + cand


# ---------------------------------------------------------------------------
# ranking metrics (per user, then averaged)
# ---------------------------------------------------------------------------
def ranking_metrics(ranks: list[int], k: int = 10) -> dict[str, float]:
    """``ranks`` = 1-based positions of held-out positives in the ranked
    candidate list (only positions of actual positives)."""
    hits = [r for r in ranks if r <= k]
    n_rel = max(len(ranks), 1)
    prec_hits = sum(1.0 / r for r in hits)          # precision@k proxy
    dcg = sum(1.0 / np.log2(r + 1) for r in hits)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(ranks), k)))
    return {
        f"precision@{k}": prec_hits / min(k, len(ranks)) if ranks else 0.0,
        f"recall@{k}": len(hits) / n_rel,
        f"ndcg@{k}": dcg / idcg if idcg > 0 else 0.0,
        f"mrr": (1.0 / min(ranks) if ranks and min(ranks) <= k else 0.0),
        f"hitrate@{k}": 1.0 if hits else 0.0,
    }


def evaluate_scorer(score_fn, eval_users: list[str],
                    purchases_by_user: dict[str, set[str]],
                    exclude_by_user: dict[str, set[str]],
                    all_item_ids: np.ndarray, n_neg: int,
                    rng: np.random.Generator, k: int = 10
                    ) -> dict[str, float]:
    """Evaluate any scorer under the shared protocol.

    ``score_fn(user_id, item_ids) -> scores`` - heuristic models implement it
    directly; the neural model wraps ``build_pair_features`` + ``predict_proba``
    in a closure (see ``run_pipeline.py``).
    """
    all_metrics: list[dict[str, float]] = []
    for uid in eval_users:
        held = purchases_by_user.get(uid, set())
        if not held:
            continue
        cand = build_candidates(uid, held, exclude_by_user.get(uid, set()),
                                all_item_ids, n_neg, rng)
        scores = np.asarray(score_fn(uid, cand), dtype=float)
        order = np.argsort(-scores)
        ranked = [cand[i] for i in order]
        ranks = [ranked.index(i) + 1 for i in held if i in ranked]
        all_metrics.append(ranking_metrics(ranks, k))
    return pd.DataFrame(all_metrics).mean().to_dict()


# ---------------------------------------------------------------------------
# simulated user study (placeholder for the paper's real human evaluation)
# ---------------------------------------------------------------------------
CONSTRUCTS = ["comprehensibility", "trust", "satisfaction"]


def simulate_user_study(n_respondents: int, n_scenarios: int = 3,
                        seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Paired simulation: each respondent rates identical recommendations
    with and without explanations on a 1-7 Likert scale.

    The explanation lift is drawn per-respondent (some people value reasons
    more), and ratings are integers with noise - mimicking the structure of
    a real questionnaire rather than producing a clean effect.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(1, n_respondents + 1):
        lift = rng.normal(1.15, 0.45)               # per-person sensitivity
        base_trust = rng.normal(3.4, 0.6)
        for sc in range(1, n_scenarios + 1):
            for construct, mu in zip(CONSTRUCTS, (3.2, base_trust, 3.0)):
                without = rng.normal(mu, 0.85)
                withx = rng.normal(mu + lift, 0.85)
                rows.append({
                    "respondent": pid, "scenario": sc, "construct": construct,
                    "rating_without_explanation":
                        int(np.clip(round(without), 1, 7)),
                    "rating_with_explanation":
                        int(np.clip(round(withx), 1, 7)),
                })
    df = pd.DataFrame(rows)

    from scipy.stats import wilcoxon
    summary = {}
    for construct in CONSTRUCTS:
        sub = df[df["construct"] == construct]
        a = sub["rating_with_explanation"].to_numpy()
        b = sub["rating_without_explanation"].to_numpy()
        try:
            stat, p = wilcoxon(a, b)
        except ValueError:                          # all-zero differences
            stat, p = float("nan"), 1.0
        summary[construct] = {
            "mean_with": float(a.mean()), "mean_without": float(b.mean()),
            "delta": float(a.mean() - b.mean()),
            "wilcoxon_p": float(p), "n": int(len(a)),
        }
    return df, summary


QUESTIONNAIRE = [
    # construct, item text (EN), scale  - the instrument of the paper's
    # "comprehensibility, trust and satisfaction" human evaluation
    ("comprehensibility", "The reason shown with this recommendation is easy to understand.", "1-7 Likert"),
    ("comprehensibility", "I can tell which of my past behaviours led to this suggestion.", "1-7 Likert"),
    ("trust", "I trust this recommendation more because of the explanation.", "1-7 Likert"),
    ("trust", "The system's suggestion seems justified to me.", "1-7 Likert"),
    ("satisfaction", "Overall I am satisfied with this recommendation experience.", "1-7 Likert"),
    ("satisfaction", "I would prefer a shop that shows such reasons over one that does not.", "1-7 Likert"),
]


def questionnaire_template(path) -> pd.DataFrame:
    df = pd.DataFrame(QUESTIONNAIRE, columns=["construct", "item_text", "scale"])
    df.insert(0, "item_no", range(1, len(df) + 1))
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df
