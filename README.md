"""Reference implementation of the paper:

    "An Implementation Framework for Explainable AI to Improve Transparency
     in E-Commerce Recommender Systems"

The code follows the paper's four-layer pipeline:

    Layer 1  ->  src/preprocessing.py    (data preparation, anonymisation, split)
    Layer 2  ->  src/models.py           (popularity / item-CF baselines + deep MLP)
    Layer 3  ->  src/xai.py              (SHAP attribution -> natural-language reasons)
    Layer 4  ->  src/evaluate.py         (ranking metrics + simulated user study)
"""
"""Central configuration for the whole pipeline (paper section 4.1).

Every tunable knob lives here so an experiment can be reproduced or varied by
editing a single file.
"""
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

GLOBAL_SEED = 42

# ---------------------------------------------------------------------------
# Layer 1 - synthetic e-commerce data + preprocessing
# ---------------------------------------------------------------------------
CATEGORIES = [
    "Electronics", "Fashion", "Home & Kitchen", "Books",
    "Sports", "Beauty", "Toys", "Grocery",
]

# Product nouns used only to build readable item titles.
CATEGORY_WORDS = {
    "Electronics": ["Wireless Headset", "Smart Charger", "Bluetooth Speaker",
                    "Smartwatch", "USB Hub", "Power Bank"],
    "Fashion": ["Cotton T-Shirt", "Denim Jacket", "Running Shoes",
                "Leather Belt", "Winter Coat", "Knit Scarf"],
    "Home & Kitchen": ["Blender", "Coffee Maker", "Non-stick Pan",
                       "Table Lamp", "Storage Box", "Cushion Set"],
    "Books": ["Novel Edition", "Cookbook", "Science Guide",
              "History Volume", "Comic Collection", "Language Course"],
    "Sports": ["Yoga Mat", "Dumbbell Set", "Jump Rope",
               "Cycling Helmet", "Football", "Hiking Socks"],
    "Beauty": ["Face Cream", "Shampoo Set", "Lip Balm",
               "Perfume Spray", "Hair Serum", "Nail Kit"],
    "Toys": ["Building Blocks", "Puzzle Box", "Remote Car",
             "Board Game", "Plush Bear", "Model Kit"],
    "Grocery": ["Coffee Pack", "Green Tea", "Pasta Box",
                "Olive Oil", "Honey Jar", "Nut Mix"],
}


@dataclass
class DataConfig:
    n_users: int = 1200
    n_items: int = 600
    n_categories: int = 8
    n_brands: int = 24
    # category vocabulary used downstream (cat matrices, recency codes).
    # The MovieLens adapter overrides this with its genre buckets.
    categories: tuple = tuple(CATEGORIES)

    # behaviour of the simulated shoppers
    exploit_prob: float = 0.85       # share of interactions driven by taste
    activity_shape: float = 6.0      # Gamma(shape, scale) interactions per user
    activity_scale: float = 6.0

    # spurious "train-window promotion": promo items sell better ONLY during
    # the first 80 % of the timeline (train window).  A recommender that
    # blindly trusts the promo flag overfits a correlation that disappears in
    # validation / test - exactly the kind of hidden bias the paper wants the
    # XAI layer to expose (paper sections 2 / 4.1.3).
    promo_prevalence: float = 0.25
    promo_boost: float = 0.85
    promo_window: float = 0.80       # active while t < promo_window * t_max

    # dirty-data injection (so Layer-1 cleaning is a real step, paper 4.1.1)
    duplicate_frac: float = 0.015
    null_frac: float = 0.008
    n_bad_price_items: int = 6       # items with corrupted (<=0) price

    # sampling of labelled pairs
    neg_per_pos_train: int = 4
    neg_per_pos_eval: int = 3

    # temporal split quantiles of purchase timestamps (paper section 3)
    train_q: float = 0.80
    val_q: float = 0.90


# ---------------------------------------------------------------------------
# Layer 2 - models
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    hidden: tuple = (128, 64, 32)
    dropout: float = 0.15
    epochs: int = 50                 # paper Figure 3: 50 training epochs
    lr: float = 1e-3
    batch_size: int = 256
    weight_decay: float = 1e-5


# ---------------------------------------------------------------------------
# Layer 3 - explainability
# ---------------------------------------------------------------------------
@dataclass
class XAIConfig:
    n_background: int = 100          # SHAP background samples
    n_val_pairs_for_shap: int = 2000  # pairs used for the feature audit
    n_explain_users: int = 6          # users whose recommendations get reasons
    top_n_explain: int = 5            # top-K items per user to explain
    prune_tolerance: float = 0.003   # min val AUC drop to keep a feature
    max_reasons: int = 3              # reasons shown per recommendation


# ---------------------------------------------------------------------------
# Layer 4 - evaluation
# ---------------------------------------------------------------------------
@dataclass
class EvalConfig:
    k: int = 10                       # top-K cutoff
    n_simulated_respondents: int = 200


# ---------------------------------------------------------------------------
# Feature engineering (Layer 1 output, Layer 2 input)
# ---------------------------------------------------------------------------
# Informative features reconstruct the signals the generator actually used:
# taste similarity to past purchases, price fit, brand affinity, quality.
INFORMATIVE_FEATURES = [
    "cat_affinity",       # share of the user's train purchases in the item category
    "is_top_cat",         # 1 if the item is in the user's favourite category
    "recency_cat_match",  # 1 if the item matches the user's most recent purchase
    "price_fit",          # gaussian closeness of price to the user's usual spend
    "brand_affinity",     # share of the user's purchases from this brand
    "item_rating",        # average customer rating of the item
    "item_popularity",    # normalised view count (train window)
]

# Distractor features carry no (or spurious) signal.  The XAI audit in
# src/xai.py is expected to prune them (paper 4.1.3).
DISTRACTOR_FEATURES = [
    "promo_flag",        # spurious: boosted sales in the train window only
    "warehouse_code",    # pure noise
    "shipping_weight",   # pure noise
    "color_code",        # pure noise
    "listing_dow",      # pure noise
]

ALL_FEATURES = INFORMATIVE_FEATURES + DISTRACTOR_FEATURES


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, PROC_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
"""Synthetic e-commerce dataset generator (input of Layer 1).

The paper (section 3) works with "permitted user-item interaction data:
views, clicks, add-to-cart and purchases, together with descriptive item
features".  No dataset was published with the paper, so this module produces a
controlled e-commerce corpus with exactly those ingredients:

    users.csv    anonymisable user records (with deliberately injected PII
                 columns so that Layer-1 anonymisation has something to do)
    items.csv    catalogue with category, brand, price, rating, popularity and
                 the distractor attributes used by the XAI audit
    events.csv   view / click / cart / purchase events with timestamps
    reviews.csv star ratings attached to purchases

Purchases are driven by a latent taste profile per user (category weights,
price tier, brand affinity) plus item quality, and exploration noise.  A
"promotion" that is only active during the first 80 % of the timeline creates
a spurious correlation that a transparent pipeline should detect and prune.

Run ``python -m src.data_generator`` to regenerate the raw CSV files.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (CATEGORIES, CATEGORY_WORDS, DataConfig, GLOBAL_SEED,
                     RAW_DIR)

# Relative price level of each category (log-scale).
CATEGORY_PRICE_LEVEL = {
    "Electronics": 4.7, "Fashion": 4.0, "Home & Kitchen": 4.2, "Books": 3.4,
    "Sports": 4.1, "Beauty": 3.8, "Toys": 3.9, "Grocery": 3.2,
}
# Brands 0..3 belong mostly to Electronics, etc.  We simply assign each brand
# a home category so "brand affinity" and "category affinity" are correlated
# but not identical.
BRANDS_PER_CATEGORY = 3


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_users(cfg: DataConfig, rng: np.random.Generator) -> pd.DataFrame:
    n = cfg.n_users
    cat_prefs = rng.dirichlet(np.full(cfg.n_categories, 1.2), size=n)
    price_mu = rng.normal(3.9, 0.45, size=n)          # log-price sweet spot
    price_sigma = rng.uniform(0.35, 0.7, size=n)
    fav_brands = np.stack([
        rng.choice(cfg.n_brands, size=2, replace=False) for _ in range(n)
    ])
    brand_pref = np.zeros((n, cfg.n_brands))
    for u in range(n):
        brand_pref[u, fav_brands[u]] = rng.uniform(0.4, 1.0, size=2)
    activity = (rng.gamma(cfg.activity_shape, cfg.activity_scale, size=n)
                ).astype(int) + 8

    users = pd.DataFrame({
        # Deliberate PII: Layer 1 must strip / hash these columns.
        "user_id": [f"cust-{i:05d}" for i in range(n)],
        "full_name": [f"Customer {i:05d}" for i in range(n)],
        "email": [f"customer{i:05d}@example-shop.com" for i in range(n)],
        "signup_region": rng.choice(["north", "south", "east", "west"], size=n),
        "activity_level": activity,
        # latent profile (kept for reproducibility / debugging only)
        "price_mu_latent": price_mu.round(4),
        "price_sigma_latent": price_sigma.round(4),
    })
    return users, cat_prefs, price_mu, price_sigma, brand_pref, activity


def generate_items(cfg: DataConfig,
                   rng: np.random.Generator) -> pd.DataFrame:
    m = cfg.n_items
    cats = rng.choice(cfg.n_categories, size=m)
    n_brands_per_cat = BRANDS_PER_CATEGORY
    item_brands = np.array([
        c * n_brands_per_cat + rng.integers(0, n_brands_per_cat) for c in cats
    ])
    price_log = np.array([
        CATEGORY_PRICE_LEVEL[CATEGORIES[c]] + rng.normal(0, 0.35)
        for c in cats
    ])
    price = np.clip(np.exp(price_log), 4.0, 3000.0).round(2)
    rating = np.clip(rng.normal(4.0, 0.35, size=m), 1.0, 5.0).round(2)

    titles = [
        f"{CATEGORY_WORDS[CATEGORIES[c]][rng.integers(0, 6)]} "
        f"{CATEGORIES[c].split()[0]} #{idx:04d}"
        for idx, c in enumerate(cats)
    ]

    items = pd.DataFrame({
        "item_id": [f"SKU-{i:05d}" for i in range(m)],
        "title": titles,
        "category": [CATEGORIES[c] for c in cats],
        "brand_id": item_brands,
        "price": price,
        "avg_rating": rating,
        # distractor attributes consumed by the XAI audit
        "promo_flag": (rng.random(m) < cfg.promo_prevalence).astype(int),
        "warehouse_code": rng.integers(1, 6, size=m),
        "shipping_weight": rng.normal(1.0, 0.25, size=m).round(3),
        "color_code": rng.integers(0, 10, size=m),
        "listing_dow": rng.integers(1, 8, size=m),
    })

    # Corrupt a few prices so Layer-1 cleaning has a repair case too.
    bad = rng.choice(m, size=cfg.n_bad_price_items, replace=False)
    items.loc[bad, "price"] = -items.loc[bad, "price"]
    return items


def generate_events(cfg: DataConfig, items: pd.DataFrame, cat_prefs,
                    price_mu, price_sigma, brand_pref, activity,
                    rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate browsing funnel: view -> click -> cart -> purchase.

    The probability of advancing grows with an affinity score that combines
    the user's latent taste and the item's attributes - the same signals that
    the feature builder of Layer 1 will later reconstruct from behaviour.
    """
    m = cfg.n_items
    item_cat = items["category"].map(CATEGORIES.index).to_numpy()
    item_brand = items["brand_id"].to_numpy()
    # corrupted prices (injected below by generate_items) must not poison the
    # simulation with NaNs - clamp before the log
    item_price_log = np.log(np.abs(items["price"].to_numpy()).clip(min=0.5))
    item_rating = items["avg_rating"].to_numpy()
    t_max = 100.0

    rows = []
    reviews = []
    purchase_memory = {}          # user -> set(item ids already bought)

    for u in range(cfg.n_users):
        n_int = int(activity[u])
        exploit = rng.random(n_int) < cfg.exploit_prob
        for k in range(n_int):
            if exploit[k]:
                cat = rng.choice(cfg.n_categories, p=cat_prefs[u])
                idx_in_cat = np.where(item_cat == cat)[0]
                i = idx_in_cat[rng.integers(0, len(idx_in_cat))]
            else:                 # exploration: uniformly random catalogue walk
                i = rng.integers(0, m)
            if i in purchase_memory.setdefault(u, set()):
                continue          # one-off purchases keep the eval clean

            aff = (1.6 * cat_prefs[u, item_cat[i]]
                   + 0.9 * np.exp(-((item_price_log[i] - price_mu[u]) ** 2)
                                  / (2 * price_sigma[u] ** 2))
                   + 0.7 * brand_pref[u, item_brand[i]]
                   + 0.6 * (item_rating[i] - 3.5) / 1.5)

            t = rng.uniform(0.0, t_max)
            # spurious promo boost, train window only
            if t < cfg.promo_window * t_max and items["promo_flag"].iat[i]:
                aff += cfg.promo_boost

            r = rng.random()
            if r < _sigmoid(3.0 * (aff - 1.25)):
                etype = "purchase"
                purchase_memory[u].add(i)
                stars = int(np.clip(
                    round(2.0 + 2.8 * min(aff, 2.0) / 2.0 + rng.normal(0, 0.7)),
                    1, 5))
                reviews.append({"user_idx": u, "item_idx": i, "stars": stars})
            elif r < _sigmoid(3.0 * (aff - 1.25)) + 0.30 * _sigmoid(2.5 * (aff - 1.0)):
                etype = "cart"
            elif r < _sigmoid(3.0 * (aff - 1.25)) + 0.30 * _sigmoid(2.5 * (aff - 1.0)) \
                    + 0.35 * _sigmoid(2.0 * (aff - 0.7)):
                etype = "click"
            else:
                etype = "view"
            rows.append({"user_idx": u, "item_idx": i, "event_type": etype,
                         "timestamp": round(t, 4)})

    events = pd.DataFrame(rows)
    # dirty-data injection (cleaned again in Layer 1)
    dups = events.sample(frac=cfg.duplicate_frac, random_state=GLOBAL_SEED)
    events = pd.concat([events, dups], ignore_index=True)
    return events, pd.DataFrame(reviews)


def generate_all(cfg: DataConfig | None = None,
                 seed: int = GLOBAL_SEED) -> dict[str, pd.DataFrame]:
    cfg = cfg or DataConfig()
    rng = np.random.default_rng(seed)

    users, cat_prefs, price_mu, price_sigma, brand_pref, activity = \
        generate_users(cfg, rng)
    items = generate_items(cfg, rng)
    events, reviews = generate_events(cfg, items, cat_prefs, price_mu,
                                      price_sigma, brand_pref, activity, rng)

    # translate internal indices back to string ids
    events["user_id"] = users["user_id"].to_numpy()[events["user_idx"].astype("Int64")]
    events["item_id"] = items["item_id"].to_numpy()[events["item_idx"].astype("Int64")]
    reviews["user_id"] = users["user_id"].to_numpy()[reviews["user_idx"]]
    reviews["item_id"] = items["item_id"].to_numpy()[reviews["item_idx"]]
    events = events.drop(columns=["user_idx", "item_idx"])
    reviews = reviews.drop(columns=["user_idx", "item_idx"])

    # dirty-data injection on the readable tables (cleaned again in Layer 1)
    nulls = events.sample(frac=cfg.null_frac, random_state=GLOBAL_SEED + 1).index
    events.loc[nulls, "item_id"] = np.nan

    return {"users": users, "items": items, "events": events, "reviews": reviews}


def save_raw(tables: dict[str, pd.DataFrame]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(RAW_DIR / f"{name}.csv", index=False, encoding="utf-8")


def main() -> None:
    tables = generate_all()
    save_raw(tables)
    ev = tables["events"]
    print(f"users   : {len(tables['users']):>6} rows")
    print(f"items   : {len(tables['items']):>6} rows")
    print(f"events  : {len(ev):>6} rows  "
          f"({(ev['event_type'] == 'purchase').sum()} purchases)")
    print(f"reviews : {len(tables['reviews']):>6} rows")
    print(f"saved to: {RAW_DIR}")


if __name__ == "__main__":
    main()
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
"""Figure generation - the paper's three figures plus four extra views.

Figure 1  the four-stage pipeline diagram (paper section 4)
Figure 2  model-comparison bars - drawn from the metrics this repo actually
          measures (the paper's 72/85/89% are its own runs; ours are reported
          honestly from outputs/metrics_by_model.csv)
Figure 3  training-loss curve of the deep recommender
Figure 4  feature-transparency audit: attribution vs out-of-window utility
Figure 5  simulated user study: ratings with vs without explanations
Figure 6  attribution summary: how strongly the model uses each feature
Figure 7  corpus overview: what the data actually looks like
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ACCENT = "#2c6fbb"
ACCENT_LIGHT = "#a9cbe8"
GREY = "#555555"


def fig1_pipeline(path) -> None:
    stages = [
        ("1. Data Preparation",
         "collect views / clicks / carts / purchases\nclean, anonymise, temporal split"),
        ("2. Recommendation Core",
         "score every user-item pair\n(CF baseline + deep model)"),
        ("3. Explainability Layer",
         "attribute score to features\nprune spurious evidence"),
        ("4. Dual Evaluation",
         "ranking metrics (precision)\n+ human trust / comprehensibility"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 3.6))
    ax.axis("off")
    n = len(stages)
    box_w, box_h, gap = 0.20, 0.52, 0.055
    x0 = (1 - n * box_w - (n - 1) * gap) / 2
    for i, (title, body) in enumerate(stages):
        x = x0 + i * (box_w + gap)
        face = ACCENT_LIGHT if i % 2 == 0 else "#dfe9f5"
        box = FancyBboxPatch((x, 0.24), box_w, box_h,
                             boxstyle="round,pad=0.012,rounding_size=0.02",
                             linewidth=1.4, edgecolor=ACCENT, facecolor=face)
        ax.add_patch(box)
        ax.text(x + box_w / 2, 0.66, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#123c69")
        ax.text(x + box_w / 2, 0.40, body, ha="center", va="center",
                fontsize=8.2, color=GREY)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch(
                (x + box_w + 0.004, 0.50), (x + box_w + gap - 0.004, 0.50),
                arrowstyle="-|>", mutation_scale=22, linewidth=2.0, color=ACCENT))
    ax.text(0.5, 0.94,
            "Explainable-AI recommendation pipeline: transparency runs through "
            "all four stages, not bolted on at the end",
            ha="center", fontsize=10.5, style="italic", color=GREY)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig2_model_comparison(metrics: "dict[str, dict[str, float]]", path,
                          k: int = 10) -> None:
    models = list(metrics.keys())
    series = [(f"recall@{k}", f"Recall@{k}"), (f"ndcg@{k}", f"NDCG@{k}"),
              (f"hitrate@{k}", f"HitRate@{k}")]
    x = np.arange(len(models))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    colors = ["#9fc5e8", "#2c6fbb", "#123c69"]
    for j, (key, label) in enumerate(series):
        vals = [metrics[m].get(key, 0.0) for m in models]
        bars = ax.bar(x + (j - 1) * width, vals, width, label=label,
                      color=colors[j], edgecolor="white")
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("score (higher is better)")
    ax.set_title("Recommendation quality by model - shared candidate protocol\n"
                 "(measured on this repo's data; not the paper's own numbers)",
                 fontsize=11)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig3_loss_curve(history: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(history["epoch"], history["train_loss"], "o-", color=ACCENT,
            linewidth=2, label="train BCE loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("binary cross-entropy loss")
    ax.set_title(f"Training loss of the deep recommender "
                 f"(epochs {history['epoch'][0]}–{history['epoch'][-1]})")
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(history["epoch"], history["val_auc"], "s--", color="#c0504d",
             linewidth=1.6, label="validation AUC")
    ax2.set_ylabel("validation AUC", color="#c0504d")
    ax2.tick_params(axis="y", colors="#c0504d")

    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# extra figures (4-7)
# ---------------------------------------------------------------------------
def fig4_feature_audit(audit: "pd.DataFrame", path) -> None:
    """Transparency audit: was the model *using* each feature (mean |attribu-
    tion| on train pairs) and does it actually *help* out of window (ΔAUC when
    the feature is permuted on validation pairs)?"""
    a = audit.copy()
    order = a["mean_abs_attribution_train"].to_numpy(float).argsort()
    a = a.iloc[order].reset_index(drop=True)
    names = a["feature"].to_numpy()
    kinds = a["kind"].to_numpy()
    pruned = a["verdict"].str.startswith("prune").to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.6), sharey=True)
    y = np.arange(len(a))

    for ax, col, xlabel in (
            (ax1, "mean_abs_attribution_train",
             "mean |attribution| on train pairs (model used it?)"),
            (ax2, "utility_val_delta_auc",
             "Δ validation AUC when permuted (it helps out of window?)")):
        colors = [(GREY if k == "distractor" else ACCENT) for k in kinds]
        bars = ax.barh(y, a[col].to_numpy(float), color=colors,
                       edgecolor="white", height=0.72)
        ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [f"{n}  ✂pruned" if p else n for n, p in zip(names, pruned)],
            fontsize=8.5)
    ax1.set_xlim(0, a["mean_abs_attribution_train"].max() * 1.18)
    ax2.set_xlim(0, max(a["utility_val_delta_auc"].max(), 1e-3) * 1.25)

    fig.legend(handles=[Patch(facecolor=ACCENT, label="informative"),
                        Patch(facecolor=GREY, label="distractor")],
               loc="upper right", fontsize=9)
    fig.suptitle("Layer-3 feature-transparency audit - what the model used "
                 "vs what genuinely helps", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig5_user_study(study: "pd.DataFrame", summary: dict, path) -> None:
    """Simulated questionnaire: paired with/without-explanation ratings per
    construct, with the delta and Wilcoxon p-value of the paired test."""
    constructs = list(summary.keys())
    x = np.arange(len(constructs))
    width = 0.34
    without = [summary[c]["mean_without"] for c in constructs]
    withx = [summary[c]["mean_with"] for c in constructs]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    b1 = ax.bar(x - width / 2, without, width, label="without explanation",
                color=ACCENT_LIGHT, edgecolor="white")
    b2 = ax.bar(x + width / 2, withx, width, label="with explanation",
                color=ACCENT, edgecolor="white")
    ax.bar_label(b1, fmt="%.2f", fontsize=8.5, padding=2)
    ax.bar_label(b2, fmt="%.2f", fontsize=8.5, padding=2)

    for i, c in enumerate(constructs):
        s = summary[c]
        ax.annotate(
            f"Δ {s['delta']:+.2f}\np = {s['wilcoxon_p']:.1e} (n={s['n']})",
            xy=(i, max(s["mean_with"], s["mean_without"])),
            xytext=(i, min(s["mean_with"], s["mean_without"]) / 2.0),
            ha="center", fontsize=8.5, color="#123c69")

    ax.set_xticks(x)
    ax.set_xticklabels(constructs, fontsize=10)
    ax.set_ylim(0, 7.4)
    ax.set_ylabel("mean rating (1-7 Likert)")
    ax.set_title("Simulated user study - effect of explanations "
                 "(placeholder for the real questionnaire)", fontsize=11)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig6_shap_summary(attr: np.ndarray, feature_names: list, path,
                      max_swarm: int = 400, seed: int = 0) -> None:
    """How strongly the model leans on each feature: mean |attribution| bars
    plus the signed attribution distribution (mini-beeswarm) per feature."""
    means = np.abs(attr).mean(axis=0)
    order = means.argsort()
    names = [feature_names[j] for j in order]
    rng = np.random.default_rng(seed)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.4),
                                   gridspec_kw={"width_ratios": (2, 3)},
                                   sharey=True)
    y = np.arange(len(names))
    from .config import INFORMATIVE_FEATURES
    colors = [(GREY if n not in INFORMATIVE_FEATURES else ACCENT)
              for n in names]
    bars = ax1.barh(y, means[order], color=colors, edgecolor="white",
                    height=0.72)
    ax1.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2)
    ax1.set_xlabel("mean |attribution|", fontsize=9)
    ax1.grid(axis="x", alpha=0.3)

    lim = np.abs(attr).max()
    for row, j in enumerate(order):
        vals = attr[:, j]
        if len(vals) > max_swarm:
            vals = rng.choice(vals, size=max_swarm, replace=False)
        ax2.scatter(vals, row + rng.uniform(-0.28, 0.28, size=len(vals)),
                    s=6, alpha=0.45, color=colors[row], edgecolors="none")
    ax2.axvline(0, color=GREY, linewidth=1, alpha=0.6)
    ax2.set_xlabel("signed attribution per pair (pushes score up ⟶)",
                   fontsize=9)
    ax2.set_xlim(-lim, lim)
    ax2.grid(axis="x", alpha=0.3)

    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.5)
    fig.legend(handles=[Patch(facecolor=ACCENT, label="informative"),
                        Patch(facecolor=GREY, label="distractor")],
               loc="upper right", fontsize=9)
    fig.suptitle("Attribution summary of the deep model "
                 "(validation pairs) - strength and direction per feature",
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig7_data_overview(windows: "dict[str, pd.DataFrame]",
                       items: "pd.DataFrame", reviews: "pd.DataFrame",
                       categories: list, bounds: "tuple[float, float]",
                       path) -> None:
    """Corpus dashboard: where purchases concentrate, how ratings look, how
    behaviour spreads over the temporal windows, and what tops the charts."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # (a) purchases per category
    ax = axes[0, 0]
    pur = pd.concat([w[w["event_type"] == "purchase"] for w
                     in windows.values()])
    counts = pur.merge(items[["item_id", "category"]],
                       on="item_id")["category"].value_counts() \
        .reindex(categories, fill_value=0)
    ax.bar(range(len(counts)), counts.to_numpy(), color=ACCENT,
           edgecolor="white")
    ax.bar_label(ax.containers[0], fmt="%d", fontsize=7.5, padding=2)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index, rotation=30, ha="right", fontsize=8)
    ax.set_title("purchases per category", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # (b) rating distribution
    ax = axes[0, 1]
    rating_col = next(c for c in ("review_score", "rating", "stars")
                      if c in reviews.columns)
    vals = reviews[rating_col].value_counts().sort_index()
    ax.bar(vals.index.to_numpy(), vals.to_numpy(), color=ACCENT,
           edgecolor="white")
    ax.bar_label(ax.containers[0], fmt="%d", fontsize=7.5, padding=2)
    ax.set_xticks(vals.index.to_numpy())
    ax.set_xlabel("rating")
    ax.set_title("rating distribution", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # (c) events over time with the temporal split shading
    ax = axes[1, 0]
    t_min = min(df["timestamp"].min() for df in windows.values())
    t_max = max(df["timestamp"].max() for df in windows.values())
    n_bins = 40
    bins = np.linspace(t_min, t_max, n_bins + 1)
    for w_name, color in (("train", "#9fc5e8"), ("val", "#e6a23c"),
                          ("test", "#c0504d")):
        df = windows[w_name]
        ax.hist(df["timestamp"], bins=bins, color=color, alpha=0.75,
                label=w_name, edgecolor="white", linewidth=0.2)
    for b in bounds:
        ax.axvline(b, color=GREY, linestyle="--", linewidth=1)
    ax.set_xlabel("timestamp")
    ax.set_ylabel("events")
    ax.set_title("behaviour over time - grey dashes mark the split points",
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # (d) top items by purchases
    ax = axes[1, 1]
    top = pur["item_id"].value_counts().head(10)
    titles = items.set_index("item_id")["title"].reindex(top.index)
    y = np.arange(len(top))[::-1]
    ax.barh(y, top.to_numpy(), color=ACCENT, edgecolor="white")
    ax.bar_label(ax.containers[0], fmt="%d", fontsize=7.5, padding=2)
    labels = [str(t)[:38] for t in titles]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("top-10 items by purchases", fontsize=10)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Corpus overview - the data behind every other figure",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
"""Layer 2 - recommendation models (paper section 4.1.2).

Three rankers share one scoring interface ``score(user_id, item_ids) -> probs``:

* ``PopularityModel``  - naive baseline (what an shop shows without any ML)
* ``ItemCF``           - the "traditional collaborative" baseline of Figure 2
                         (item-item cosine similarity over train purchases)
* ``MLPRecommender``   - the deep model: a small MLP over the behavioural +
                         catalogue features engineered in Layer 1, trained
                         with binary cross-entropy exactly like the paper's
                         50-epoch training run of Figure 3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .config import ModelConfig


class PopularityModel:
    """Ranks candidates by train-window view/click popularity."""

    def __init__(self, items: pd.DataFrame, item_pop: np.ndarray):
        self.item_pos = {it: i for i, it in enumerate(items["item_id"])}
        self.item_pop = item_pop

    def score(self, user_id: str, item_ids: list[str]) -> np.ndarray:
        idx = np.array([self.item_pos[i] for i in item_ids], dtype=int)
        return self.item_pop[idx]


class ItemCF:
    """Item-item collaborative filtering with cosine similarity computed on
    the binary user-item purchase matrix of the train window."""

    def __init__(self):
        self.user_pos: dict[str, int] = {}
        self.item_pos: dict[str, int] = {}
        self.item_ids: np.ndarray | None = None
        self.sim: np.ndarray | None = None
        self.user_vec: np.ndarray | None = None

    def fit(self, purchases: pd.DataFrame, user_ids: np.ndarray,
            item_ids: np.ndarray) -> "ItemCF":
        self.user_pos = {u: i for i, u in enumerate(user_ids)}
        self.item_pos = {i: j for j, i in enumerate(item_ids)}
        self.item_ids = item_ids

        x = np.zeros((len(user_ids), len(item_ids)), dtype=np.float32)
        rows = purchases["user_id"].map(self.user_pos).to_numpy()
        cols = purchases["item_id"].map(self.item_pos).to_numpy()
        ok = (rows >= 0) & (cols >= 0)
        x[rows[ok], cols[ok]] = 1.0

        norms = np.linalg.norm(x, axis=0, keepdims=True)
        xn = x / np.maximum(norms, 1e-9)
        self.sim = xn.T @ xn                       # (M, M)
        np.fill_diagonal(self.sim, 0.0)            # do not recommend what is bought
        self.user_vec = x
        return self

    def score(self, user_id: str, item_ids: list[str]) -> np.ndarray:
        u = self.user_pos.get(user_id)
        idx = np.array([self.item_pos[i] for i in item_ids], dtype=int)
        if u is None:                              # cold user: no CF signal
            return np.zeros(len(idx))
        return (self.user_vec[u] @ self.sim)[idx]


class MLPRecommender(nn.Module):
    """Feed-forward scorer over Layer-1 features -> purchase probability."""

    def __init__(self, n_features: int, cfg: ModelConfig | None = None):
        super().__init__()
        cfg = cfg or ModelConfig()
        layers, prev = [], n_features
        for h in cfg.hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(cfg.dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # keep the (n, 1) output shape - shap's torch explainers index the
        # output dimensionally and fail on 1-D tensors
        return self.net(x)


def train_mlp(x_train: np.ndarray, y_train: np.ndarray,
              x_val: np.ndarray, y_val: np.ndarray,
              cfg: ModelConfig | None = None,
              seed: int = 0, verbose: bool = True
              ) -> tuple[MLPRecommender, dict]:
    """BCE training with the paper's 50-epoch schedule; returns the model and
    the loss/AUC history used by Figure 3."""
    cfg = cfg or ModelConfig()
    torch.manual_seed(seed)
    model = MLPRecommender(x_train.shape[1], cfg)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32),
                       torch.tensor(y_train, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
    x_val_t = torch.tensor(x_val, dtype=torch.float32)

    history = {"epoch": [], "train_loss": [], "val_auc": []}
    model.train()
    for epoch in range(1, cfg.epochs + 1):
        total, n = 0.0, 0
        for xb, yb in dl:
            opt.zero_grad()
            logits = model(xb).squeeze(-1)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.epochs:
            model.eval()
            with torch.no_grad():
                val_logits = model(x_val_t).squeeze(-1).numpy()
            auc = roc_auc_score(y_val, val_logits)
            model.train()
            history["epoch"].append(epoch)
            history["train_loss"].append(total / n)
            history["val_auc"].append(float(auc))
            if verbose:
                print(f"[L2] epoch {epoch:>3}  loss={total / n:.4f}  "
                      f"val_auc={auc:.4f}")
    model.eval()
    return model, history


def predict_proba(model: MLPRecommender, x: np.ndarray,
                  batch: int = 4096) -> np.ndarray:
    """Sigmoid probabilities, batched to keep memory flat."""
    out = np.empty(len(x), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = torch.tensor(x[s:s + batch], dtype=torch.float32)
            out[s:s + batch] = torch.sigmoid(model(xb)).reshape(-1).numpy()
    return out
"""Layer 1 - data preparation, cleaning, anonymisation and feature engineering.

Implements the paper's first pipeline stage (sections 3 and 4.1.1):

* identity columns are dropped / pseudonymised ("non-essential identity data
  is removed or anonymised"),
* dirty records injected by the generator (duplicates, nulls, corrupted
  prices) are detected and repaired,
* events are split temporally into train / validation / test windows so the
  test window always represents behaviour *after* everything the model saw,
* per-user taste profiles and per-item statistics are built from the train
  window only (no leakage),
* (user, item) training pairs are sampled with negative sampling and turned
  into the feature matrix consumed by Layer 2.

Run via ``python run_pipeline.py`` or ``python -m src.preprocessing``.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (ALL_FEATURES, CATEGORIES, DataConfig, GLOBAL_SEED,
                     PROC_DIR, RAW_DIR)

# fixed population spread used for the price-fit kernel
PRICE_SIGMA = 0.5


# ---------------------------------------------------------------------------
# cleaning / anonymisation
# ---------------------------------------------------------------------------
def load_raw() -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(RAW_DIR / f"{name}.csv")
            for name in ("users", "items", "events", "reviews")}


def _hash_id(raw_id: str) -> str:
    return "u" + hashlib.sha256(str(raw_id).encode("utf-8")).hexdigest()[:10]


def anonymize_users(users: pd.DataFrame) -> pd.DataFrame:
    """Drop direct identifiers, pseudonymise the surrogate key (paper: 'data
    with unnecessary identity data is removed or anonymised')."""
    anon = users.copy()
    anon["user_id"] = anon["user_id"].map(_hash_id)
    return anon.drop(columns=["full_name", "email"])


def clean_events(events: pd.DataFrame) -> pd.DataFrame:
    ev = events.drop_duplicates()
    ev = ev.dropna(subset=["user_id", "item_id", "event_type", "timestamp"])
    ev = ev.drop_duplicates(
        subset=["user_id", "item_id", "event_type", "timestamp"])
    ev["timestamp"] = ev["timestamp"].clip(lower=0.0)
    return ev.reset_index(drop=True)


def clean_items(items: pd.DataFrame) -> pd.DataFrame:
    """Repair corrupted rows (the generator injects negative prices)."""
    it = items.copy()
    bad = it["price"] <= 0
    if bad.any():
        med = it.loc[~bad].groupby("category")["price"].median()
        it.loc[bad, "price"] = it.loc[bad, "category"].map(med).to_numpy()
    it["price"] = it["price"].round(2)
    return it


# ---------------------------------------------------------------------------
# temporal split
# ---------------------------------------------------------------------------
def temporal_bounds(events: pd.DataFrame, cfg: DataConfig) -> tuple[float, float]:
    t = events["timestamp"].to_numpy(dtype=float)
    return (float(np.quantile(t, cfg.train_q)),
            float(np.quantile(t, cfg.val_q)))


# ---------------------------------------------------------------------------
# profiles and item statistics (train window only)
# ---------------------------------------------------------------------------
@dataclass
class DatasetContext:
    user_ids: np.ndarray                 # row order of every matrix below
    user_pos: dict[str, int]
    cat_matrix: np.ndarray               # (U, C) share of purchases per category
    brand_matrix: np.ndarray             # (U, B)
    top_cat: np.ndarray                  # (U,) int, -1 = no history
    recency_cat: np.ndarray              # (U,) int
    price_mu: np.ndarray                 # (U,) nan = no history
    item_pop: np.ndarray                 # (M,) in [0, 1]
    items: pd.DataFrame                  # cleaned catalogue (row-aligned arrays)
    item_pos: dict[str, int]
    cat_code: np.ndarray                 # (M,) item -> category code
    brand: np.ndarray                    # (M,)
    log_price: np.ndarray
    rating01: np.ndarray
    user_purchases: dict[str, set[str]]  # purchases across ALL windows


def build_context(events_train: pd.DataFrame, items: pd.DataFrame,
                  user_ids: np.ndarray,
                  categories: tuple | list = CATEGORIES) -> DatasetContext:
    pur = (events_train[events_train["event_type"] == "purchase"]
           [["user_id", "item_id", "timestamp"]]
           .merge(items[["item_id", "category", "brand_id", "price"]],
                  on="item_id", how="left"))

    # -- user x category share matrix -------------------------------------
    cat_counts = (pur.groupby(["user_id", "category"]).size()
                  .unstack(fill_value=0)
                  .reindex(index=user_ids, columns=pd.Index(categories),
                           fill_value=0))
    cat_matrix = cat_counts.to_numpy(dtype=float)
    row_sum = cat_matrix.sum(axis=1, keepdims=True)
    cat_matrix = np.divide(cat_matrix, row_sum,
                           out=np.zeros_like(cat_matrix), where=row_sum > 0)

    # -- user x brand share matrix ----------------------------------------
    n_brands = int(items["brand_id"].max()) + 1
    brand_counts = (pur.groupby(["user_id", "brand_id"]).size()
                    .unstack(fill_value=0)
                    .reindex(index=user_ids,
                             columns=pd.Index(range(n_brands)), fill_value=0))
    brand_matrix = brand_counts.to_numpy(dtype=float)
    brand_matrix = np.divide(brand_matrix, row_sum,
                             out=np.zeros_like(brand_matrix), where=row_sum > 0)

    user_pos = {u: i for i, u in enumerate(user_ids)}
    top_cat = np.where(row_sum[:, 0] > 0, cat_matrix.argmax(axis=1), -1)

    # -- most recent purchase's category ----------------------------------
    last = (pur.sort_values("timestamp").groupby("user_id").tail(1))
    recency = pd.Series(
        last["category"].map({c: i for i, c in enumerate(categories)})
        .to_numpy(),
        index=last["user_id"].to_numpy()).reindex(user_ids)
    recency_cat = recency.to_numpy(dtype=float)
    recency_cat = np.where(np.isnan(recency_cat), -1.0, recency_cat).astype(int)

    # -- mean log price of the user's purchases ---------------------------
    pur_log = pur.assign(logp=np.log(pur["price"].to_numpy(dtype=float)))
    price_mu = (pur_log.groupby("user_id")["logp"].mean()
                .reindex(user_ids)).to_numpy(dtype=float)

    # -- item popularity from the train window ----------------------------
    views = (events_train[events_train["event_type"].isin(["view", "click"])]
             .groupby("item_id").size())
    pop = (views.reindex(items["item_id"]).fillna(0.0).to_numpy(dtype=float))
    pop = np.log1p(pop)
    item_pop = pop / pop.max() if pop.max() > 0 else pop

    # -- purchases across all windows (used for negative sampling) --------
    all_pur = events_train  # context only receives the train window; the
    # caller passes the full history separately if needed - we default to the
    # train purchases to keep the API simple and leak-free per split.
    user_purchases = (all_pur[all_pur["event_type"] == "purchase"]
                      .groupby("user_id")["item_id"]
                      .agg(set).to_dict())

    item_pos = {it: i for i, it in enumerate(items["item_id"])}
    return DatasetContext(
        user_ids=user_ids,
        user_pos=user_pos,
        cat_matrix=cat_matrix,
        brand_matrix=brand_matrix,
        top_cat=top_cat,
        recency_cat=recency_cat,
        price_mu=price_mu,
        item_pop=item_pop,
        items=items,
        item_pos=item_pos,
        cat_code=items["category"]
        .map({c: i for i, c in enumerate(categories)}).to_numpy(dtype=int),
        brand=items["brand_id"].to_numpy(dtype=int),
        log_price=np.log(items["price"].to_numpy(dtype=float)),
        rating01=(items["avg_rating"].to_numpy(dtype=float) - 1.0) / 4.0,
        user_purchases=user_purchases,
    )


# ---------------------------------------------------------------------------
# feature construction
# ---------------------------------------------------------------------------
def build_pair_features(pairs: pd.DataFrame, ctx: DatasetContext) -> pd.DataFrame:
    """Turn (user_id, item_id) rows into the numeric feature matrix."""
    i_idx = np.array([ctx.item_pos[i] for i in pairs["item_id"]], dtype=int)
    u_idx = np.array([ctx.user_pos[u] for u in pairs["user_id"]], dtype=int)

    i_cat = ctx.cat_code[i_idx]
    has_hist = ctx.price_mu[u_idx] == ctx.price_mu[u_idx]   # not-NaN mask

    price_fit = np.exp(
        -((ctx.log_price[i_idx] - ctx.price_mu[u_idx]) ** 2) / (2 * PRICE_SIGMA ** 2))
    price_fit = np.where(has_hist, price_fit, 0.5)

    feats = pd.DataFrame({
        "cat_affinity": ctx.cat_matrix[u_idx, i_cat],
        "is_top_cat": ((ctx.top_cat[u_idx] == i_cat)
                       & (ctx.top_cat[u_idx] >= 0)).astype(float),
        "recency_cat_match": ((ctx.recency_cat[u_idx] == i_cat)
                              & (ctx.recency_cat[u_idx] >= 0)).astype(float),
        "price_fit": price_fit,
        "brand_affinity": ctx.brand_matrix[u_idx, ctx.brand[i_idx]],
        "item_rating": ctx.rating01[i_idx],
        "item_popularity": ctx.item_pop[i_idx],
        # distractor attributes (the XAI audit should flag these)
        "promo_flag": ctx.items["promo_flag"].to_numpy()[i_idx].astype(float),
        "warehouse_code": ctx.items["warehouse_code"].to_numpy()[i_idx] / 5.0,
        "shipping_weight": np.clip(
            (ctx.items["shipping_weight"].to_numpy()[i_idx] - 0.25) / 1.5, 0, 1),
        "color_code": ctx.items["color_code"].to_numpy()[i_idx] / 10.0,
        "listing_dow": ctx.items["listing_dow"].to_numpy()[i_idx] / 7.0,
    })
    feats = feats[ALL_FEATURES]
    for col in ("user_id", "item_id"):
        if col in pairs.columns:
            feats[col] = pairs[col].to_numpy()
    if "label" in pairs.columns:
        feats["label"] = pairs["label"].to_numpy()
    return feats


# ---------------------------------------------------------------------------
# pair sampling
# ---------------------------------------------------------------------------
def make_pairs(events_window: pd.DataFrame, ctx: DatasetContext,
               n_neg: int, rng: np.random.Generator) -> pd.DataFrame:
    """Positive = purchase; negatives = uniform catalogue draws that the user
    has never purchased (in any window)."""
    pur = events_window[events_window["event_type"] == "purchase"]
    pos = pur.drop_duplicates(subset=["user_id", "item_id"])[
        ["user_id", "item_id"]].copy()
    pos["label"] = 1

    item_ids = ctx.items["item_id"].to_numpy()
    m = len(item_ids)
    neg_rows = []
    for uid, grp in pos.groupby("user_id"):
        excl = ctx.user_purchases.get(uid, set()) | set(grp["item_id"])
        n_pos = len(grp)
        draw = min(n_neg * n_pos, m - len(excl))
        if draw <= 0:
            continue
        cand = rng.choice(m, size=draw, replace=False)
        cand = [c for c in cand if item_ids[c] not in excl]
        neg_rows.append(pd.DataFrame({
            "user_id": uid, "item_id": item_ids[cand], "label": 0}))

    negs = (pd.concat(neg_rows, ignore_index=True)
            if neg_rows else
            pd.DataFrame({"user_id": [], "item_id": [], "label": []}))
    return pd.concat([pos, negs], ignore_index=True)


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------
def run_preprocessing(cfg: DataConfig | None = None,
                      verbose: bool = True) -> dict:
    cfg = cfg or DataConfig()
    raw = load_raw()

    users = anonymize_users(raw["users"])
    idmap = dict(zip(raw["users"]["user_id"], users["user_id"]))
    items = clean_items(raw["items"])
    events = clean_events(raw["events"])
    events["user_id"] = events["user_id"].map(idmap)
    reviews = raw["reviews"].copy()
    reviews["user_id"] = reviews["user_id"].map(idmap)

    t_train, t_val = temporal_bounds(events, cfg)
    ev_train = events[events["timestamp"] <= t_train]
    ev_val = events[(events["timestamp"] > t_train)
                    & (events["timestamp"] <= t_val)]
    ev_test = events[events["timestamp"] > t_val]
    if verbose:
        print(f"[L1] temporal split at t={t_train:.2f} / {t_val:.2f}  "
              f"train={len(ev_train)}  val={len(ev_val)}  test={len(ev_test)} events")

    ctx = build_context(ev_train, items, users["user_id"].to_numpy(),
                        categories=cfg.categories)

    rng = np.random.default_rng(GLOBAL_SEED + 7)
    tr_pairs = make_pairs(ev_train, ctx, cfg.neg_per_pos_train, rng)
    va_pairs = make_pairs(ev_val, ctx, cfg.neg_per_pos_eval, rng)
    te_pairs = make_pairs(ev_test, ctx, cfg.neg_per_pos_eval, rng)

    splits = {
        "train": build_pair_features(tr_pairs, ctx),
        "val": build_pair_features(va_pairs, ctx),
        "test": build_pair_features(te_pairs, ctx),
    }
    if verbose:
        for name, df in splits.items():
            print(f"[L1] {name:<5} pairs={len(df):>7}  "
                  f"positives={int(df['label'].sum()):>6}")

    # persist the cleaned tables (the audit trail of Layer 1)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    users.to_csv(PROC_DIR / "users_anon.csv", index=False)
    items.to_csv(PROC_DIR / "items_clean.csv", index=False)
    events.to_csv(PROC_DIR / "events_clean.csv", index=False)
    for name, df in splits.items():
        df.to_csv(PROC_DIR / f"features_{name}.csv.gz",
                  index=False, compression="gzip")

    return {"users": users, "items": items, "events": events,
            "reviews": reviews, "ctx": ctx, "splits": splits,
            "bounds": (t_train, t_val),
            "windows": {"train": ev_train, "val": ev_val, "test": ev_test}}


if __name__ == "__main__":
    run_preprocessing()
"""Real-data adapter: MovieLens 100k -> the repo's raw-CSV schema.

MovieLens 100k (https://grouplens.org/datasets/movielens/100k/) is a real
dataset: 100,000 ratings by 943 users on 1,682 movies with epoch-second
timestamps and per-title genre flags.  This module maps it onto the four raw
tables ``src.preprocessing.load_raw`` expects so the whole pipeline - the
temporal split, the feature engineering, the XAI audit - runs unmodified.

Honest mapping (what is real vs synthesised):

* REAL   - users, movies, titles, genres, ratings, timestamps, item popularity
           (each rating becomes a ``purchase`` plus a slightly earlier
           ``view`` event, so ``item_popularity`` reflects real behaviour)
* DERIVED- ``category``   : the 19 genres are bucketed into 8 groups
         - ``avg_rating`` : train-window mean rating per item only (no
           validation/test leakage into features)
* SYNTH  - ``price``, ``brand_id`` and the five distractor columns
           (``promo_flag`` ... ``listing_dow``): movies have no shop
           equivalents; they are seeded random values, i.e. genuinely
           uninformative by construction, and the summary reports this.

Usage::

    from src.real_data import prepare_movielens
    prepare_movielens()          # downloads if needed, writes data/raw/*.csv
"""
from __future__ import annotations

import ssl
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, GLOBAL_SEED, DataConfig
from .data_generator import save_raw

ML_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
ML_DIR = DATA_DIR / "external" / "movielens"
ML_ZIP = ML_DIR / "ml-100k.zip"
ML_SRC = ML_DIR / "ml-100k"

# 19 MovieLens genres bucketed into 8 categories.  A movie with several
# genres takes the first matching bucket (list order = priority).
MOVIELENS_CATEGORIES = [
    "Documentary",
    "Children & Animation",
    "Sci-Fi & Fantasy",
    "Horror & Thriller",
    "Action & Adventure",
    "Comedy & Musical",
    "Drama & Romance",
    "Other",
]

_GENRE_TO_BUCKET = {
    "documentary": "Documentary",
    "animation": "Children & Animation",
    "children's": "Children & Animation",
    "sci-fi": "Sci-Fi & Fantasy",
    "fantasy": "Sci-Fi & Fantasy",
    "horror": "Horror & Thriller",
    "thriller": "Horror & Thriller",
    "action": "Action & Adventure",
    "adventure": "Action & Adventure",
    "war": "Action & Adventure",
    "western": "Action & Adventure",
    "comedy": "Comedy & Musical",
    "musical": "Comedy & Musical",
    "drama": "Drama & Romance",
    "romance": "Drama & Romance",
    "crime": "Drama & Romance",
    "mystery": "Drama & Romance",
    "film-noir": "Drama & Romance",
    "unknown": "Other",
}


# ---------------------------------------------------------------------------
# download / extraction
# ---------------------------------------------------------------------------
def _ssl_context() -> ssl.SSLContext:
    """Windows Python often ships without a CA bundle (the very common
    ``CERTIFICATE_VERIFY_FAILED`` failure) - prefer certifi when present."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def ensure_downloaded() -> Path:
    """Download + unzip ML-100k once; return the extracted directory."""
    if (ML_SRC / "u.data").exists():
        return ML_SRC
    ML_DIR.mkdir(parents=True, exist_ok=True)
    if not ML_ZIP.exists():
        import urllib.request
        print(f"[real_data] downloading {ML_URL}")
        with urllib.request.urlopen(ML_URL, context=_ssl_context(),
                                    timeout=180) as r, \
                open(ML_ZIP, "wb") as f:
            f.write(r.read())
    with zipfile.ZipFile(ML_ZIP) as z:
        z.extractall(ML_DIR)
    return ML_SRC


# ---------------------------------------------------------------------------
# mapping onto the raw schema
# ---------------------------------------------------------------------------
def _read_ml_tables(src: Path) -> dict[str, pd.DataFrame]:
    genres = pd.read_csv(src / "u.genre", sep="|", header=None,
                         names=["genre", "gid"]).sort_values("gid")
    genre_names = list(genres["genre"])

    ratings = pd.read_csv(src / "u.data", sep="\t", header=None,
                          names=["user_id", "item_id", "rating", "timestamp"])
    users = pd.read_csv(src / "u.user", sep="|", header=None,
                        names=["user_id", "age", "gender", "occupation",
                               "zip_code"])
    items = pd.read_csv(src / "u.item", sep="|", header=None, encoding="latin-1",
                        names=["item_id", "title", "release_date",
                               "video_release", "imdb_url"] + genre_names)
    return {"ratings": ratings, "users": users, "items": items}


def prepare_movielens(seed: int = GLOBAL_SEED) -> dict[str, pd.DataFrame]:
    """Build the four raw tables from ML-100k and write them to ``data/raw``.

    ``DataConfig.categories`` for this corpus is ``MOVIELENS_CATEGORIES`` -
    callers must run preprocessing with a config carrying the same list.
    """
    src = ensure_downloaded()
    ml = _read_ml_tables(src)
    rng = np.random.default_rng(seed)

    users, items, ratings = ml["users"], ml["items"], ml["ratings"]

    # -- users: keep real demographics, placeholder identity columns ------
    users = users.copy()
    users["user_id"] = users["user_id"].map("u{}".format)
    users["full_name"] = "ML-100k user " + users["user_id"]
    users["email"] = users["user_id"] + "@example.invalid"

    # -- ratings: real interaction history --------------------------------
    ratings = ratings.copy()
    ratings["user_id"] = ratings["user_id"].map("u{}".format)
    ratings["item_id"] = ratings["item_id"].map("i{}".format)

    # -- items: real titles + genre buckets; shop attributes synthesised --
    items = items.copy()
    items["item_id"] = items["item_id"].map("i{}".format)
    genre_cols = [c for c in items.columns
                  if c.lower() in _GENRE_TO_BUCKET]
    genre_flags = items[genre_cols].to_numpy(dtype=bool)
    buckets = np.array([_GENRE_TO_BUCKET[g.lower()] for g in genre_cols])
    categories = np.empty(len(items), dtype=object)
    for k, row_flags in enumerate(genre_flags):
        present = buckets[row_flags]
        categories[k] = next((b for b in MOVIELENS_CATEGORIES
                              if b in present), "Other")
    items["category"] = categories

    items["brand_id"] = rng.integers(0, 24, size=len(items))     # SYNTH
    price = np.exp(rng.normal(2.4, 0.5, size=len(items))) * 4.0  # SYNTH
    items["price"] = np.clip(np.round(price, 2), 1.0, None)

    # train-window mean rating only (same 80% quantile as the temporal
    # split) so the item-rating feature carries no evaluation-window leakage
    t_train = float(np.quantile(ratings["timestamp"].to_numpy(float),
                                DataConfig().train_q))
    tr = ratings[ratings["timestamp"] <= t_train]
    tr_mean = tr.groupby("item_id")["rating"].mean()
    global_mean = float(tr["rating"].mean())
    items["avg_rating"] = (items["item_id"].map(tr_mean)
                           .fillna(global_mean).round(2))

    # distractor columns: seeded noise by construction (paper 4.1.3 style)
    items["promo_flag"] = rng.random(len(items)) < 0.25            # SYNTH
    items["warehouse_code"] = rng.integers(0, 6, size=len(items))  # SYNTH
    items["shipping_weight"] = rng.uniform(0.25, 1.75,
                                           size=len(items))        # SYNTH
    items["color_code"] = rng.integers(0, 11, size=len(items))     # SYNTH
    items["listing_dow"] = rng.integers(0, 7, size=len(items))     # SYNTH

    items = items[["item_id", "title", "category", "brand_id", "price",
                   "avg_rating", "promo_flag", "warehouse_code",
                   "shipping_weight", "color_code", "listing_dow"]]

    # -- events: each rating = a purchase; add the preceding view so
    #    item_popularity is a real (not synthesised) signal ----------------
    ts = ratings["timestamp"].to_numpy()
    view_gap = rng.integers(3600, 48 * 3600, size=len(ratings))  # 1h..48h
    events = pd.concat([
        pd.DataFrame({"user_id": ratings["user_id"],
                      "item_id": ratings["item_id"],
                      "event_type": "purchase", "timestamp": ts}),
        pd.DataFrame({"user_id": ratings["user_id"],
                      "item_id": ratings["item_id"],
                      "event_type": "view",
                      "timestamp": ts - view_gap}),
    ], ignore_index=True).sort_values("timestamp", kind="stable")

    reviews = ratings.rename(columns={"rating": "review_score"})[
        ["user_id", "item_id", "review_score", "timestamp"]]

    tables = {"users": users, "items": items, "events": events,
              "reviews": reviews}
    save_raw(tables)
    print(f"[real_data] MovieLens 100k -> data/raw/  "
          f"({len(users)} users, {len(items)} items, "
          f"{len(events)} events, train cutoff t={t_train:.0f})")
    return tables


if __name__ == "__main__":
    prepare_movielens()
"""Layer 3 - explainability: attribution + audit + natural-language reasons.

Implements the paper's distinctive stage (sections 4.1.3 / 4.1.4):

1. ``attribute``      - per-pair feature attributions.  Primary engine is
                        SHAP (shap.GradientExplainer / DeepExplainer on the
                        MLP); if SHAP cannot run against the installed torch
                        build it falls back to Gradient-x-Input, which stays
                        faithful for a differentiable scorer.
2. ``audit_features`` - the transparency audit the paper argues for: compare
                        mean |attribution| between the train and validation
                        windows.  Features whose importance collapses out of
                        window (e.g. the spurious ``promo_flag``) or which
                        carry no signal at all are flagged for pruning.
3. ``reasons_for``    - translate the top signed contributions into short
                        user-facing sentences (English and Persian templates,
                        mirroring "converted into a short, comprehensible
                        reason" of the paper).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .config import ALL_FEATURES, INFORMATIVE_FEATURES

# ---------------------------------------------------------------------------
# attribution
# ---------------------------------------------------------------------------
def attribute(model, x_background: np.ndarray, x_pairs: np.ndarray
              ) -> tuple[np.ndarray, str]:
    """Return (n_pairs, n_features) attributions and the method used."""
    bg = torch.tensor(x_background, dtype=torch.float32)
    xa = torch.tensor(x_pairs, dtype=torch.float32, requires_grad=True)

    try:
        import shap
        try:
            explainer = shap.GradientExplainer(model, bg)
            sv = explainer.shap_values(xa)
            method = "shap.GradientExplainer"
        except Exception:
            explainer = shap.DeepExplainer(model, bg)
            sv = explainer.shap_values(xa)
            method = "shap.DeepExplainer"
        sv = np.asarray(sv)
        if sv.ndim == 3:            # (n, d, 1) shape variants across versions
            sv = sv.reshape(sv.shape[0], sv.shape[1], -1)[..., 0]
        return sv, method
    except Exception:
        return _gradient_x_input(model, xa), "gradient_x_input"


def _gradient_x_input(model, xa: torch.Tensor) -> np.ndarray:
    """Deterministic fallback: attribution_i = (x_i - mean_bg_i) * d(f)/d x_i,
    so the scale is comparable to SHAP values."""
    model.eval()
    mean_bg = xa.detach().mean(dim=0, keepdim=True)
    x_centered = (xa - mean_bg).detach().requires_grad_(True)
    logits = model(x_centered)
    grads = torch.autograd.grad(logits.sum(), x_centered)[0]
    return (grads * x_centered.detach()).numpy()


# ---------------------------------------------------------------------------
# feature audit (what did the model use, and what actually helps out of window)
# ---------------------------------------------------------------------------
def audit_features(model, x_val: np.ndarray, y_val: np.ndarray,
                   attr_train: np.ndarray | None = None,
                   n_repeats: int = 3, tol: float = 0.003,
                   seed: int = 0) -> pd.DataFrame:
    """Two questions per feature, answered separately:

    * *Was the model using it?*  -> mean |attribution| on train pairs
      (attribution engine of this module).
    * *Does it actually help out of window?*  -> drop in validation AUC when
      the feature is permuted.  A feature with near-zero utility is either
      pure noise or a spurious pattern that only existed in the training
      window (the promo case) - both must be pruned before explanations are
      generated, per the paper's argument.
    """
    from sklearn.metrics import roc_auc_score

    base_auc = roc_auc_score(y_val, _score(model, x_val))
    rng = np.random.default_rng(seed)
    utilities = np.zeros(len(ALL_FEATURES))
    for j in range(len(ALL_FEATURES)):
        drops = []
        for _ in range(n_repeats):
            xp = x_val.copy()
            xp[:, j] = rng.permutation(xp[:, j])
            drops.append(base_auc - roc_auc_score(y_val, _score(model, xp)))
        utilities[j] = float(np.mean(drops))

    imp_tr = (np.abs(attr_train).mean(axis=0)
              if attr_train is not None else np.full(len(ALL_FEATURES), np.nan))
    rows = []
    for j, name in enumerate(ALL_FEATURES):
        kind = ("informative" if name in INFORMATIVE_FEATURES
                else "distractor")
        if utilities[j] < tol:
            why = ("spurious: only helped inside the training window"
                   if imp_tr[j] > tol else "no out-of-window signal (noise)")
            verdict = f"prune ({why})"
        else:
            verdict = "keep"
        rows.append({"feature": name, "kind": kind,
                     "mean_abs_attribution_train": imp_tr[j],
                     "utility_val_delta_auc": utilities[j],
                     "verdict": verdict})
    return pd.DataFrame(rows)


def _score(model, x: np.ndarray) -> np.ndarray:
    import torch
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(
            x, dtype=torch.float32))).squeeze(-1).numpy()


def pruned_features(audit: pd.DataFrame) -> set[str]:
    return set(audit.loc[audit["verdict"].str.startswith("prune"),
                         "feature"])


# ---------------------------------------------------------------------------
# natural-language reason templates
# ---------------------------------------------------------------------------
_TEMPLATES: dict[str, dict[str, str]] = {
    "cat_affinity": {
        "en": "you have bought {pct}% of your items from {cat}",
        "fa": "{pct}٪ از خریدهای قبلی شما از دستهٔ {cat} بوده است",
    },
    "is_top_cat": {
        "en": "{cat} is your favourite category",
        "fa": "{cat} دستهٔ محبوب شماست",
    },
    "recency_cat_match": {
        "en": "it matches what you recently browsed ({cat})",
        "fa": "با آخرین بازدید شما ({cat}) هم‌دسته است",
    },
    "price_fit": {
        "en": "its price is close to what you usually spend",
        "fa": "قیمت آن نزدیک به سطح خریدهای معمول شماست",
    },
    "brand_affinity": {
        "en": "it is from a brand you buy often",
        "fa": "از برندی است که پیش‌تر از آن خرید کرده‌اید",
    },
    "item_rating": {
        "en": "customers rate it {rating} out of 5",
        "fa": "امتیاز مشتریان به آن {rating} از ۵ است",
    },
    "item_popularity": {
        "en": "it is trending among shoppers this week",
        "fa": "این هفته در میان خریداران پرطرفدار است",
    },
}


def _context_for(feature: str, ctx_items_row: pd.Series) -> dict[str, str]:
    cat = str(ctx_items_row["category"])
    return {"cat": cat,
            "pct": f"{100 * float(ctx_items_row.get('_cat_affinity', 0)):.0f}",
            "rating": f"{float(ctx_items_row['avg_rating']):.1f}"}


def reasons_for(feature_names: list[str], attributions: np.ndarray,
                items_row: pd.Series, pruned: set[str] | None = None,
                lang: str = "en", max_reasons: int = 3,
                min_abs: float = 1e-4) -> list[str]:
    """Top positive contributions -> short sentences.  Pruned features are
    never shown to the user even when their attribution is large - that is
    the paper's point about pruning spurious evidence before explaining."""
    pruned = pruned or set()
    order = np.argsort(-attributions)          # most positive first
    out = []
    for j in order:
        name = feature_names[j]
        if name in pruned or attributions[j] <= min_abs:
            continue
        row_ctx = items_row.copy()
        row_ctx["_cat_affinity"] = float(items_row.get("_user_cat_share", 0.0))
        tpl = _TEMPLATES.get(name)
        if tpl is None:
            continue
        out.append(tpl[lang].format(**_context_for(name, row_ctx)))
        if len(out) >= max_reasons:
            break
    if not out:                                # never return an empty reason
        fallback = {"en": "it matches your recent shopping interests",
                    "fa": "با علایق اخیر خرید شما هم‌خوانی دارد"}
        out.append(fallback[lang])
    return out


def transparency_row(pair_meta: dict, feature_names: list[str],
                     attributions: np.ndarray, score: float,
                     reasons_en: list[str]) -> dict:
    """One row of the machine-readable transparency report."""
    row = dict(pair_meta)
    row["score"] = round(float(score), 4)
    for j, name in enumerate(feature_names):
        row[f"shap_{name}"] = round(float(attributions[j]), 4)
    row["reasons_en"] = " | ".join(reasons_en)
    return row

   ## 👤 Author
**Name:** [Sanaz Farzanehvash]
