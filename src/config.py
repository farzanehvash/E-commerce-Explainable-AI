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
