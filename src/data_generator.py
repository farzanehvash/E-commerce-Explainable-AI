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
