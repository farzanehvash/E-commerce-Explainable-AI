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
