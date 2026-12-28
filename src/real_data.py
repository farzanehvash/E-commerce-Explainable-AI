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
