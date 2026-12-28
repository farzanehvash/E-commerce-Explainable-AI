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
