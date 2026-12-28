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
