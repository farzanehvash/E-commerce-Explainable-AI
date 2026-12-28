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
