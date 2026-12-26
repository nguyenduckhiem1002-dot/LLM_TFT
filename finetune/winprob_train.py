"""Train the anti-symmetric NumPy WinProbModel on rounds.json + synthetic macro_sim data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from coach.config import SCRATCH_DIR
from coach.winprob import FEATURE_NAMES, MODEL_PATH, WinProbModel, board_features


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / (len(pos) * len(neg))


def train_winprob_from_arrays(
    diffs: np.ndarray,
    labels: np.ndarray,
    iters: int = 300,
    lr: float = 0.08,
) -> Tuple[WinProbModel, Dict[str, float]]:
    """Train anti-symmetric logistic weights with full-batch Adam in NumPy."""
    # Symmetrize dataset: add (-diff, 1 - y)
    X = np.vstack([diffs, -diffs])
    y = np.concatenate([labels, 1.0 - labels])

    w = np.zeros(X.shape[1], dtype=np.float64)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, iters + 1):
        z = np.clip(X @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = (X.T @ (p - y)) / len(y)
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        w -= lr * m_hat / (np.sqrt(v_hat) + eps)

    z_eval = np.clip(diffs @ w, -30.0, 30.0)
    p_eval = 1.0 / (1.0 + np.exp(-z_eval))
    eps_clip = 1e-12
    log_loss = float(-np.mean(labels * np.log(np.clip(p_eval, eps_clip, 1.0)) + (1.0 - labels) * np.log(np.clip(1.0 - p_eval, eps_clip, 1.0))))
    auc = _roc_auc(labels, p_eval)
    return WinProbModel(weights=w), {"log_loss": round(log_loss, 4), "auc": round(auc, 4)}


def extract_rounds_pairs(rounds_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (fa - fb, won) from rounds.json.

    Limitation: when opponent board is not scouted, enemy strength is approximated by
    stage-average board features.
    """
    if not rounds_path.is_file():
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros(0)
    try:
        games = json.loads(rounds_path.read_text(encoding="utf-8"))
    except Exception:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros(0)

    diffs: List[np.ndarray] = []
    labels: List[float] = []
    for g in games:
        for r in g.get("rounds", []):
            hp0, hp = r.get("hp0"), r.get("hp")
            if not (isinstance(hp0, (int, float)) and isinstance(hp, (int, float))):
                continue
            lvl = int(r.get("level") or 5)
            board = r.get("board") or {}
            items = r.get("items") or {}
            n_items = sum(len(v) for v in items.values()) if isinstance(items, dict) else 0
            fa = board_features({
                "gold_value": len(board) * 4.0,
                "level": lvl,
                "completed_items": n_items,
                "front_count": max(1, len(board) // 2),
            })
            fb = board_features({
                "gold_value": lvl * 4.5,
                "level": lvl,
                "completed_items": max(0, lvl - 3),
                "front_count": max(1, lvl // 2),
            })
            diffs.append(fa - fb)
            labels.append(1.0 if hp >= hp0 else 0.0)
    if not diffs:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros(0)
    return np.vstack(diffs), np.asarray(labels, dtype=np.float64)


def main() -> None:
    p = argparse.ArgumentParser(description="Train WinProbModel.")
    p.add_argument("--rounds", type=Path, default=SCRATCH_DIR / "rounds.json")
    p.add_argument("--out", type=Path, default=MODEL_PATH)
    p.add_argument("--synthetic", type=int, default=400)
    args = p.parse_args()

    diffs, labels = extract_rounds_pairs(args.rounds)
    if args.synthetic > 0:
        rng = np.random.default_rng(0)
        syn_d = rng.normal(0.0, 0.5, size=(args.synthetic, len(FEATURE_NAMES)))
        true_w = np.array([2.2, 0.85, 1.8, 0.9, 0.8, 0.6, 1.1, 0.45])
        probs = 1.0 / (1.0 + np.exp(-np.clip(syn_d @ true_w, -20, 20)))
        syn_y = (rng.random(args.synthetic) < probs).astype(np.float64)
        if len(diffs) > 0:
            diffs = np.vstack([diffs, syn_d])
            labels = np.concatenate([labels, syn_y])
        else:
            diffs, labels = syn_d, syn_y

    model, metrics = train_winprob_from_arrays(diffs, labels)
    model.save(args.out)
    print(f"Saved WinProbModel -> {args.out}: {metrics}")


if __name__ == "__main__":
    main()
