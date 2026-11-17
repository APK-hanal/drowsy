"""
Evaluation helpers (numpy only, no PyTorch needed).

Convention: label 1 = CLOSED (positive), 0 = OPEN. A "score" is anything where a higher
value means "more likely closed": the CNN's closed-probability, or -EAR for the EAR baseline.
"""
import math
import os
from typing import Callable, List, Sequence

import cv2
import numpy as np

NAN = float("nan")


def _div(a, b):
    return a / b if b else NAN


def _fbeta_counts(tp: int, fp: int, fn: int, beta: float) -> float:
    """F-beta from counts. beta=2 values catching closed eyes (recall) over false alarms."""
    if tp + fn == 0:
        return NAN                      # no positives, so recall/F-score is undefined
    b2 = beta * beta
    denom = (1 + b2) * tp + b2 * fn + fp
    return (1 + b2) * tp / denom if denom else 0.0


def auc(y_true, score) -> float:
    """Probability that a random closed image scores higher than a random open one (ties = half)."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return NAN
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2.0     # tied values share their average rank
    ranks = avg_rank[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def summarize(y_true, score, thr: float) -> dict:
    """Predict 'closed' when score >= thr. Returns counts and the usual rates (NaN if undefined)."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, float)
    pred = s >= thr
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    tn = int(np.sum(~pred & ~y))
    fn = int(np.sum(~pred & y))
    return {
        "n": int(len(y)), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": _div(tp + tn, len(y)),
        "precision": _div(tp, tp + fp),
        "recall": _div(tp, tp + fn),            # share of closed eyes that were caught
        "specificity": _div(tn, tn + fp),       # share of open eyes correctly left alone
        "f1": _fbeta_counts(tp, fp, fn, 1.0),
        "f2": _fbeta_counts(tp, fp, fn, 2.0),
        "auc": auc(y, s),
    }


def best_threshold(y_true, score, beta: float = 2.0, n_candidates: int = 201) -> float:
    """Threshold maximising F-beta. Among ties it returns the middle one, which is more
    stable than the edge of a plateau."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, float)
    if y.all() or not y.any():
        raise ValueError("Need both open and closed examples to choose a threshold.")
    candidates = np.unique(np.quantile(s, np.linspace(0, 1, n_candidates)))
    best_f, best_ts = -1.0, []
    for t in candidates:
        pred = s >= t
        f = _fbeta_counts(int(np.sum(pred & y)), int(np.sum(pred & ~y)),
                          int(np.sum(~pred & y)), beta)
        if f > best_f + 1e-12:
            best_f, best_ts = f, [t]
        elif abs(f - best_f) <= 1e-12:
            best_ts.append(t)
    return float(np.median(best_ts))


def ear_scores(samples) -> np.ndarray:
    """EAR as a 'closed' score: lower EAR -> higher score. Missing EAR counts as 'open'."""
    return np.array([-s.ear if not math.isnan(s.ear) else -1e9 for s in samples], float)


# --------------------------------------------------------------------------- reporting
def breakdown(samples, y_true, cnn_prob, cnn_thr: float, ear_score, ear_thr: float,
              key: Callable = lambda s: s.condition) -> List[dict]:
    """CNN vs EAR results per group (default: per recording condition), plus an ALL row."""
    y = np.asarray(y_true).astype(int)
    cnn_prob = np.asarray(cnn_prob, float)
    ear_score = np.asarray(ear_score, float)
    groups = {}
    for i, s in enumerate(samples):
        groups.setdefault(key(s), []).append(i)

    def row(name, idx):
        idx = np.asarray(idx)
        c = summarize(y[idx], cnn_prob[idx], cnn_thr)
        e = summarize(y[idx], ear_score[idx], ear_thr)
        return {"group": name, "n": int(len(idx)), "closed": int(y[idx].sum()),
                "cnn_acc": c["accuracy"], "cnn_recall": c["recall"],
                "ear_acc": e["accuracy"], "ear_recall": e["recall"]}

    rows = [row(name, idx) for name, idx in sorted(groups.items())]
    rows.append(row("ALL", list(range(len(y)))))
    return rows


def _pct(x) -> str:
    return "   -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:5.1f}%"


def format_table(rows: Sequence[dict], title: str = "condition") -> str:
    head = f"{title:<12}{'n':>6}{'closed':>8} | {'CNN acc':>8}{'CNN recall':>12} | {'EAR acc':>8}{'EAR recall':>12}"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{str(r['group']):<12}{r['n']:>6}{r['closed']:>8} | "
                     f"{_pct(r['cnn_acc']):>8}{_pct(r['cnn_recall']):>12} | "
                     f"{_pct(r['ear_acc']):>8}{_pct(r['ear_recall']):>12}")
    return "\n".join(lines)


def save_errors(samples, probs, thr: float, out_dir: str, limit: int = 60) -> int:
    """Copies the most confidently wrong images into out_dir for eyeballing.
    Returns the total number of mistakes."""
    wrong = [(abs(float(p) - s.label), s, float(p)) for s, p in zip(samples, probs)
             if (p >= thr) != bool(s.label)]
    wrong.sort(key=lambda t: -t[0])
    if not wrong:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for rank, (_, s, p) in enumerate(wrong[:limit]):
        img = cv2.imread(s.path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        truth = "closed" if s.label else "open"
        cv2.imwrite(os.path.join(out_dir, f"{rank:02d}_{s.person}_{s.condition}_true-{truth}_p{p:.2f}.png"), img)
    return len(wrong)


def to_jsonable(obj):
    """Makes results safe for json.dump (numpy numbers -> python, NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    return obj