"""Retrieval metrics, 1-GRAM statistics and Figure-3 / Figure-6 helpers.

Implements `gram_workbuddy.md` §3.2 and is aligned with the official evaluation
code `evaluation/evaluation_mm.py` of the official repository at commit
285f44efb1f00090e23ce86284a8b7fb4ff8a008:

  * score matrix shape is [len(ids_txt), len(ids)] (rows = texts, cols = candidates);
  * volume matrices are ranked ASCENDING (smaller volume = better alignment)
    via `compute_metric_ret_area`; similarity / ITM scores are ranked DESCENDING
    via `compute_metric_ret`;
  * forward (T2V) denominator = number of texts; backward (V2T) denominator =
    number of candidates, with multi-caption queries taking min(rank);
  * reported R@K are percentages rounded to one decimal place.

Notation used here: V = Vol(v_1, ..., v_k) (smaller = better aligned),
S = 1 - V (larger = better aligned).  Figure 3 correlating 1 - GRAM with R@1
needs MULTIPLE model variants (7 points); a single model yields a single point.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .gram_loss import (
    CLAMP_MIN,
    l2_normalize,
    volume_from_det,
    volume_matrix,
)


# ---------------------------------------------------------------------------
# Retrieval metrics (official-aligned)
# ---------------------------------------------------------------------------
def _rank_percentages(
    ranks: List[int],
    denominator: int,
    ks: Sequence[int],
    prefix: str,
) -> Dict[str, object]:
    arr = np.asarray(ranks, dtype=np.float64)
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    out: Dict[str, object] = {}
    vals: List[float] = []
    for k in ks:
        hit = float((arr < int(k)).sum()) / float(denominator)
        vals.append(hit)
        out[f"{prefix}_r{int(k)}"] = round(hit * 100.0, 1)
    out[f"{prefix}_recall"] = "/".join(
        f"{round(v * 100.0, 1)}" for v in vals
    )
    out[f"{prefix}_ravg"] = round(float(np.mean(vals)) * 100.0, 1)
    return out


def retrieval_metrics(
    score_matrix: torch.Tensor,
    ids: Sequence[str],
    ids_txt: Sequence[str],
    lower_is_better: bool = True,
    ks: Sequence[int] = (1, 5, 10),
) -> Dict[str, object]:
    """Compute bidirectional R@K exactly like the official evaluation code.

    Parameters
    ----------
    score_matrix : Tensor (len(ids_txt), len(ids))
        Rows are text entries (`ids_txt`), columns are candidates (`ids`).
        For GRAM volumes pass `lower_is_better=True`; for cosine / ITM scores
        pass `lower_is_better=False`.
    ids : sequence of candidate ids (unique candidates, e.g. video ids).
    ids_txt : sequence of text ids (one entry per text row; ids may repeat).
    lower_is_better : bool
        Volume matrices are ranked ascending; similarity matrices descending.

    Returns
    -------
    dict with keys ``forward_r1``, ``forward_r5``, ``forward_r10``,
    ``forward_recall``, ``forward_ravg`` and the matching ``backward_*`` keys
    (one-decimal percentages, as in official logs).  Also includes
    ``forward_ranks`` / ``backward_ranks`` (0-based ranks) for debugging.
    """
    if not torch.is_tensor(score_matrix):
        score_matrix = torch.as_tensor(score_matrix)
    score_matrix = score_matrix.float()
    n_txt = len(ids_txt)
    n_cand = len(ids)
    if tuple(score_matrix.shape) != (n_txt, n_cand):
        raise ValueError(
            f"score_matrix shape {tuple(score_matrix.shape)} != "
            f"(len(ids_txt)={n_txt}, len(ids)={n_cand})"
        )
    if n_txt == 0 or n_cand == 0:
        raise ValueError("empty score matrix")
    ids = list(ids)
    ids_txt = list(ids_txt)
    descending = not lower_is_better

    # ---- forward: text -> candidate (row-wise) ----
    order_f = score_matrix.sort(dim=-1, descending=descending)[1].tolist()
    ranks_f: List[int] = []
    for i in range(n_txt):
        gt = ids.index(ids_txt[i])
        ranks_f.append(int(order_f[i].index(gt)))

    # ---- backward: candidate -> text (column-wise, multi-caption min rank) ----
    order_b = (
        score_matrix.sort(dim=0, descending=descending)[1]
        .permute(1, 0)
        .tolist()
    )
    ranks_b: List[int] = []
    for j in range(n_cand):
        gt_rows = [idx for idx, tid in enumerate(ids_txt) if tid == ids[j]]
        if not gt_rows:
            raise ValueError(f"candidate id {ids[j]!r} has no matching text id")
        ranks_b.append(int(min(order_b[j].index(idx) for idx in gt_rows)))

    out: Dict[str, object] = {}
    out.update(_rank_percentages(ranks_f, n_txt, ks, prefix="forward"))
    out.update(_rank_percentages(ranks_b, n_cand, ks, prefix="backward"))
    out["n_texts"] = n_txt
    out["n_candidates"] = n_cand
    out["forward_ranks"] = ranks_f
    out["backward_ranks"] = ranks_b
    return out


def cosine_similarity_matrix(
    text_feats: torch.Tensor,
    candidate_feats: torch.Tensor,
) -> torch.Tensor:
    """Cosine similarity matrix (higher = better), rows = texts, cols = candidates."""
    t = l2_normalize(text_feats)
    c = l2_normalize(candidate_feats)
    return t @ c.t()


def volume_score_matrix(
    anchor_feats: torch.Tensor,
    candidate_modalities: Iterable[torch.Tensor],
    mode: str = "official",
    chunk_size: Optional[int] = 128,
) -> torch.Tensor:
    """Volume matrix (rows anchors, cols candidates) for retrieval.

    Default `mode='official'` uses ``sqrt(abs(det))`` (official evaluation
    path); pass `mode='clamp'` only for the self-test path.
    """
    return volume_matrix(
        anchor_feats,
        candidate_modalities,
        mode=mode,
        normalize=True,
        chunk_size=chunk_size,
    )


# ---------------------------------------------------------------------------
# 1 - GRAM statistics (per sample) and cross-model correlation (Figure 3)
# ---------------------------------------------------------------------------
def paired_volume(
    feature_lists: Sequence[torch.Tensor],
    mode: str = "official",
) -> torch.Tensor:
    """Per-sample volume Vol(f_1[i], f_2[i], ..., f_k[i]) for i = 1..N.

    Each element of `feature_lists` has shape (N, d) and is one modality
    (e.g. [text, video, audio]); features are L2-normalized before computing
    the Gram determinant in float32.
    """
    if len(feature_lists) < 1:
        raise ValueError("at least one feature tensor is required")
    n = feature_lists[0].shape[0]
    dim = feature_lists[0].shape[1]
    for f in feature_lists:
        if f.ndim != 2 or f.shape[0] != n or f.shape[1] != dim:
            raise ValueError(
                f"all feature tensors must have shape ({n}, {dim}), got {tuple(f.shape)}"
            )
    with torch.no_grad():
        xs = torch.stack([l2_normalize(f.float()) for f in feature_lists], dim=1)
        g = xs @ xs.transpose(1, 2)  # (N, k, k)
        det = torch.linalg.det(g.float())
        return volume_from_det(det, mode=mode).float()


def one_minus_gram_stats(
    feature_lists: Sequence[torch.Tensor],
    mode: str = "official",
) -> Dict[str, float]:
    """Per-sample volume statistics and mean(1 - Vol) (paper Figure 3 x-axis).

    The paper computes `1 - GRAM` over video, audio and text embeddings and
    averages over the 1,000 MSR-VTT test samples.  Pass exactly
    ``[feat_t, feat_v, feat_a]`` (no subtitle / depth) for Figure 3.
    """
    vol = paired_volume(feature_lists, mode=mode)
    if vol.numel() == 0:
        raise ValueError("empty feature set")
    return {
        "n": int(vol.numel()),
        "vol_mean": float(vol.mean().item()),
        "vol_min": float(vol.min().item()),
        "vol_max": float(vol.max().item()),
        "one_minus_vol_mean": float((1.0 - vol).mean().item()),
    }


def pearson_rho(x: Sequence[float], y: Sequence[float]) -> float:
    """Pearson correlation coefficient (numpy implementation)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size != ya.size or xa.size < 2:
        raise ValueError("pearson_rho requires two equal-length arrays of length >= 2")
    if not (np.isfinite(xa).all() and np.isfinite(ya).all()):
        raise ValueError("pearson_rho received non-finite values")
    sx = xa.std()
    sy = ya.std()
    if sx == 0.0 or sy == 0.0:
        raise ValueError("pearson_rho undefined for zero-variance input")
    return float(np.corrcoef(xa, ya)[0, 1])


def linear_regression(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Ordinary least-squares fit y = slope * x + intercept."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.size != ya.size or xa.size < 2:
        raise ValueError("linear_regression requires two equal-length arrays of length >= 2")
    vx = xa.var()
    if vx == 0.0:
        raise ValueError("linear_regression undefined for zero-variance x")
    slope = float(np.cov(xa, ya, bias=True)[0, 1] / vx)
    intercept = float(ya.mean() - slope * xa.mean())
    return slope, intercept


def fig3_summary(
    points: Sequence[Dict[str, object]],
    complete_min_points: int = 7,
) -> Dict[str, object]:
    """Aggregate per-model (mean 1 - GRAM, R@1) points into a Figure-3 summary.

    Each point dict must contain ``variant``, ``one_minus_vol_mean`` and
    ``forward_r1`` (and optionally ``backward_r1``).  The paper's y-axis is the
    R@1 of each model on the same 1,000 test samples; we use the text-to-video
    forward R@1 as the primary y value and also report the backward-based rho.
    """
    if not points:
        raise ValueError("no points supplied")
    xs = [float(p["one_minus_vol_mean"]) for p in points]
    ys = [float(p["forward_r1"]) for p in points]
    out: Dict[str, object] = {
        "n_points": len(points),
        "complete": len(points) >= int(complete_min_points),
        "complete_min_points": int(complete_min_points),
        "x_metric": "mean(1 - Vol(T, V, A)) over 1,000 test samples",
        "y_metric": "forward R@1 (T2V) as reported by each variant's own eval",
        "variants": [str(p["variant"]) for p in points],
    }
    if len(points) >= 2:
        rho = pearson_rho(xs, ys)
        slope, intercept = linear_regression(xs, ys)
        out.update({"pearson_rho": rho, "slope": slope, "intercept": intercept})
        if all("backward_r1" in p for p in points):
            try:
                out["pearson_rho_backward"] = pearson_rho(
                    xs, [float(p["backward_r1"]) for p in points]
                )
            except ValueError:
                pass
    else:
        out.update({"pearson_rho": None, "slope": None, "intercept": None})
    return out


# ---------------------------------------------------------------------------
# Plotting helpers (matplotlib imported lazily; CPU-only, no display needed)
# ---------------------------------------------------------------------------
def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_fig3_scatter(
    points: Sequence[Dict[str, object]],
    out_png: str,
    title: Optional[str] = None,
    target_rho: float = 0.923,
) -> Dict[str, object]:
    """Scatter of (mean 1 - GRAM, R@1) with OLS regression line.

    Only meaningful for the 7 model variants of the paper; partial inputs still
    plot but must be labelled partial (the caller decides whether to write it).
    """
    plt = _pyplot()
    summary = fig3_summary(points)
    xs = np.asarray([float(p["one_minus_vol_mean"]) for p in points])
    ys = np.asarray([float(p["forward_r1"]) for p in points])

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    ax.scatter(xs, ys, s=46, color="#2f6f9f", zorder=3)
    for p in points:
        ax.annotate(
            str(p["variant"]),
            (float(p["one_minus_vol_mean"]), float(p["forward_r1"])),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7,
        )
    if summary.get("slope") is not None:
        slope = float(summary["slope"])
        intercept = float(summary["intercept"])
        lo = float(xs.min())
        hi = float(xs.max())
        if lo == hi:
            lo, hi = lo - 0.01, hi + 0.01
        line_x = np.linspace(lo, hi, 50)
        ax.plot(
            line_x,
            slope * line_x + intercept,
            linestyle="--",
            color="#8a8a8a",
            linewidth=1.2,
            zorder=2,
        )
    rho = summary.get("pearson_rho")
    rho_txt = "n/a" if rho is None else f"{float(rho):.3f}"
    base_title = title or f"Figure 3 style: 1-GRAM vs R@1 (n={len(points)} points)"
    ax.set_title(f"{base_title} | Pearson rho = {rho_txt} (paper: {target_rho})", fontsize=9)
    ax.set_xlabel("Similarity (1 - GRAM), mean over test samples")
    ax.set_ylabel("R@1 (%)")
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    summary["out_png"] = out_png
    return summary


def retrieval_confusion_matrix(
    score_matrix: torch.Tensor,
    query_labels: Sequence[str],
    candidate_labels: Sequence[str],
    labels: Optional[Sequence[str]] = None,
    lower_is_better: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """Confusion matrix of nearest-candidate retrieval (for the Figure-6 sketch).

    Each query row selects the best candidate (argmin volume if
    `lower_is_better`, else argmax similarity); the predicted candidate label is
    compared to the query's true label.
    """
    if not torch.is_tensor(score_matrix):
        score_matrix = torch.as_tensor(score_matrix)
    score_matrix = score_matrix.float()
    if tuple(score_matrix.shape) != (len(query_labels), len(candidate_labels)):
        raise ValueError("score_matrix shape must equal (len(query_labels), len(candidate_labels))")
    if labels is None:
        labels = list(dict.fromkeys(list(query_labels) + list(candidate_labels)))
    labels = list(labels)
    index = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    order = score_matrix.argmin(dim=1) if lower_is_better else score_matrix.argmax(dim=1)
    for q, cand_idx in enumerate(order.tolist()):
        true_lab = query_labels[q]
        pred_lab = candidate_labels[int(cand_idx)]
        if true_lab not in index or pred_lab not in index:
            raise ValueError(f"label not in label list: true={true_lab!r}, pred={pred_lab!r}")
        cm[index[true_lab], index[pred_lab]] += 1
    return cm, labels


def plot_confusion_panels(
    panels: Dict[str, np.ndarray],
    labels: Sequence[str],
    out_png: str,
    suptitle: Optional[str] = None,
    note: Optional[str] = None,
    normalize: bool = True,
) -> str:
    """Draw 4x4 (or LxL) confusion matrices side by side; saves PNG."""
    plt = _pyplot()
    n = max(1, len(panels))
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 3.9), dpi=150, squeeze=False)
    labels = [str(x) for x in labels]
    for ax, (name, cm) in zip(axes[0], panels.items()):
        mat = np.asarray(cm, dtype=np.float64)
        if normalize:
            row_sums = mat.sum(axis=1, keepdims=True)
            shown = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)
            im = ax.imshow(shown, cmap="Blues", vmin=0.0, vmax=1.0)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=8)
        else:
            im = ax.imshow(mat, cmap="Blues")
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("predicted label", fontsize=8)
        ax.set_ylabel("true label", fontsize=8)
        ax.set_title(name, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    if note:
        fig.text(0.5, 0.01, note, ha="center", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 0.95 if suptitle else 1))
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


__all__ = [
    "retrieval_metrics",
    "cosine_similarity_matrix",
    "volume_score_matrix",
    "paired_volume",
    "one_minus_gram_stats",
    "pearson_rho",
    "linear_regression",
    "fig3_summary",
    "plot_fig3_scatter",
    "retrieval_confusion_matrix",
    "plot_confusion_panels",
]
