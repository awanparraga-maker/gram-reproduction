"""GRAM volume measure and contrastive losses (math / self-test module).

This module is the *self-written math check* described in `gram_workbuddy.md`
§3.1.  It is NOT the official model and it is never used to replace the official
forward pass.  The official evaluation path uses `volume_official()` (path 2,
`sqrt(abs(det))`), matching `utils/volume.py` of the official repository at
commit 285f44efb1f00090e23ce86284a8b7fb4ff8a008.

Two numerical-protection paths are kept explicitly (see SCIENTIFIC_CHANGELOG):
  * path 1 ("clamp"):    det -> sqrt(clamp(det, min=1e-12))   [loss / self-test]
  * path 2 ("official"): det -> sqrt(abs(det))                 [official eval]

Reference facts (paper, ICLR 2025):
  * G(v_1, ..., v_k) = A^T A in R^{k x k}; Vol = sqrt(det G)       (p.4 Def.1, p.5 Eq.4)
  * det G = |det A|^2 >= 0                                          (p.5)
  * k = 2: Vol = sin(theta)                                         (p.5 Eq.18)
  * k > n: vectors linearly dependent, volume 0, Gramian uninformative (p.5)
  * Losses L_D2A / L_A2D use -Vol/tau as logits; tau is a learnable
    scaling parameter; L_TOT = 1/2 (L_D2A + L_A2D) + lambda * L_DAM,
    lambda = 0.1                                                    (p.6-7 Eq.5-8)
  * Official code (commit 285f44ef): tau = nn.Parameter(0.07),
    F.cross_entropy(..., label_smoothing=0.1), torch.det(G.float()),
    sqrt(torch.abs(det)).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants fixed by the paper / official code (see §1.4 of the plan)
# ---------------------------------------------------------------------------
CLAMP_MIN: float = 1e-12          # path 1 volume floor: sqrt(1e-12) = 1e-6
TAU_INIT: float = 0.07            # official: torch.nn.Parameter(torch.tensor(0.07))
LABEL_SMOOTHING: float = 0.1      # official F.cross_entropy default in model/gram.py
DAM_LAMBDA: float = 0.1           # paper Eq. 8: lambda = 0.1


# ---------------------------------------------------------------------------
# Basic geometry
# ---------------------------------------------------------------------------
def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """L2-normalize the last dimension (unit-norm modality embeddings)."""
    return F.normalize(x.float(), p=2, dim=-1, eps=eps)


def gram_matrix(vectors: torch.Tensor) -> torch.Tensor:
    """Gram matrix G = A^T A.

    Parameters
    ----------
    vectors : Tensor of shape (..., k, n)
        Row i of the last two dims is v_i in R^n.  With A = [v_1, ..., v_k]
        as columns (n x k) this returns A^T A (..., k, k).

    Returns
    -------
    Tensor of shape (..., k, k) with G[..., i, j] = <v_i, v_j>.
    """
    return vectors @ vectors.transpose(-1, -2)


def gram_determinant(
    vectors: torch.Tensor,
    normalize: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute det(G) in float32 (official: torch.det(G.float())).

    Determinant is always evaluated in float32 (never fp16/bf16), per §3.1.
    `torch.linalg.det` is used instead of the deprecated `torch.det`.
    """
    x = l2_normalize(vectors, eps=eps) if normalize else vectors.float()
    g = gram_matrix(x)
    return torch.linalg.det(g)


def _sqrt_clamp(det: torch.Tensor, clamp_min: float = CLAMP_MIN) -> torch.Tensor:
    """Path 1: numerical protection used by losses / self-tests."""
    return torch.sqrt(torch.clamp(det.float(), min=clamp_min))


def _sqrt_abs(det: torch.Tensor) -> torch.Tensor:
    """Path 2: official numerical protection sqrt(abs(det))."""
    return torch.sqrt(torch.abs(det.float()))


def volume(
    vectors: torch.Tensor,
    normalize: bool = True,
    clamp_min: float = CLAMP_MIN,
) -> torch.Tensor:
    """Path 1 volume: Vol(v_1, ..., v_k) = sqrt(clamp(det G, min=1e-12)).

    `vectors` has shape (k, n) or (..., k, n).  `k = 2` returns |sin(theta)|.
    The clamp floors the volume at sqrt(1e-12) = 1e-6 for exactly/near
    collinear vectors, which is the price of a finite gradient
    (d sqrt(det)/d det = 1/(2 sqrt(det)) is singular at det -> 0).
    """
    return _sqrt_clamp(gram_determinant(vectors, normalize=normalize), clamp_min)


def volume_official(
    vectors: torch.Tensor,
    normalize: bool = True,
) -> torch.Tensor:
    """Path 2 volume: sqrt(abs(det(G))) — matches official `utils/volume.py`."""
    return _sqrt_abs(gram_determinant(vectors, normalize=normalize))


def volume_from_det(
    det: torch.Tensor,
    mode: str = "clamp",
    clamp_min: float = CLAMP_MIN,
) -> torch.Tensor:
    """Map a pre-computed Gram determinant to a volume under path 1 or 2."""
    if mode == "clamp":
        return _sqrt_clamp(det, clamp_min=clamp_min)
    if mode == "official":
        return _sqrt_abs(det)
    raise ValueError(f"unknown volume mode: {mode!r} (expected 'clamp' or 'official')")


# ---------------------------------------------------------------------------
# Pairwise volume matrix (anchors x candidates), used for losses and retrieval
# ---------------------------------------------------------------------------
def _as_modality_list(modalities: Iterable[torch.Tensor]) -> List[torch.Tensor]:
    if isinstance(modalities, torch.Tensor):
        return [modalities]
    mods = list(modalities)
    if not mods:
        raise ValueError("at least one candidate modality is required")
    return mods


def volume_matrix(
    anchor: torch.Tensor,
    modalities: Iterable[torch.Tensor],
    mode: str = "clamp",
    normalize: bool = True,
    chunk_size: Optional[int] = None,
    clamp_min: float = CLAMP_MIN,
) -> torch.Tensor:
    """Vol(a_i, m1_j, m2_j, ...) for every anchor i and candidate j.

    Parameters
    ----------
    anchor : Tensor (B1, n)
        Modality vectors of the anchors (e.g. text captions).
    modalities : tensor (B2, n) or list of tensors, one per non-anchor modality
        Each tensor has shape (B2, n).  Candidate j uses the j-th vector of
        every modality.  Total parallelotope dimension k = 1 + len(modalities).
    mode : {"clamp", "official"}
        Numerical protection path (see module docstring).
    chunk_size : int, optional
        Process anchor rows in chunks of this size (memory control for the
        1000 x 1000 offline evaluation matrix).

    Returns
    -------
    Tensor of shape (B1, B2), float32.
    """
    mods = _as_modality_list(modalities)
    if anchor.ndim != 2:
        raise ValueError(f"anchor must be 2D (B1, n), got shape {tuple(anchor.shape)}")
    n = anchor.shape[1]
    for m in mods:
        if m.ndim != 2 or m.shape[1] != n:
            raise ValueError(
                f"all modalities must be 2D with feature dim {n}; got {tuple(m.shape)}"
            )
    if mode not in ("clamp", "official"):
        raise ValueError(f"unknown volume mode: {mode!r}")

    with torch.no_grad():
        ms = [(l2_normalize(m) if normalize else m.float()) for m in mods]
        b1 = anchor.shape[0]
        b2 = ms[0].shape[0]
        out = anchor.new_zeros((b1, b2), dtype=torch.float32)
        step = b1 if chunk_size is None else int(chunk_size)
        if step <= 0:
            raise ValueError("chunk_size must be positive")

        for start in range(0, b1, step):
            end = min(start + step, b1)
            a = l2_normalize(anchor[start:end]) if normalize else anchor[start:end].float()
            nb = end - start
            k = 1 + len(ms)
            g = a.new_zeros((nb, b2, k, k))
            # (0,0): anchor self dot
            g[:, :, 0, 0] = (a * a).sum(dim=-1).unsqueeze(1).expand(nb, b2)
            # diagonal blocks of candidate modalities
            for t, m in enumerate(ms, start=1):
                self_dot = (m * m).sum(dim=-1).unsqueeze(0).expand(nb, b2)
                g[:, :, t, t] = self_dot
                dots = a @ m.t()  # (nb, b2)
                g[:, :, 0, t] = dots
                g[:, :, t, 0] = dots
            # cross dots between candidate modalities
            for s in range(len(ms)):
                for t in range(s + 1, len(ms)):
                    cross = (ms[s] * ms[t]).sum(dim=-1).unsqueeze(0).expand(nb, b2)
                    g[:, :, s + 1, t + 1] = cross
                    g[:, :, t + 1, s + 1] = cross
            det = torch.linalg.det(g.float())
            out[start:end] = volume_from_det(det, mode=mode, clamp_min=clamp_min).float()
        return out


# ---------------------------------------------------------------------------
# Losses (official-aligned definitions)
# ---------------------------------------------------------------------------
def default_targets(
    batch_size: int,
    rank: int = 0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Targets for the contrastive CE: rank * bs + arange(bs).

    Official `model/gram.py` builds `torch.linspace(rank*bs, rank*bs+bs-1, bs)`
    over the all-gathered global batch; in a single process this is
    `arange(batch_size)`.
    """
    return torch.arange(batch_size, dtype=torch.long, device=device) + int(rank) * int(batch_size)


def _as_scalar_tensor(tau, ref: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(tau):
        return tau.to(dtype=ref.dtype, device=ref.device) if not tau.requires_grad else tau
    return torch.tensor(float(tau), dtype=ref.dtype, device=ref.device)


def contrastive_loss_from_volume(
    volume_mat: torch.Tensor,
    tau,
    targets: Optional[torch.Tensor] = None,
    label_smoothing: float = LABEL_SMOOTHING,
) -> torch.Tensor:
    """One direction: CE(-Vol / tau, targets) with optional label smoothing."""
    if volume_mat.ndim != 2:
        raise ValueError(f"volume matrix must be 2D, got {tuple(volume_mat.shape)}")
    if targets is None:
        targets = default_targets(volume_mat.shape[0], device=volume_mat.device)
    targets = targets.to(device=volume_mat.device, dtype=torch.long)
    tau_t = _as_scalar_tensor(tau, volume_mat)
    logits = -volume_mat.float() / tau_t
    return F.cross_entropy(logits, targets, label_smoothing=float(label_smoothing))


def gram_d2a_a2d_loss(
    volume_mat: torch.Tensor,
    tau,
    targets: Optional[torch.Tensor] = None,
    label_smoothing: float = LABEL_SMOOTHING,
) -> Dict[str, torch.Tensor]:
    """Bidirectional loss on an aligned square volume matrix.

    L_D2A = CE(-V / tau, targets); L_A2D = CE(-V^T / tau, targets);
    returned `loss` = 1/2 (L_D2A + L_A2D).

    In the official training loop both directions use all-gathered features and
    the same targets `rank*bs + arange(bs)`; here `volume_mat` is assumed to be
    the aligned (B, B) matrix (single process or after all-gather).
    """
    if volume_mat.ndim != 2 or volume_mat.shape[0] != volume_mat.shape[1]:
        raise ValueError(
            f"aligned square volume matrix required, got {tuple(volume_mat.shape)}"
        )
    l_d2a = contrastive_loss_from_volume(
        volume_mat, tau, targets=targets, label_smoothing=label_smoothing
    )
    l_a2d = contrastive_loss_from_volume(
        volume_mat.t(), tau, targets=targets, label_smoothing=label_smoothing
    )
    return {"loss_d2a": l_d2a, "loss_a2d": l_a2d, "loss": 0.5 * (l_d2a + l_a2d)}


def hard_negative_mask(
    logits: torch.Tensor,
    labels: torch.Tensor,
    neg_pos_ratio: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Keep all positives and the hardest negatives (highest sigmoid score).

    Interface stub for L_DAM hard-negative mining (paper Eq. 7).  Only 1-D
    per-pair logits are supported; returns (selected_logits, selected_labels).
    """
    labels_f = labels.float()
    pos_idx = (labels_f > 0.5).nonzero(as_tuple=False).flatten()
    neg_idx = (labels_f <= 0.5).nonzero(as_tuple=False).flatten()
    if pos_idx.numel() == 0 or neg_idx.numel() == 0:
        return logits, labels
    k = min(int(pos_idx.numel() * float(neg_pos_ratio)), int(neg_idx.numel()))
    k = max(k, 1)
    neg_scores = torch.sigmoid(logits[neg_idx].float())
    keep_neg = neg_idx[neg_scores.topk(k).indices]
    sel = torch.cat([pos_idx, keep_neg])
    return logits[sel], labels_f[sel]


def data_anchor_matching_loss(
    match_logits: torch.Tensor,
    match_labels: torch.Tensor,
    neg_pos_ratio: Optional[float] = None,
) -> torch.Tensor:
    """L_DAM: binary cross-entropy of anchor-candidate matching (paper Eq. 7).

    This plan does not train; the interface is kept for shape / differentiability
    tests only.  If `neg_pos_ratio` is given, hard-negative mining is applied
    (see `hard_negative_mask`).
    """
    logits = match_logits.float().reshape(-1)
    labels = match_labels.float().reshape(-1)
    if logits.numel() != labels.numel():
        raise ValueError("match_logits and match_labels must have the same number of elements")
    if neg_pos_ratio is not None:
        logits, labels = hard_negative_mask(logits, labels, neg_pos_ratio=neg_pos_ratio)
    return F.binary_cross_entropy_with_logits(logits, labels)


def total_loss(
    loss_d2a: torch.Tensor,
    loss_a2d: torch.Tensor,
    loss_dam: Optional[torch.Tensor] = None,
    lam: float = DAM_LAMBDA,
) -> torch.Tensor:
    """L_TOT = 1/2 (L_D2A + L_A2D) + lambda * L_DAM (paper Eq. 8, lambda = 0.1)."""
    total = 0.5 * (loss_d2a + loss_a2d)
    if loss_dam is not None:
        total = total + float(lam) * loss_dam
    return total


class GramContrastiveLoss(nn.Module):
    """Self-test loss module: learnable tau + bidirectional volume contrastive loss.

    Official-aligned choices:
      * tau is a learnable scalar initialized at 0.07 (not a fixed constant);
      * F.cross_entropy uses label_smoothing = 0.1;
      * volume uses path 1 (clamp) for finite gradients;
      * targets default to rank*bs + arange(bs).
    """

    def __init__(
        self,
        tau_init: float = TAU_INIT,
        label_smoothing: float = LABEL_SMOOTHING,
        lam: float = DAM_LAMBDA,
        clamp_min: float = CLAMP_MIN,
    ) -> None:
        super().__init__()
        self.tau = nn.Parameter(torch.tensor(float(tau_init), dtype=torch.float32))
        self.label_smoothing = float(label_smoothing)
        self.lam = float(lam)
        self.clamp_min = float(clamp_min)

    def forward(
        self,
        anchor: torch.Tensor,
        modalities: Iterable[torch.Tensor],
        targets: Optional[torch.Tensor] = None,
        dam_logits: Optional[torch.Tensor] = None,
        dam_labels: Optional[torch.Tensor] = None,
        neg_pos_ratio: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        vol = volume_matrix(
            anchor, modalities, mode="clamp", normalize=True, clamp_min=self.clamp_min
        )
        if vol.shape[0] != vol.shape[1]:
            raise ValueError(
                "GramContrastiveLoss expects aligned anchors/candidates of equal size; "
                f"got volume matrix {tuple(vol.shape)}"
            )
        out = gram_d2a_a2d_loss(
            vol, self.tau, targets=targets, label_smoothing=self.label_smoothing
        )
        if dam_logits is not None or dam_labels is not None:
            if dam_logits is None or dam_labels is None:
                raise ValueError("dam_logits and dam_labels must be given together")
            l_dam = data_anchor_matching_loss(dam_logits, dam_labels, neg_pos_ratio=neg_pos_ratio)
            out["loss_dam"] = l_dam
            out["loss_total"] = total_loss(out["loss_d2a"], out["loss_a2d"], l_dam, lam=self.lam)
        else:
            out["loss_total"] = total_loss(out["loss_d2a"], out["loss_a2d"], None, lam=self.lam)
        out["volume"] = vol
        return out


__all__ = [
    "CLAMP_MIN",
    "TAU_INIT",
    "LABEL_SMOOTHING",
    "DAM_LAMBDA",
    "l2_normalize",
    "gram_matrix",
    "gram_determinant",
    "volume",
    "volume_official",
    "volume_from_det",
    "volume_matrix",
    "default_targets",
    "contrastive_loss_from_volume",
    "gram_d2a_a2d_loss",
    "hard_negative_mask",
    "data_anchor_matching_loss",
    "total_loss",
    "GramContrastiveLoss",
]
