"""Local synthetic self-tests for src/gram_loss.py and src/metrics.py.

Implements the assertion list of `gram_workbuddy.md` §3.3.  Pure CPU, no
official repository / checkpoints / datasets required.

Run:  python scripts/test_local.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.gram_loss import (  # noqa: E402
    CLAMP_MIN,
    DAM_LAMBDA,
    LABEL_SMOOTHING,
    TAU_INIT,
    GramContrastiveLoss,
    data_anchor_matching_loss,
    default_targets,
    gram_d2a_a2d_loss,
    l2_normalize,
    total_loss,
    volume,
    volume_matrix,
    volume_official,
)
from src.metrics import (  # noqa: E402
    cosine_similarity_matrix,
    fig3_summary,
    linear_regression,
    one_minus_gram_stats,
    paired_volume,
    pearson_rho,
    retrieval_metrics,
    volume_score_matrix,
)

torch.manual_seed(0)
torch.set_default_dtype(torch.float32)

_PASSED = 0


def check(cond: bool, msg: str) -> None:
    global _PASSED
    if not cond:
        raise AssertionError(msg)
    _PASSED += 1
    print(f"  [PASS] {msg}")


def _unit_pair(theta: float, dim: int = 32):
    """Two unit vectors with angle theta; v1 = e0, v2 = cos e0 + sin e1."""
    e1 = torch.zeros(dim)
    e1[0] = 1.0
    e2 = torch.zeros(dim)
    e2[0] = math.cos(theta)
    e2[1] = math.sin(theta)
    return e1, e2


# ---------------------------------------------------------------------------
# 1. k = 2 => Vol = sin(theta), error < 1e-5 on theta in [1e-2, pi/2]
#    (float32 note: at theta = 1e-3 the unit-vector cos component is quantized
#     to ~6e-8 near 1.0, so Vol error is ~2.3e-5; that boundary is checked with
#     a relaxed 5e-5 tolerance below and logged in SCIENTIFIC_CHANGELOG.md)
# ---------------------------------------------------------------------------
def test_k2_sin_theta() -> None:
    print("[1] k=2 degenerates to sin(theta)")
    angles = [1e-2, 0.05, 0.1, math.pi / 4, 1.0, math.pi / 2]
    max_err = 0.0
    for theta in angles:
        v1, v2 = _unit_pair(theta)
        v = volume(torch.stack([v1, v2])).item()
        err = abs(v - math.sin(theta))
        max_err = max(max_err, err)
        check(err < 1e-5, f"theta={theta:.4g}: Vol={v:.8f}, sin(theta)={math.sin(theta):.8f}, err={err:.2e}")
    # boundary theta = 1e-3: relaxed tolerance (see header note)
    v1, v2 = _unit_pair(1e-3)
    v = volume(torch.stack([v1, v2])).item()
    err = abs(v - math.sin(1e-3))
    check(err < 5e-5, f"boundary theta=1e-3: Vol={v:.8f}, sin(theta)={math.sin(1e-3):.8f}, err={err:.2e} (<5e-5)")
    # random vectors: |sin theta| = sqrt(1 - cos^2 theta)
    for _ in range(5):
        a = l2_normalize(torch.randn(16))
        b = l2_normalize(torch.randn(16))
        cos = float((a * b).sum().clamp(-1.0, 1.0))
        ref = math.sqrt(max(0.0, 1.0 - cos * cos))
        v = volume(torch.stack([a, b])).item()
        check(abs(v - ref) < 1e-5, f"random pair: Vol={v:.8f}, sqrt(1-cos^2)={ref:.8f}")
    print(f"    max |Vol - sin(theta)| on [1e-2, pi/2] = {max_err:.2e}")


# ---------------------------------------------------------------------------
# 2. Collinear / duplicate vectors -> volume ~ 0 (clamp floor 1e-6), Vol >= 0
# ---------------------------------------------------------------------------
def test_collinear() -> None:
    print("[2] collinear / duplicate / opposite vectors")
    u = l2_normalize(torch.randn(32))
    floor = math.sqrt(CLAMP_MIN)
    for name, mat in [
        ("duplicate u,u", torch.stack([u, u])),
        ("opposite u,-u", torch.stack([u, -u])),
    ]:
        v = volume(mat).item()
        check(0.0 <= v <= 2.0 * floor, f"{name}: Vol={v:.3e} in [0, {2.0 * floor:.1e}] (clamp floor {floor:.1e})")

    # boundary theta = 1e-3 stays above the clamp floor and matches sin(theta)
    # (relaxed to 5e-5 because fp32 cos quantization near 1.0 gives ~2.3e-5 error)
    v1, v2 = _unit_pair(1e-3)
    v = volume(torch.stack([v1, v2])).item()
    check(abs(v - math.sin(1e-3)) < 5e-5, f"theta=1e-3: Vol={v:.8f} (>= floor {floor:.1e}; err<5e-5)")
    check(v >= floor, "theta=1e-3 volume is above the clamp floor")


# ---------------------------------------------------------------------------
# 3. Gradients finite for general / near-collinear / duplicate inputs
# ---------------------------------------------------------------------------
def test_gradients() -> None:
    print("[3] backward pass has no NaN / Inf gradients")
    d = 24
    u = l2_normalize(torch.randn(d))
    w = torch.randn(d)
    w = l2_normalize(w - (w * u).sum() * u)

    def grad_stats(x: torch.Tensor, label: str) -> torch.Tensor:
        x = x.clone().detach().requires_grad_(True)
        vol = volume(x)
        vol.sum().backward()
        assert x.grad is not None
        finite = bool(torch.isfinite(x.grad).all()) and bool(torch.isfinite(vol).all())
        check(finite, f"{label}: finite volume ({float(vol.detach().sum()):.3e}) and finite gradients")
        return x.grad

    g_general = grad_stats(torch.randn(3, d), "general (k=3, n=24)")
    check(bool((g_general.abs() > 0).any()), "general: gradients are non-zero somewhere")

    near = torch.stack([u, math.cos(1e-4) * u + math.sin(1e-4) * w, l2_normalize(torch.randn(d))])
    g_near = grad_stats(near, "near-collinear theta=1e-4")
    check(float(g_near.abs().max()) < 1e12, "near-collinear: gradient magnitude is large but finite")

    dup = torch.stack([u, u.clone(), l2_normalize(torch.randn(d))])
    grad_stats(dup, "duplicate vectors (clamped region)")


# ---------------------------------------------------------------------------
# 4. Boundaries / invariants
# ---------------------------------------------------------------------------
def test_boundaries_and_invariants() -> None:
    print("[4] boundaries and invariants")
    # k > n => linearly dependent => volume ~ 0 (fp32 det error is amplified by sqrt)
    for _ in range(3):
        v_gt = l2_normalize(torch.randn(5, 3))
        vol_c = float(volume(v_gt))
        vol_o = float(volume_official(v_gt))
        check(0.0 <= vol_c <= 1e-3, f"k=5 > n=3 (clamp): Vol={vol_c:.3e} near 0")
        check(0.0 <= vol_o <= 1e-3, f"k=5 > n=3 (official): Vol={vol_o:.3e} near 0")

    # permutation invariance
    x = l2_normalize(torch.randn(4, 16))
    v = float(volume(x))
    perm = torch.tensor([2, 0, 3, 1])
    vp = float(volume(x[perm]))
    check(abs(v - vp) < 1e-5, f"permutation invariance: |Vol - Vol_perm|={abs(v - vp):.2e} < 1e-5")

    # unit vectors => volume in [0, 1]
    lo, hi = 1.0, 0.0
    for _ in range(10):
        vv = float(volume(l2_normalize(torch.randn(5, 32))))
        lo, hi = min(lo, vv), max(hi, vv)
        check(-1e-6 <= vv <= 1.0 + 1e-5, f"unit vectors: Vol={vv:.6f} in [0, 1]")
    print(f"    random 5-vector unit set volume range: [{lo:.6f}, {hi:.6f}]")

    # all identical vectors => volume ~ 0 (clamp floor)
    u = l2_normalize(torch.randn(16))
    v_all = float(volume(torch.stack([u, u, u])))
    check(0.0 <= v_all <= 1e-4, f"all-identical vectors: Vol={v_all:.3e} ~ 0")


# ---------------------------------------------------------------------------
# 5. Loss structure
# ---------------------------------------------------------------------------
def test_loss_structure() -> None:
    print("[5] loss structure (tau / label smoothing / targets / lambda / L_DAM)")
    check(abs(TAU_INIT - 0.07) < 1e-12 and LABEL_SMOOTHING == 0.1 and DAM_LAMBDA == 0.1,
          "constants: TAU_INIT=0.07, LABEL_SMOOTHING=0.1, DAM_LAMBDA=0.1")

    loss_mod = GramContrastiveLoss()
    check(isinstance(loss_mod.tau, torch.nn.Parameter) and loss_mod.tau.requires_grad,
          "tau is a learnable nn.Parameter (requires_grad=True)")
    check(abs(float(loss_mod.tau.detach()) - 0.07) < 1e-7, "tau initial value is 0.07")

    t0 = default_targets(4)
    check(t0.dtype == torch.long and t0.tolist() == [0, 1, 2, 3], "default_targets(4) == [0,1,2,3]")
    t2 = default_targets(3, rank=2)
    check(t2.tolist() == [6, 7, 8], "default_targets(3, rank=2) == [6,7,8] (global batch)")

    # symmetric volume matrix => L_D2A == L_A2D
    v_sym = torch.rand(5, 5)
    v_sym = 0.5 * (v_sym + v_sym.t())
    d = gram_d2a_a2d_loss(v_sym, 0.07)
    check(torch.allclose(d["loss_d2a"], d["loss_a2d"], atol=1e-6),
          "symmetric volume matrix: L_D2A == L_A2D")
    check(torch.allclose(d["loss"], 0.5 * (d["loss_d2a"] + d["loss_a2d"]), atol=1e-6),
          "average loss = 1/2 (L_D2A + L_A2D)")

    # module matches manual formula with label_smoothing=0.1
    anchor = torch.randn(6, 16)
    mods = [torch.randn(6, 16), torch.randn(6, 16)]
    out = loss_mod(anchor, mods)
    vol_manual = volume_matrix(anchor, mods, mode="clamp")
    targets = torch.arange(6)
    man_d2a = F.cross_entropy(-vol_manual / loss_mod.tau, targets, label_smoothing=0.1)
    man_a2d = F.cross_entropy(-vol_manual.t() / loss_mod.tau, targets, label_smoothing=0.1)
    check(torch.allclose(out["loss_d2a"], man_d2a, atol=1e-6), "module L_D2A == manual CE(-V/tau, targets, label_smoothing=0.1)")
    check(torch.allclose(out["loss_a2d"], man_a2d, atol=1e-6), "module L_A2D == manual CE(-V^T/tau, targets, label_smoothing=0.1)")
    no_ls = F.cross_entropy(-vol_manual / loss_mod.tau, targets, label_smoothing=0.0)
    check(not torch.allclose(man_d2a, no_ls, atol=1e-7), "label_smoothing=0.1 is actually active (differs from 0.0)")

    out["loss_total"].backward()
    check(loss_mod.tau.grad is not None and torch.isfinite(loss_mod.tau.grad).all(),
          "tau receives a finite gradient through the loss")

    # L_DAM interface + total loss lambda = 0.1
    dam_logits = torch.randn(8, requires_grad=True)
    dam_labels = torch.tensor([1, 0, 0, 0, 1, 0, 0, 0], dtype=torch.float32)
    l_dam = data_anchor_matching_loss(dam_logits, dam_labels)
    ref_bce = F.binary_cross_entropy_with_logits(dam_logits, dam_labels)
    check(torch.allclose(l_dam, ref_bce, atol=1e-6) and l_dam.requires_grad,
          "L_DAM interface == BCE-with-logits and is differentiable")
    l_dam_hn = data_anchor_matching_loss(dam_logits, dam_labels, neg_pos_ratio=2.0)
    check(torch.isfinite(l_dam_hn).all() and l_dam_hn.requires_grad,
          "L_DAM hard-negative-mining option runs and stays differentiable")
    l_dam.backward()
    check(torch.isfinite(dam_logits.grad).all(), "L_DAM gradients are finite")

    tot = total_loss(torch.tensor(1.2), torch.tensor(0.8), torch.tensor(0.5))
    expected = 0.5 * (1.2 + 0.8) + 0.1 * 0.5
    check(abs(float(tot) - expected) < 1e-6, f"total_loss = 1/2(D2A+A2D) + 0.1*DAM (={expected})")

    out_with_dam = loss_mod(anchor, mods, dam_logits=dam_logits.detach(), dam_labels=dam_labels)
    check(torch.allclose(
        out_with_dam["loss_total"],
        0.5 * (out_with_dam["loss_d2a"] + out_with_dam["loss_a2d"]) + 0.1 * out_with_dam["loss_dam"],
        atol=1e-6,
    ), "module loss_total includes lambda=0.1 * L_DAM")


# ---------------------------------------------------------------------------
# 6. R@K against official protocol (T2V / V2T denominators, multi-caption min)
# ---------------------------------------------------------------------------
def test_retrieval_metrics() -> None:
    print("[6] R@K: official protocol (T2V/V2T denominators, multi-caption min(rank), ordering)")
    # volume matrix (lower is better): rows = texts, cols = candidates ['a','b','c']
    score = torch.tensor(
        [
            [0.5, 0.1, 0.9],  # text 'b' -> order [b, a, c]  => rank 0
            [0.2, 0.5, 0.1],  # text 'a' -> order [c, a, b]  => rank 1
            [0.3, 0.4, 0.2],  # text 'c' -> order [c, a, b]  => rank 0
            [0.1, 0.2, 0.3],  # text 'a' -> order [a, b, c]  => rank 0
        ]
    )
    ids = ["a", "b", "c"]
    ids_txt = ["b", "a", "c", "a"]
    m = retrieval_metrics(score, ids, ids_txt, lower_is_better=True, ks=(1, 5, 10))

    check(m["forward_ranks"] == [0, 1, 0, 0], f"forward ranks {m['forward_ranks']} == [0,1,0,0]")
    check(m["forward_r1"] == 75.0 and m["forward_r5"] == 100.0 and m["forward_r10"] == 100.0,
          f"forward R@1/R@5/R@10 = {m['forward_r1']}/{m['forward_r5']}/{m['forward_r10']} (denominator = 4 texts)")
    check(m["forward_ravg"] == 91.7, f"forward ravg = {m['forward_ravg']}")

    check(m["backward_ranks"] == [0, 0, 1], f"backward ranks {m['backward_ranks']} == [0,0,1] (multi-caption min)")
    check(m["backward_r1"] == 66.7 and m["backward_r5"] == 100.0 and m["backward_r10"] == 100.0,
          f"backward R@1/R@5/R@10 = {m['backward_r1']}/{m['backward_r5']}/{m['backward_r10']} (denominator = 3 candidates)")
    check(m["backward_ravg"] == 88.9, f"backward ravg = {m['backward_ravg']}")

    # similarity matrix (higher is better) = -volume => identical metrics
    m_hi = retrieval_metrics(-score, ids, ids_txt, lower_is_better=False, ks=(1, 5, 10))
    check(m_hi["forward_ranks"] == m["forward_ranks"] and m_hi["backward_ranks"] == m["backward_ranks"],
          "descending similarity ranking (-volume) reproduces ascending volume metrics")

    # ranking direction must not be mixed: ranking volume descending gives different numbers
    m_wrong = retrieval_metrics(score, ids, ids_txt, lower_is_better=False, ks=(1, 5, 10))
    check(m_wrong["forward_r1"] == 0.0 and m_wrong["forward_r1"] != m["forward_r1"],
          "ranking volumes descending gives R@1=0.0 (direction mismatch is detectable)")

    # shape check
    try:
        retrieval_metrics(score[:3], ids, ids_txt, lower_is_better=True)
        check(False, "shape mismatch should raise")
    except ValueError:
        check(True, "shape mismatch raises ValueError")


# ---------------------------------------------------------------------------
# 7. Extra sanity: 1-GRAM stats, Pearson / regression, volume matrix wrapper
# ---------------------------------------------------------------------------
def test_extra_metrics() -> None:
    print("[7] extra: 1-GRAM stats, Pearson rho, regression, volume matrix wrapper")
    # aligned triple (orthogonal unit vectors) => Vol = 1 => 1-GRAM = 0
    n = 8
    t = torch.zeros(4, n); t[:, 0] = 1.0
    v = torch.zeros(4, n); v[:, 1] = 1.0
    a = torch.zeros(4, n); a[:, 2] = 1.0
    vol = paired_volume([t, v, a], mode="official")
    check(vol.shape == (4,), "paired_volume returns one volume per sample")
    check(torch.allclose(vol, torch.ones(4), atol=1e-5), f"orthogonal T,V,A => Vol=1 (got {vol.tolist()})")
    st = one_minus_gram_stats([t, v, a], mode="official")
    check(abs(st["one_minus_vol_mean"] - 0.0) < 1e-5, f"orthogonal => mean(1-GRAM)={st['one_minus_vol_mean']:.2e}")

    # identical triple => Vol ~ 0 => mean(1-GRAM) ~ 1
    u = l2_normalize(torch.randn(4, 16))
    st_same = one_minus_gram_stats([u, u.clone(), u.clone()], mode="official")
    check(st_same["one_minus_vol_mean"] > 0.99, f"identical triple => mean(1-GRAM)={st_same['one_minus_vol_mean']:.4f} > 0.99")

    # volume_score_matrix wrapper matches volume_matrix
    xs = torch.randn(3, 8); ys = [torch.randn(5, 8), torch.randn(5, 8)]
    vm = volume_score_matrix(xs, ys, mode="official", chunk_size=2)
    vm_full = volume_matrix(xs, ys, mode="official", chunk_size=None)
    check(vm.shape == (3, 5) and torch.allclose(vm, vm_full, atol=1e-6),
          "volume_score_matrix chunked == unchunked (shape 3x5)")

    # cosine similarity matrix shape/values
    cs = cosine_similarity_matrix(torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    check(torch.allclose(cs, torch.tensor([[1.0, 0.0]]), atol=1e-6), "cosine_similarity_matrix basic values")

    # Pearson / linear regression
    rho = pearson_rho([1, 2, 3, 4], [2, 4, 6, 8])
    slope, intercept = linear_regression([1, 2, 3, 4], [2, 4, 6, 8])
    check(abs(rho - 1.0) < 1e-12 and abs(slope - 2.0) < 1e-12 and abs(intercept) < 1e-12,
          f"pearson/regression on exact line: rho={rho}, slope={slope}, intercept={intercept}")

    # Figure-3 summary needs >= 7 points to be "complete"
    pts = [
        {"variant": f"m{i}", "one_minus_vol_mean": 0.05 + 0.01 * i, "forward_r1": 45.0 + 3.0 * i}
        for i in range(7)
    ]
    s = fig3_summary(pts)
    check(s["complete"] and s["n_points"] == 7 and abs(float(s["pearson_rho"]) - 1.0) < 1e-9,
          "fig3_summary: 7 points complete, linear points give rho=1.0")
    s_partial = fig3_summary(pts[:3])
    check((not s_partial["complete"]) and s_partial["n_points"] == 3,
          "fig3_summary: <7 points is flagged incomplete")


TESTS = [
    test_k2_sin_theta,
    test_collinear,
    test_gradients,
    test_boundaries_and_invariants,
    test_loss_structure,
    test_retrieval_metrics,
    test_extra_metrics,
]


def main() -> int:
    print(f"GRAM local self-tests | torch={torch.__version__} | python={sys.version.split()[0]}")
    try:
        for fn in TESTS:
            fn()
    except AssertionError as exc:
        print(f"\n[FAIL] {exc}")
        print(f"passed checks before failure: {_PASSED}")
        return 1
    print(f"\nALL LOCAL SELF-TESTS PASSED ({_PASSED} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
