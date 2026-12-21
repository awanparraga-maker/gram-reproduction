#!/usr/bin/env python
"""Local CPU re-evaluation of dumped GRAM features (plan §3.4 / §5.6).

Reads `features.pt` files produced by `scripts/extract_feats.py` (or the
official dump), recomputes volume-matrix R@K and 1-GRAM statistics on CPU,
checks the main T-VAS zero-shot target (R@1 within +/-0.5 pp), aggregates
Figure-3 points across model variants (rho needs all 7 variants) and draws an
optional qualitative Figure-6-style sketch.

Outputs (default --out-dir outputs):
  metrics.csv, fig3_points.csv, fig3_scatter.png (only if 7 variants),
  eval_status.json, LOG.md, optional fig6_sketch.png

Dependencies: numpy, torch (CPU), matplotlib (plotting only).
No GPU, no model, no official repository needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.metrics import (  # noqa: E402
    cosine_similarity_matrix,
    fig3_summary,
    one_minus_gram_stats,
    plot_confusion_panels,
    plot_fig3_scatter,
    retrieval_confusion_matrix,
    retrieval_metrics,
    volume_score_matrix,
)

# Paper targets (MSR-VTT 1,000 test, zero-shot, T-V-A-S): Table 1 (R@1), Tables 8/9 (R@10)
TARGET_VARIANT = "gram_pretrained_tvas"
TARGET_VALUES = {
    "forward_r1": 54.8,
    "forward_r10": 82.9,
    "backward_r1": 52.9,
    "backward_r10": 82.9,
}
METRIC_COLUMNS = [
    "variant",
    "features_path",
    "n_samples",
    "n_texts",
    "n_candidates",
    "feat_dim",
    "volume_mode",
    "vol_mean",
    "one_minus_vol_mean",
    "forward_r1",
    "forward_r5",
    "forward_r10",
    "forward_recall",
    "forward_ravg",
    "backward_r1",
    "backward_r5",
    "backward_r10",
    "backward_recall",
    "backward_ravg",
]


def _load_features(path: Path) -> Dict[str, Any]:
    data = torch.load(str(path), map_location="cpu")
    if not isinstance(data, dict) or data.get("feat_t") is None:
        raise ValueError(f"{path}: not a feature file (missing feat_t)")
    for key in ("feat_v", "feat_a"):
        if data.get(key) is None:
            raise ValueError(f"{path}: missing {key}")
    return data


def _evaluate_one(path: Path, features_dir: Path, volume_mode: str) -> Dict[str, Any]:
    data = _load_features(path)
    meta = data.get("meta") or {}
    variant = str(meta.get("variant_name") or path.parent.name)
    feat_t = data["feat_t"].float()
    feat_v = data["feat_v"].float()
    feat_a = data["feat_a"].float()
    feat_s = data.get("feat_s")
    feat_s = feat_s.float() if feat_s is not None else None

    ids = data.get("ids")
    if ids is None:
        ids = [f"idx{i:06d}" for i in range(int(feat_t.shape[0]))]
    ids = [str(x) for x in ids]
    ids_txt = data.get("ids_txt")
    if not ids_txt:
        if len(ids) != int(feat_t.shape[0]):
            raise ValueError(
                f"{path}: ids_txt missing and len(ids)={len(ids)} != feat_t rows={feat_t.shape[0]}"
            )
        ids_txt = list(ids)  # official test annotation has 1 caption per video
    ids_txt = [str(x) for x in ids_txt]

    modalities = [feat_v, feat_a] + ([feat_s] if feat_s is not None else [])
    vol_matrix = volume_score_matrix(feat_t, modalities, mode=volume_mode, chunk_size=128)
    metrics = retrieval_metrics(vol_matrix, ids=ids, ids_txt=ids_txt, lower_is_better=True, ks=(1, 5, 10))

    row: Dict[str, Any] = {
        "variant": variant,
        "features_path": str(path.relative_to(features_dir)) if path.is_relative_to(features_dir) else str(path),
        "n_samples": int(feat_t.shape[0]),
        "n_texts": int(feat_t.shape[0]),
        "n_candidates": int(feat_v.shape[0]),
        "feat_dim": int(feat_t.shape[1]),
        "volume_mode": volume_mode,
        "vol_mean": None,
        "one_minus_vol_mean": None,
    }
    for key in (
        "forward_r1", "forward_r5", "forward_r10", "forward_recall", "forward_ravg",
        "backward_r1", "backward_r5", "backward_r10", "backward_recall", "backward_ravg",
    ):
        row[key] = metrics.get(key)

    # Figure-3 x value: mean(1 - Vol(T, V, A)) over samples (needs aligned T/V/A rows)
    try:
        stats = one_minus_gram_stats([feat_t, feat_v, feat_a], mode=volume_mode)
        row["vol_mean"] = stats["vol_mean"]
        row["one_minus_vol_mean"] = stats["one_minus_vol_mean"]
    except ValueError as exc:
        row["one_minus_vol_error"] = str(exc)
    row["_meta"] = meta
    return row


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in columns})


def _check_targets(rows: Sequence[Dict[str, Any]], tolerance_pp: float) -> Dict[str, Any]:
    matches = [r for r in rows if str(r["variant"]) == TARGET_VARIANT]
    if not matches:
        return {
            "target_variant": TARGET_VARIANT,
            "executed": False,
            "reason": f"no features with variant == {TARGET_VARIANT!r}",
            "tolerance_pp": tolerance_pp,
        }
    row = matches[0]
    checks = {}
    for key, target in TARGET_VALUES.items():
        val = row.get(key)
        if val is None:
            checks[key] = {"value": None, "target": target, "passed": False}
            continue
        delta = float(val) - float(target)
        checks[key] = {
            "value": float(val),
            "target": float(target),
            "delta_pp": round(delta, 3),
            "passed": abs(delta) <= float(tolerance_pp),
        }
    # Primary acceptance per plan §1.3: R@1 (forward & backward) within tolerance.
    passed = bool(checks["forward_r1"]["passed"] and checks["backward_r1"]["passed"])
    return {
        "target_variant": TARGET_VARIANT,
        "executed": True,
        "tolerance_pp": float(tolerance_pp),
        "criterion": "|delta R@1| <= tolerance for both T2V (54.8) and V2T (52.9); R@10 recorded as auxiliary",
        "checks": checks,
        "metric_matched": passed,
    }


def _parse_official_log(path: Path) -> Dict[str, float]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    found: Dict[str, float] = {}
    for m in re.finditer(r"['\"]?([A-Za-z0-9_]*(?:r1|ravg))['\"]?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", text):
        found.setdefault(m.group(1), float(m.group(2)))
    return found


def _make_fig6_sketch(example_path: Path, out_png: Path, volume_mode: str) -> Dict[str, Any]:
    data = torch.load(str(example_path), map_location="cpu")
    labels = [str(x) for x in data["labels"]]
    feat_t = data["feat_t"].float()
    feat_v = data["feat_v"].float()
    feat_a = data["feat_a"].float()
    if feat_t.shape[0] != len(labels) or feat_v.shape[0] != len(labels) or feat_a.shape[0] != len(labels):
        raise ValueError("fig6 example: number of rows must equal len(labels)")
    cos = cosine_similarity_matrix(feat_t, feat_v)
    vol = volume_score_matrix(feat_t, [feat_v, feat_a], mode=volume_mode, chunk_size=None)
    cm_cos, _ = retrieval_confusion_matrix(cos, labels, labels, labels=labels, lower_is_better=False)
    cm_vol, _ = retrieval_confusion_matrix(vol, labels, labels, labels=labels, lower_is_better=True)
    plot_confusion_panels(
        {"cosine similarity (T-V)": cm_cos, f"GRAM volume (T-V-A, {volume_mode})": cm_vol},
        labels,
        str(out_png),
        suptitle="Figure-6 style qualitative sketch (self-chosen clips; NOT paper Figure 6)",
        note="Qualitative illustration only: clips differ from the unpublished paper examples.",
    )
    return {"status": "generated_qualitative", "out_png": str(out_png), "labels": labels}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Offline CPU evaluation of dumped GRAM features")
    parser.add_argument("--features-dir", default="outputs", help="directory scanned recursively for features.pt")
    parser.add_argument("--out-dir", default="outputs", help="directory for metrics.csv / figures / LOG.md")
    parser.add_argument("--tolerance", type=float, default=0.5, help="|delta R@1| tolerance in percentage points")
    parser.add_argument("--volume-mode", choices=["official", "clamp"], default="official",
                        help="official = sqrt(abs(det)) (default, matches official eval); clamp = self-test path")
    parser.add_argument("--fig3-complete-points", type=int, default=7,
                        help="minimum distinct variants required to treat Figure 3 as complete")
    parser.add_argument("--official-log", default=None, help="optional official eval .log/.txt/.json to parse r1 values")
    parser.add_argument("--fig6-example", default=None,
                        help="optional .pt with feat_t/feat_v/feat_a (4 x d each) + labels (4 strings) for a qualitative sketch")
    args = parser.parse_args(argv)

    features_dir = Path(args.features_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_files = sorted(features_dir.rglob("features.pt")) if features_dir.exists() else []

    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    for path in feature_files:
        try:
            rows.append(_evaluate_one(path, features_dir, volume_mode=args.volume_mode))
        except Exception as exc:  # keep going, record error in log
            errors.append(f"{path}: {exc}")

    for r in rows:
        r.pop("_meta", None)

    metrics_csv = out_dir / "metrics.csv"
    _write_csv(metrics_csv, rows, METRIC_COLUMNS + ["one_minus_vol_error"])

    target_check = _check_targets(rows, tolerance_pp=args.tolerance)

    # ---- Figure 3 points (multi-variant correlation) ----
    fig3_points = [
        {
            "variant": r["variant"],
            "one_minus_vol_mean": r["one_minus_vol_mean"],
            "forward_r1": r["forward_r1"],
            "backward_r1": r["backward_r1"],
            "n_samples": r["n_samples"],
        }
        for r in rows
        if r.get("one_minus_vol_mean") is not None
    ]
    fig3_sum: Dict[str, Any] = {"status": "not_started", "n_points": len(fig3_points)}
    fig3_csv = out_dir / "fig3_points.csv"
    _write_csv(
        fig3_csv,
        fig3_points,
        ["variant", "one_minus_vol_mean", "forward_r1", "backward_r1", "n_samples"],
    )
    if fig3_points:
        summary = fig3_summary(fig3_points, complete_min_points=args.fig3_complete_points)
        fig3_sum = {"status": "complete" if summary["complete"] else "partial", **summary}
        if summary["complete"]:
            summary_plot = plot_fig3_scatter(
                fig3_points, str(out_dir / "fig3_scatter.png"), title="Figure 3 style: 1-GRAM vs R@1"
            )
            fig3_sum["out_png"] = summary_plot.get("out_png")
        else:
            fig3_sum["note"] = (
                f"only {len(fig3_points)} variant point(s); Figure 3 needs {args.fig3_complete_points} variants; "
                "do NOT claim rho reproduction"
            )
        _write_csv(
            out_dir / "fig3_points.csv",
            fig3_points,
            ["variant", "one_minus_vol_mean", "forward_r1", "backward_r1", "n_samples"],
        )

    # ---- optional official log parsing ----
    official_log_parsed: Dict[str, Any] = {"path": args.official_log, "parsed": {}}
    if args.official_log:
        log_path = Path(args.official_log)
        if log_path.is_file():
            parsed = _parse_official_log(log_path)
            official_log_parsed = {"path": str(log_path), "parsed": parsed, "n_values": len(parsed)}
        else:
            official_log_parsed["error"] = "official-log file not found"

    # ---- optional Figure-6-style qualitative sketch ----
    fig6_status: Dict[str, Any] = {"status": "not_generated", "reason": "no --fig6-example supplied"}
    if args.fig6_example:
        try:
            fig6_status = _make_fig6_sketch(
                Path(args.fig6_example), out_dir / "fig6_sketch.png", volume_mode=args.volume_mode
            )
        except Exception as exc:  # noqa: BLE001
            fig6_status = {"status": "failed", "error": str(exc)}

    status = {
        "mode": "offline_cpu_recheck",
        "features_dir": str(features_dir),
        "out_dir": str(out_dir),
        "n_feature_files": len(feature_files),
        "n_variants_evaluated": len(rows),
        "errors": errors,
        "volume_mode": args.volume_mode,
        "target_check": target_check,
        "fig3": fig3_sum,
        "fig6": fig6_status,
        "official_log": official_log_parsed,
        "artifacts": {
            "metrics_csv": str(metrics_csv),
            "fig3_points_csv": str(fig3_csv),
            "log_md": str(out_dir / "LOG.md"),
        },
    }
    (out_dir / "eval_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- LOG.md summary ----
    lines: List[str] = []
    lines.append("# Offline evaluation log (CPU re-check)\n")
    lines.append(f"- features scanned: {len(feature_files)} file(s) under `{features_dir}`")
    lines.append(f"- variants evaluated: {len(rows)} | errors: {len(errors)}")
    lines.append(f"- volume mode: `{args.volume_mode}`")
    lines.append("")
    if errors:
        lines.append("## Errors\n")
        for e in errors:
            lines.append(f"- {e}")
        lines.append("")
    lines.append("## Per-variant metrics\n")
    if rows:
        lines.append("| variant | n | feat_dim | vol_mean | 1-GRAM mean | fwd R@1 | fwd R@10 | bwd R@1 | bwd R@10 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in rows:
            def _f(x):
                return "" if x is None else f"{float(x):.4f}"
            lines.append(
                f"| {r['variant']} | {r['n_samples']} | {r['feat_dim']} | {_f(r['vol_mean'])} | "
                f"{_f(r['one_minus_vol_mean'])} | {r.get('forward_r1')} | {r.get('forward_r10')} | "
                f"{r.get('backward_r1')} | {r.get('backward_r10')} |"
            )
    else:
        lines.append("_No features.pt found; nothing evaluated._")
    lines.append("")
    lines.append("## Main target check (T-VAS zero-shot, MSR-VTT 1,000 test)\n")
    if not target_check.get("executed"):
        lines.append(f"- NOT EXECUTED: {target_check.get('reason')}")
    else:
        for key, c in target_check.get("checks", {}).items():
            if c.get("value") is None:
                lines.append(f"- {key}: missing")
            else:
                flag = "PASS" if c["passed"] else "FAIL"
                lines.append(
                    f"- {key}: {c['value']} vs target {c['target']} "
                    f"(delta {c['delta_pp']:+} pp, tolerance +/-{target_check['tolerance_pp']} pp) -> {flag}"
                )
        lines.append(f"- **metric_matched = {target_check.get('metric_matched')}**")
    lines.append("")
    lines.append("## Figure 3 (multi-variant 1-GRAM vs R@1)\n")
    if fig3_sum.get("status") == "not_started":
        lines.append("- NOT STARTED: no valid points (needs features with aligned T/V/A rows)")
    else:
        lines.append(
            f"- status: **{fig3_sum['status']}** | points: {fig3_sum['n_points']} "
            f"(need {fig3_sum.get('complete_min_points')})"
        )
        lines.append(f"- variants: {', '.join(fig3_sum.get('variants', []))}")
        if fig3_sum.get("pearson_rho") is not None:
            lines.append(f"- Pearson rho (forward R@1): {fig3_sum['pearson_rho']:.4f} (paper: 0.923)")
            if fig3_sum.get("pearson_rho_backward") is not None:
                lines.append(f"- Pearson rho (backward R@1): {fig3_sum['pearson_rho_backward']:.4f} (auxiliary)")
            lines.append(f"- OLS: y = {fig3_sum['slope']:.4f} * x + {fig3_sum['intercept']:.4f}")
        else:
            lines.append("- rho: n/a (single point; a model is not a sample-level correlation)")
        if fig3_sum.get("note"):
            lines.append(f"- note: {fig3_sum['note']}")
        if fig3_sum.get("out_png"):
            lines.append(f"- scatter PNG: {fig3_sum['out_png']}")
    lines.append("")
    lines.append("## Figure 6 sketch\n")
    if fig6_status.get("status") == "not_generated":
        lines.append(f"- {fig6_status.get('reason')} (paper example clips are not public; only a qualitative sketch is possible)")
    elif fig6_status.get("status") == "generated_qualitative":
        lines.append(f"- qualitative sketch written: {fig6_status.get('out_png')}")
        lines.append("- explicitly NOT the paper's Figure 6 (self-chosen clips)")
    else:
        lines.append(f"- status: {fig6_status}")
    lines.append("")
    lines.append("## Official log comparison\n")
    if official_log_parsed.get("parsed"):
        lines.append(f"- parsed {official_log_parsed.get('n_values')} r1/ravg values from `{official_log_parsed.get('path')}`")
        for k in sorted(official_log_parsed["parsed"])[:20]:
            lines.append(f"  - {k}: {official_log_parsed['parsed'][k]}")
    elif "error" in official_log_parsed:
        lines.append(f"- error: {official_log_parsed['error']}")
    else:
        lines.append("- not provided (`--official-log`); compare with official eval stdout manually")
    lines.append("")
    (out_dir / "LOG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[eval_offline] variants evaluated: {len(rows)} | errors: {len(errors)}")
    print(f"[eval_offline] wrote {metrics_csv}, {fig3_csv}, {out_dir / 'LOG.md'}, {out_dir / 'eval_status.json'}")
    if len(rows) == 0:
        print("[eval_offline] no features.pt found; nothing to evaluate.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
