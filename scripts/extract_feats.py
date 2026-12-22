#!/usr/bin/env python
"""Dump official GRAM `compute_loss=False` features via a forward hook.

`gram_workbuddy.md` §3.4 / user instruction (3): this script does **not**
implement any model/preprocessing/forward logic.  It launches the official
`run.py` unchanged (same argv, config, checkpoint) and attaches a PyTorch
forward hook to the official GRAM module.  Whenever the official evaluation
calls `model(batch, task, compute_loss=False)`, the returned `evaluation_dict`
already contains the 512-d `contra_head`-projected, `F.normalize`-d features
`feat_t / feat_v / feat_a / feat_s`; the hook only copies them to CPU fp32 and
writes sharded `.pt` files (incremental saves for remote workspace session timeouts).

Usage (single GPU in a ModelScope Notebook instance: NVIDIA A10 24GB; CUDA_VISIBLE_DEVICES=0 pins one GPU):
    cd /mnt/workspace/gram-repro/third_party/GRAM
    CUDA_VISIBLE_DEVICES=0 WANDB_MODE=disabled python -m torch.distributed.launch \
        --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_port 9834 \
        /mnt/workspace/gram-repro/scripts/extract_feats.py \
        --official-repo /mnt/workspace/gram-repro/third_party/GRAM \
        --out-dir /mnt/workspace/gram_outputs/gram_pretrained_tvas \
        --variant-name gram_pretrained_tvas --save-every 8 \
        --expected-samples 1000 \
        --mode testing --pretrain_dir <ckpt-folder> \
        --config /mnt/workspace/gram-repro/configs/gram/retrieval-msrvtt.modelscope.json \
        --output_dir /mnt/workspace/runs/dump_feats

A hook-only self-test (no official repo needed) is available:
    python scripts/extract_feats.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

OFFICIAL_COMMIT = "285f44efb1f00090e23ce86284a8b7fb4ff8a008"
FEATURE_KEYS = ("feat_t", "feat_v", "feat_a", "feat_s")


def _parse_own_args(argv: Sequence[str]):
    parser = argparse.ArgumentParser(
        description="Forward-hook feature dumper for official GRAM evaluation."
    )
    parser.add_argument("--official-repo", default=None, help="path to official GRAM repository")
    parser.add_argument("--out-dir", default=None, help="output directory for shards + features.pt")
    parser.add_argument("--save-every", type=int, default=8, help="flush a shard every N evaluation batches")
    parser.add_argument("--variant-name", default="unnamed_variant", help="label stored in meta (e.g. gram_pretrained_tvas)")
    parser.add_argument("--expected-samples", type=int, default=None, help="error if dumped sample count differs")
    parser.add_argument("--expected-dim", type=int, default=512, help="expected contraidim (official contra_dim=512)")
    parser.add_argument("--selftest", action="store_true", help="run hook-only self-test with a dummy model")
    own, remaining = parser.parse_known_args(list(argv))
    return own, remaining


def _to_cpu_f32(x: Any) -> "torch.Tensor":
    import torch

    if torch.is_tensor(x):
        return x.detach().to(device="cpu", dtype=torch.float32).clone()
    return torch.as_tensor(x, dtype=torch.float32).cpu()


def _as_id_list(ids: Any) -> Optional[List[str]]:
    if ids is None:
        return None
    if isinstance(ids, str):
        return [ids]
    out: List[str] = []
    for x in ids:
        if hasattr(x, "item") and not isinstance(x, (str, bytes)):
            try:
                x = x.item()
            except Exception:
                x = str(x)
        out.append(str(x))
    return out


class FeatureDumper:
    """Collects `evaluation_dict` features per batch and writes sharded `.pt`."""

    def __init__(
        self,
        out_dir: str | Path,
        save_every: int = 8,
        variant_name: str = "unnamed_variant",
        expected_samples: Optional[int] = None,
        expected_dim: int = 512,
        official_commit: str = OFFICIAL_COMMIT,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.save_every = max(1, int(save_every))
        self.variant_name = str(variant_name)
        self.expected_samples = None if expected_samples is None else int(expected_samples)
        self.expected_dim = int(expected_dim)
        self.official_commit = str(official_commit)
        self.extra_meta = dict(extra_meta or {})

        self._buffer: List[Dict[str, Any]] = []
        self._shard_paths: List[str] = []
        self._sample_count = 0
        self._batch_count = 0
        self._buffer_batches = 0

    # -- capture ----------------------------------------------------------
    def add(
        self,
        eval_dict: Any,
        ids: Any = None,
        ids_txt: Any = None,
        task: Any = None,
    ) -> bool:
        """Capture one `compute_loss=False` output dict. Returns True if captured."""
        if not isinstance(eval_dict, dict) or eval_dict.get("feat_t") is None:
            return False
        item: Dict[str, Any] = {}
        for key in FEATURE_KEYS:
            val = eval_dict.get(key)
            if val is not None:
                item[key] = _to_cpu_f32(val)
        n = int(item["feat_t"].shape[0])
        for key in list(item.keys()):
            if int(item[key].shape[0]) != n:
                raise ValueError(f"inconsistent batch size for {key}: {tuple(item[key].shape)} vs {n}")

        id_list = _as_id_list(ids)
        id_txt_list = _as_id_list(ids_txt)
        if id_list is None:
            id_list = [f"idx{self._sample_count + i:06d}" for i in range(n)]
        if len(id_list) != n:
            raise ValueError(f"ids length {len(id_list)} != feature batch size {n}")
        if id_txt_list is not None and len(id_txt_list) != n:
            # ids_txt is per text row; for retrieval batches len(ids_txt) == batch rows == n
            raise ValueError(f"ids_txt length {len(id_txt_list)} != feature batch size {n}")

        item["ids"] = id_list
        item["ids_txt"] = id_txt_list
        item["task"] = None if task is None else str(task)
        self._buffer.append(item)
        self._buffer_batches += 1
        self._batch_count += 1
        self._sample_count += n
        if self._buffer_batches >= self.save_every:
            self._flush()
        return True

    # -- disk I/O ---------------------------------------------------------
    def _flush(self) -> None:
        if not self._buffer:
            return
        first_keys = {k for k in self._buffer[0] if k in FEATURE_KEYS}
        for idx, item in enumerate(self._buffer):
            keys = {k for k in item if k in FEATURE_KEYS}
            if keys != first_keys:
                raise ValueError(
                    f"feature key set changed inside a shard: {sorted(first_keys)} vs {sorted(keys)} (batch {idx})"
                )
        shard: Dict[str, Any] = {}
        for key in sorted(first_keys):
            import torch

            shard[key] = torch.cat([item[key] for item in self._buffer], dim=0)
        shard["ids"] = [x for item in self._buffer for x in item["ids"]]
        shard["ids_txt"] = (
            [x for item in self._buffer for x in item["ids_txt"]]
            if all(item["ids_txt"] is not None for item in self._buffer)
            else None
        )
        shard["tasks"] = [item["task"] for item in self._buffer for _ in range(len(item["ids"]))]
        shard_path = self.out_dir / f"shard_{len(self._shard_paths):05d}.pt"
        import torch

        torch.save(shard, str(shard_path))
        self._shard_paths.append(str(shard_path))
        self._buffer = []
        self._buffer_batches = 0
        print(
            f"[extract_feats] flushed shard {shard_path.name} "
            f"({len(shard['ids'])} samples, keys={sorted(first_keys)})"
        )

    def finalize(self) -> Dict[str, Any]:
        """Flush remaining buffer, merge shards into features.pt + meta.json."""
        import torch

        self._flush()
        if not self._shard_paths:
            raise RuntimeError("no features were captured; check that official evaluation used compute_loss=False")

        shards = [torch.load(p, map_location="cpu") for p in self._shard_paths]
        key_sets = [{k for k in s if k in FEATURE_KEYS} for s in shards]
        if any(ks != key_sets[0] for ks in key_sets):
            raise ValueError(f"shards have inconsistent feature keys: {key_sets}")
        keys = sorted(key_sets[0])
        merged: Dict[str, Any] = {}
        for key in keys:
            merged[key] = torch.cat([s[key] for s in shards], dim=0)
        merged["ids"] = [x for s in shards for x in s["ids"]]
        if all(s.get("ids_txt") is not None for s in shards):
            merged["ids_txt"] = [x for s in shards for x in s["ids_txt"]]
        else:
            merged["ids_txt"] = None
        merged["tasks"] = [x for s in shards for x in s["tasks"]]

        n = len(merged["ids"])
        feature_stats: Dict[str, Any] = {}
        dims: Dict[str, int] = {}
        for key in keys:
            t = merged[key]
            dims[key] = int(t.shape[-1]) if t.ndim == 2 else -1
            norms = torch.linalg.vector_norm(t.float(), dim=-1) if t.ndim == 2 else None
            feature_stats[key] = {
                "shape": list(t.shape),
                "dim": dims[key],
                "norm_mean": float(norms.mean()) if norms is not None and norms.numel() else None,
                "norm_min": float(norms.min()) if norms is not None and norms.numel() else None,
                "norm_max": float(norms.max()) if norms is not None and norms.numel() else None,
            }
        dim_ok = all(v == self.expected_dim for v in dims.values())
        norm_ok = all(
            abs((st["norm_mean"] or 0.0) - 1.0) < 1e-3 for st in feature_stats.values()
        )

        meta: Dict[str, Any] = {
            "variant_name": self.variant_name,
            "official_repo_commit": self.official_commit,
            "source": "official model forward output evaluation_dict (compute_loss=False) captured by forward hook",
            "feature_keys": keys,
            "samples": n,
            "batches": self._batch_count,
            "expected_samples": self.expected_samples,
            "expected_dim": self.expected_dim,
            "dims": dims,
            "dim_ok": bool(dim_ok),
            "norm_ok": bool(norm_ok),
            "feature_stats": feature_stats,
            "shards": [Path(p).name for p in self._shard_paths],
            "created_unix": None,  # filled below via time
            "wandb_mode": os.environ.get("WANDB_MODE", ""),
            "extra_meta": self.extra_meta,
        }
        import time

        meta["created_unix"] = int(time.time())

        merged["meta"] = meta
        features_path = self.out_dir / "features.pt"
        torch.save(merged, str(features_path))
        sha = hashlib.sha256(Path(features_path).read_bytes()).hexdigest()
        meta["features_sha256"] = sha
        meta["filesize_bytes"] = int(features_path.stat().st_size)
        with open(self.out_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        print(
            f"[extract_feats] wrote {features_path} | samples={n} | keys={keys} | "
            f"dims={dims} | dim_ok={dim_ok} | norm_ok={norm_ok} | sha256={sha}"
        )
        if not dim_ok:
            raise RuntimeError(f"feature dim mismatch: dims={dims}, expected {self.expected_dim}")
        if self.expected_samples is not None and n != self.expected_samples:
            raise RuntimeError(f"dumped sample count {n} != expected {self.expected_samples}")
        return meta


# ---------------------------------------------------------------------------
# Hook installation
# ---------------------------------------------------------------------------
def _unwrap_module(model: Any):
    m = model
    seen = set()
    while hasattr(m, "module") and id(m) not in seen:
        seen.add(id(m))
        m = m.module
    return m


def attach_feature_hook(model: Any, dumper: FeatureDumper):
    """Attach a forward hook on the official module's compute_loss=False output."""
    import torch  # noqa: F401  (ensures torch is importable before hooking)

    target = _unwrap_module(model)

    def _hook(_module, args, kwargs, output):
        if not isinstance(output, dict) or output.get("feat_t") is None:
            return None
        batch = None
        if len(args) > 0 and isinstance(args[0], dict):
            batch = args[0]
        elif isinstance(kwargs.get("batch"), dict):
            batch = kwargs.get("batch")
        ids = batch.get("ids") if isinstance(batch, dict) else None
        ids_txt = batch.get("ids_txt") if isinstance(batch, dict) else None
        task = None
        if len(args) > 1:
            task = args[1]
        elif "task" in kwargs:
            task = kwargs.get("task")
        dumper.add(output, ids=ids, ids_txt=ids_txt, task=task)
        return None

    return target.register_forward_hook(_hook, with_kwargs=True)


# ---------------------------------------------------------------------------
# Self-test (dummy model, hook mechanics only)
# ---------------------------------------------------------------------------
def _selftest() -> int:
    import shutil

    import torch
    import torch.nn as nn

    class DummyModel(nn.Module):
        def forward(self, batch, task=None, compute_loss=True):
            if compute_loss:
                return {"loss": torch.tensor(0.0)}
            b = len(batch["ids"])
            return {
                key: torch.nn.functional.normalize(torch.randn(b, 512), dim=-1)
                for key in ("feat_t", "feat_v", "feat_a", "feat_s")
            }

    tmp = tempfile.mkdtemp(prefix="gram_dump_selftest_")
    try:
        dumper = FeatureDumper(
            os.path.join(tmp, "out"),
            save_every=2,
            variant_name="selftest",
            expected_samples=12,
            expected_dim=512,
        )
        model = DummyModel()
        attach_feature_hook(model, dumper)
        with torch.no_grad():
            model({"ids": ["x"], "ids_txt": ["x"]}, "ret%tvas", compute_loss=True)  # training dict ignored
            for b in range(3):
                ids = [f"v{4 * b + j}" for j in range(4)]
                model({"ids": ids, "ids_txt": ids}, "ret%tvas", compute_loss=False)
        meta = dumper.finalize()
        assert meta["samples"] == 12, meta["samples"]
        assert meta["feature_keys"] == ["feat_a", "feat_s", "feat_t", "feat_v"], meta["feature_keys"]
        out_dir = os.path.join(tmp, "out")
        assert os.path.isfile(os.path.join(out_dir, "features.pt"))
        assert os.path.isfile(os.path.join(out_dir, "meta.json"))
        loaded = torch.load(os.path.join(out_dir, "features.pt"), map_location="cpu")
        assert loaded["feat_t"].shape == (12, 512)
        assert loaded["ids"][0] == "v0" and loaded["ids"][-1] == "v11"
        print("[extract_feats] hook selftest PASSED (12 samples, 4 keys, shards merged)")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Official-run wrapper
# ---------------------------------------------------------------------------
def _run_official(own, official_argv: Sequence[str]) -> int:
    if not own.official_repo or not own.out_dir:
        raise SystemExit("--official-repo and --out-dir are required unless --selftest is used")
    repo = Path(own.official_repo).resolve()
    if not (repo / "run.py").is_file():
        raise SystemExit(f"official run.py not found under {repo}")

    # Logging-only safety: run.py calls wandb.init() even in testing mode.
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("LOCAL_RANK", "0")

    dumper = FeatureDumper(
        out_dir=own.out_dir,
        save_every=own.save_every,
        variant_name=own.variant_name,
        expected_samples=own.expected_samples,
        expected_dim=own.expected_dim,
        official_commit=OFFICIAL_COMMIT,
        extra_meta={"official_argv": list(official_argv)},
    )

    sys.path.insert(0, str(repo))
    os.chdir(str(repo))

    import utils.build_model as build_model_mod

    orig_build_model = build_model_mod.build_model

    def patched_build_model(args_cfg):
        model, optimizer_ckpt, start_step = orig_build_model(args_cfg)
        attach_feature_hook(model, dumper)
        return model, optimizer_ckpt, start_step

    # run.py does `from utils.build_model import build_model`, so patch before import.
    build_model_mod.build_model = patched_build_model

    run_error: Optional[BaseException] = None
    try:
        sys.argv = ["run.py"] + list(official_argv)
        import run as official_run  # noqa: WPS433

        official_run.main()
    except BaseException as exc:  # keep the original error, finalize partial shards
        run_error = exc
        raise
    finally:
        try:
            dumper.finalize()
        except Exception as exc:  # noqa: BLE001
            print(f"[extract_feats] finalize failed: {exc}")
            if run_error is None:
                raise
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    own, remaining = _parse_own_args(sys.argv[1:] if argv is None else argv)
    if own.selftest:
        return _selftest()
    return _run_official(own, remaining)


if __name__ == "__main__":
    sys.exit(main())
