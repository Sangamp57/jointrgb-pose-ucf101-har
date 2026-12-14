"""Sequential official UCF101 benchmark for the R(2+1)D-18 pilot: splits 1, 2, 3.

1. Split 1: reuse the finished run in <pilot-dir>/split_1 (resume it if it is not
   finished) and evaluate its best-validation checkpoint on testlist01.
2. Only if split 1 official test top-1 >= --gate-top1 (default 0.70): train
   splits 2 and 3 one after another with split 1's exact recipe (same
   train_pilot.py settings, only the manifests and output dir change), and
   evaluate each on its own test list.
3. Write <pilot-dir>/official_test/overall_metrics.{json,csv}: top-1/top-5 per
   split and the mean over the splits evaluated.

Rerunning the same command is always safe: finished training runs and
evaluations are reused, an interrupted one resumes, and a run dir holding a
different recipe is refused. One GPU job at a time: the whole command holds the
same lock file as the split-1 evaluation, and it refuses to start training or
evaluation while nvidia-smi shows another compute app.

Linux/WSL/Colab only (ucf101_official_eval.py imports fcntl):
    python ucf101_official_benchmark.py \
        --project-root /path/to/workspace \
        --pilot-dir /path/to/workspace/outputs/pilots/r2plus1d_18

The workspace must contain data/processed_32f_256/split_N/ and
config/official_splits/. Native Windows is not supported for this script.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch

import ucf101_official_eval as ev
from ucf101_official_eval import CheckpointError, SplitPaths, log, pilot

# Settings that define the training recipe; everything else (paths, workers, logging) may differ.
RECIPE_KEYS = ("head_epochs", "upper_epochs", "unfreeze_blocks", "lr_head", "lr_upper_head", "lr_backbone",
               "weight_decay", "batch_size", "clip_len", "target_fps", "val_clips", "flip_prob",
               "max_train_videos", "max_val_videos", "seed", "pretrained", "amp", "path_column",
               "label_column", "video_root", "adapter")


class RecipeMismatchError(RuntimeError):
    """A split's run dir was trained with settings other than split 1's."""


def recipe_from_run(run_dir) -> dict:
    """The full PilotConfig of a training run, from its latest.pt (falling back to best.pt)."""
    run_dir = Path(run_dir)
    for name in (pilot.CHECKPOINT_NAME, "best.pt"):
        if (run_dir / name).is_file():
            return dict(pilot.load_checkpoint(run_dir / name)["config"])
    raise CheckpointError(f"no training run at {run_dir} (no {pilot.CHECKPOINT_NAME} or best.pt)")


def config_for_split(recipe: dict, sp: SplitPaths) -> "pilot.PilotConfig":
    fields = {f.name for f in dataclasses.fields(pilot.PilotConfig)}
    cfg = {k: v for k, v in recipe.items() if k in fields}
    cfg.update(train_manifest=str(sp.train), val_manifest=str(sp.validation), output_dir=str(sp.run_dir),
               max_steps_this_run=0, unfreeze_blocks=tuple(cfg.get("unfreeze_blocks", ("layer4",))))
    return pilot.PilotConfig(**cfg)


def _norm(v):
    return list(v) if isinstance(v, (list, tuple)) else v


def check_recipe(saved: dict, recipe: dict, where) -> None:
    diffs = [k for k in RECIPE_KEYS if _norm(saved.get(k)) != _norm(recipe.get(k))]
    if diffs:
        detail = ", ".join(f"{k}: {saved.get(k)!r} vs split 1 {recipe.get(k)!r}" for k in diffs)
        raise RecipeMismatchError(f"{where} was trained with a different recipe ({detail}); move it aside first")


def _training_status(run_dir: Path) -> Optional[str]:
    path = run_dir / "summary.json"
    return json.loads(path.read_text()).get("status") if path.is_file() else None


def ensure_trained(sp: SplitPaths, recipe: dict, reader=None, model_factory=None,
                   gpu_check: Optional[Callable[[str], None]] = None) -> str:
    """'reused' if sp.run_dir already finished with this recipe, else train (or resume) it: 'trained'."""
    if (sp.run_dir / pilot.CHECKPOINT_NAME).is_file():
        check_recipe(recipe_from_run(sp.run_dir), recipe, sp.run_dir)
    if _training_status(sp.run_dir) == "completed":
        log.info("split %d: training already completed in %s; reusing it", sp.split, sp.run_dir)
        return "reused"
    cfg = config_for_split(recipe, sp)
    ev.verify_membership(sp, cfg.path_column, cfg.label_column)
    if gpu_check is not None:
        gpu_check(cfg.device)
    log.info("split %d: training in %s", sp.split, sp.run_dir)
    summary = pilot.run(cfg, reader=reader, model_factory=model_factory)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if summary["status"] != "completed":
        raise CheckpointError(f"split {sp.split} training ended as {summary['status']!r}")
    return "trained"


METRIC_KEYS = ("top1", "top5", "mean_class_top1", "loss", "videos")


def _write_overall(out_dir: Path, overall: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ev._write_json(out_dir / "overall_metrics.json", overall)
    tmp = out_dir / "overall_metrics.csv.tmp"
    with tmp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", *METRIC_KEYS, "best_epoch", "val_top1"])
        for s, m in overall["splits"].items():
            w.writerow([s, *(m[k] for k in METRIC_KEYS), m["best_epoch"], m["val_top1"]])
        if overall["mean"]:
            w.writerow(["mean", *(overall["mean"].get(k, "") for k in METRIC_KEYS), "", ""])
    os.replace(tmp, out_dir / "overall_metrics.csv")


def run_benchmark(project_root, pilot_dir=None, splits: Sequence[int] = (1, 2, 3), gate_top1: float = 0.70,
                  reader=None, model_factory=None, gpu_check: Optional[Callable[[str], None]] = ev.ensure_gpu_free,
                  batch_size: int = 0, num_workers: Optional[int] = None) -> dict:
    """Split 1 first; splits 2 and 3 only after split 1 passes the gate. Returns overall metrics."""
    paths = {s: SplitPaths.for_split(project_root, s, pilot_dir) for s in sorted({1, *splits})}
    recipe = recipe_from_run(paths[1].run_dir)
    out_dir = paths[1].eval_dir.parent
    overall = {"status": "running", "splits": {}, "mean": {}, "gate": None,
               "recipe": {k: _norm(recipe.get(k)) for k in RECIPE_KEYS}, "recipe_source": str(paths[1].run_dir)}
    for s, sp in paths.items():
        training = ensure_trained(sp, recipe, reader, model_factory, gpu_check)
        result = ev.evaluate_split(sp, reader=reader, model_factory=model_factory, gpu_check=gpu_check,
                                   batch_size=batch_size, num_workers=num_workers)
        if result["status"] != "completed":
            overall["status"] = f"split {s} evaluation {result['status']}"
            break
        overall["splits"][str(s)] = {**{k: result[k] for k in METRIC_KEYS}, "training": training,
                                     "evaluation": "reused" if result.get("reused") else "evaluated",
                                     "best_epoch": result["checkpoint"]["epoch"],
                                     "val_top1": result["checkpoint"]["val_top1"],
                                     "eval_dir": str(sp.eval_dir)}
        done = list(overall["splits"].values())
        overall["mean"] = {"splits": len(done), **{k: sum(m[k] for m in done) / len(done)
                                                   for k in ("top1", "top5", "mean_class_top1", "loss")}}
        if s == 1:
            passed = result["top1"] >= gate_top1
            overall["gate"] = {"split": 1, "min_top1": gate_top1, "top1": result["top1"], "passed": passed}
            if not passed:
                overall["status"] = "gated"
                log.info("split 1 test top1 %.4f < %.2f: not training splits 2 and 3", result["top1"], gate_top1)
                break
        _write_overall(out_dir, overall)
    else:
        overall["status"] = "completed"
    _write_overall(out_dir, overall)
    return overall


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=int, nargs="+", choices=(1, 2, 3), default=[1, 2, 3])
    p.add_argument("--gate-top1", type=float, default=0.70, help="split 1 test top-1 needed before splits 2-3")
    ev.add_common_args(p)
    a = p.parse_args(argv)
    ev.setup_logging()
    with ev.GpuLock(a.lock):
        overall = run_benchmark(a.project_root, a.pilot_dir, a.splits, a.gate_top1,
                                gpu_check=None if a.skip_gpu_check else ev.ensure_gpu_free,
                                batch_size=a.batch_size, num_workers=a.num_workers)
    print(json.dumps({k: overall[k] for k in ("status", "gate", "splits", "mean")}, indent=2, sort_keys=True))
    return 0 if overall["status"] in ("completed", "gated") else 1


if __name__ == "__main__":
    sys.exit(main())
