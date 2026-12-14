"""Official UCF101 test evaluation for a finished R(2+1)D-18 pilot run.

Takes the best-validation checkpoint (best.pt) of one split's training run and
scores the official test list with the same preprocessing the training script
used for validation: Kinetics-400 transform, --val-clips evenly spaced 16-frame
clips at 15 fps, logits averaged per video.

Before any GPU work it checks that the processed manifests match the official
lists: train + validation == trainlist0N, test == testlist0N, no video in two
manifests, one label per class. Training still refuses test rows; only this
evaluator reads test.csv.

Results go to <pilot-dir>/official_test/split_N/, never into the run dir:
test_predictions.csv (one row per video), test_metrics.json, eval.log.
An interrupted evaluation resumes from test_predictions.partial.jsonl; a finished
one is reused as long as the checkpoint and manifests are unchanged.

Linux/WSL/Colab only (this script imports fcntl):
    python ucf101_official_eval.py --split 1 \
        --project-root /path/to/workspace \
        --pilot-dir /path/to/workspace/outputs/pilots/r2plus1d_18

The workspace must contain data/processed_32f_256/split_N/ and
config/official_splits/. Native Windows does not provide fcntl.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import torch
from torch import nn

try:  # packaged script name
    import train_pilot as pilot
except ImportError:  # original Colab name
    import ucf101_r2plus1d_pilot as pilot

DEFAULT_PROJECT = Path.cwd()
DEFAULT_LOCK = Path(tempfile.gettempdir()) / "ucf101-r2plus1d-split1.lock"
TRANSFORM_NAME = "R2Plus1D_18_Weights.KINETICS400_V1.transforms"
log = logging.getLogger("ucf101_official_eval")


class MembershipError(ValueError):
    """Manifests disagree with the official split lists."""


class CheckpointError(RuntimeError):
    """The run or evaluation dir is not in a state we can evaluate from."""


class GpuBusyError(RuntimeError):
    """Another process holds the GPU lock or is using the GPU."""


# --- paths ---------------------------------------------------------------------------


@dataclass
class SplitPaths:
    split: int
    train: Path
    validation: Path
    test: Path
    trainlist: Path
    testlist: Path
    run_dir: Path
    eval_dir: Path

    @classmethod
    def for_split(cls, project_root, split: int, pilot_dir=None) -> "SplitPaths":
        root = Path(project_root)
        pdir = Path(pilot_dir) if pilot_dir else root / "outputs" / "pilots" / "r2plus1d_18"
        data = root / "data" / "processed_32f_256" / f"split_{split}"
        lists = root / "config" / "official_splits"
        return cls(split, data / "train.csv", data / "validation.csv", data / "test.csv",
                   lists / f"trainlist0{split}.txt", lists / f"testlist0{split}.txt",
                   pdir / f"split_{split}", pdir / "official_test" / f"split_{split}")


# --- official lists and membership ----------------------------------------------------

_UCF_NAME = re.compile(r"^v_(.+)_g\d+_c\d+$")


def video_key(path: str) -> str:
    """Case-insensitive file stem; the official lists mix HandstandPushups/HandStandPushups."""
    name = os.path.basename(path.strip().replace("\\", "/"))
    stem, ext = os.path.splitext(name)
    return (stem if ext.lower() in (".avi", ".mp4") else name).lower()


def _class_of(key: str) -> str:
    m = _UCF_NAME.match(key)
    return m.group(1) if m else key


def read_official_list(path) -> Dict[str, Optional[int]]:
    out: Dict[str, Optional[int]] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.strip().split()
        if parts:
            out[video_key(parts[0])] = int(parts[1]) if len(parts) > 1 else None
    return out


def _read_rows(path) -> List[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _manifest(path, path_column: str, label_column: str) -> Dict[str, str]:
    rows = _read_rows(path)
    if rows and (path_column not in rows[0] or label_column not in rows[0]):
        raise MembershipError(f"{path}: needs columns {path_column!r} and {label_column!r}")
    out: Dict[str, str] = {}
    for row in rows:
        key = video_key(row[path_column].strip())
        if key in out:
            raise MembershipError(f"{path}: {key} is listed twice")
        out[key] = row[label_column].strip()
    return out


def verify_membership(sp: SplitPaths, path_column: str, label_column: str) -> dict:
    """Raise MembershipError unless the manifests partition the official split exactly."""
    m = {name: _manifest(getattr(sp, name), path_column, label_column) for name in ("train", "validation", "test")}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = sorted(set(m[a]) & set(m[b]))
        if shared:
            raise MembershipError(f"{a} and {b} share {len(shared)} videos, e.g. {shared[:3]}")
    trainlist, testlist = read_official_list(sp.trainlist), read_official_list(sp.testlist)
    for got, want, name in ((set(m["train"]) | set(m["validation"]), set(trainlist), sp.trainlist.name),
                            (set(m["test"]), set(testlist), sp.testlist.name)):
        if got != want:
            missing, extra = sorted(want - got), sorted(got - want)
            raise MembershipError(f"manifests do not match {name}: {len(missing)} missing (e.g. {missing[:3]}), "
                                  f"{len(extra)} extra (e.g. {extra[:3]})")
    class_labels: Dict[str, set] = {}
    for rows in m.values():
        for key, lab in rows.items():
            class_labels.setdefault(_class_of(key), set()).add(lab)
    mixed = {c: sorted(labs) for c, labs in class_labels.items() if len(labs) > 1}
    if mixed:
        raise MembershipError(f"classes with more than one label across manifests: {dict(list(mixed.items())[:5])}")
    labels = [lab for labs in class_labels.values() for lab in labs]
    if len(labels) != len(set(labels)):
        raise MembershipError("one label is used by more than one class")
    trainval = {**m["train"], **m["validation"]}
    official = [(k, v) for k, v in trainlist.items() if v is not None]
    agree = sum(1 for k, v in official if trainval[k].lstrip("-").isdigit() and int(trainval[k]) + 1 == v)
    return {"ok": True, "split": sp.split,
            "counts": {"train": len(m["train"]), "validation": len(m["validation"]), "test": len(m["test"]),
                       "trainlist": len(trainlist), "testlist": len(testlist)},
            "classes": len(class_labels),
            # share of trainlist videos whose zero-based manifest label equals the official 1-based label - 1
            "official_label_agreement": agree / len(official) if official else None}


def load_test_records(path, path_column: str, label_column: str, video_root) -> List[pilot.VideoRecord]:
    """Reads test.csv for evaluation. Training's CsvManifestAdapter keeps refusing these rows."""
    records = []
    for row in _read_rows(path):
        split = (row.get("split") or "test").strip().lower()
        if split != "test":
            raise MembershipError(f"{path}: row {row[path_column]} has split={split}, expected test")
        p = row[path_column].strip()
        if video_root and not os.path.isabs(p):
            p = os.path.join(str(video_root), p)
        records.append(pilot.VideoRecord(p, row[label_column].strip()))
    return records


# --- best checkpoint ------------------------------------------------------------------


@dataclass
class BestCheckpoint:
    path: Path
    epoch: int
    val_top1: float
    config: dict
    label_index: Dict[str, int]
    state: dict


def select_best_checkpoint(run_dir) -> BestCheckpoint:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    if summary.get("status") != "completed":
        raise CheckpointError(f"{run_dir} is {summary.get('status')!r}, not completed; finish training first")
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    best_row = max(rows, key=lambda r: (r["val_top1"], -r["epoch"]))  # first max, like training's strict '>'
    ckpt = pilot.load_checkpoint(run_dir / "best.pt")
    if not summary.get("best_epoch") == ckpt["epoch"] == best_row["epoch"]:
        raise CheckpointError(f"best epoch disagrees: metrics.jsonl {best_row['epoch']}, "
                              f"summary.json {summary.get('best_epoch')}, best.pt {ckpt['epoch']}")
    return BestCheckpoint(run_dir / "best.pt", ckpt["epoch"], ckpt["val_top1"], ckpt["config"],
                          ckpt["label_index"], ckpt["model"])


# --- GPU lock and other compute apps ---------------------------------------------------


class GpuLock:
    """Exclusive flock on a file (compatible with `flock -n <path> cmd`); a lock directory counts as held."""

    def __init__(self, path=DEFAULT_LOCK) -> None:
        self.path = Path(path)
        self.fh = None

    def __enter__(self) -> "GpuLock":
        if self.path.is_dir():
            raise GpuBusyError(f"{self.path} is a directory (mkdir-style lock), so another GPU job holds it")
        fh = open(self.path, "a+")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.seek(0)
            holder = fh.read().strip()
            fh.close()
            raise GpuBusyError(f"GPU lock {self.path} is held by another process ({holder or 'unknown'})")
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()} since={time.strftime('%Y-%m-%dT%H:%M:%S')} cmd={' '.join(sys.argv)[:200]}\n")
        fh.flush()
        self.fh = fh
        return self

    def __exit__(self, *exc) -> None:
        fcntl.flock(self.fh, fcntl.LOCK_UN)
        self.fh.close()
        self.fh = None


def _nvidia_smi(cmd: Sequence[str]) -> str:
    return subprocess.run(list(cmd), capture_output=True, text=True, check=True, timeout=60).stdout


def other_gpu_users(run: Callable[[Sequence[str]], str] = _nvidia_smi, cuda_initialized: bool = False,
                    own_pids: Iterable[int] = (), memory_threshold_mib: int = 1024) -> List[dict]:
    """Compute apps from nvidia-smi other than ours. Colab often hides PIDs, so if this process has not
    touched CUDA yet, memory in use above the threshold also counts as another user."""
    mine = {os.getpid(), *own_pids}
    apps = []
    for line in run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                     "--format=csv,noheader"]).splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) not in mine:
            apps.append({"pid": int(parts[0]), "process": parts[1], "used": parts[2] if len(parts) > 2 else ""})
    if not apps and not cuda_initialized:
        used = [int(float(x)) for x in run(["nvidia-smi", "--query-gpu=memory.used",
                                           "--format=csv,noheader,nounits"]).split() if x.strip()]
        if used and max(used) > memory_threshold_mib:
            apps.append({"pid": None, "process": "unlisted GPU memory use", "used": f"{max(used)} MiB"})
    return apps


def ensure_gpu_free(device: str, run: Callable[[Sequence[str]], str] = _nvidia_smi) -> None:
    if not (device.startswith("cuda") or (device == "auto" and torch.cuda.is_available())):
        return
    try:
        others = other_gpu_users(run, cuda_initialized=torch.cuda.is_initialized())
    except (OSError, subprocess.SubprocessError) as exc:
        raise GpuBusyError(f"cannot check GPU users with nvidia-smi ({exc}); pass --skip-gpu-check to override")
    if others:
        desc = "; ".join(f"pid {a['pid']} {a['process']} {a['used']}" for a in others)
        raise GpuBusyError(f"GPU already in use: {desc}")


# --- scoring --------------------------------------------------------------------------


@torch.no_grad()
def score_batches(model: nn.Module, dataset, indices: Iterable[int], device: torch.device, amp: bool,
                  batch_size: int, num_workers: int = 0):
    """Yields one list of per-video rows per batch. Logits are averaged over clips, as in training's evaluate()."""
    model.eval()
    kw = {"num_workers": num_workers, "pin_memory": device.type == "cuda"}
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=list(indices), **kw)
    for clips, labels, idx in loader:
        b, k = clips.shape[:2]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(clips.to(device, non_blocking=True).flatten(0, 1))
        logits = logits.float().view(b, k, -1).mean(dim=1).cpu()
        losses = nn.functional.cross_entropy(logits, labels, reduction="none")
        probs = logits.softmax(dim=1)
        top_p, top_i = probs.topk(min(5, probs.shape[1]), dim=1)
        yield [{"index": int(idx[j]), "label_index": int(labels[j]), "pred_index": int(top_i[j, 0]),
                "top5_index": top_i[j].tolist(), "top5_prob": [round(p, 6) for p in top_p[j].tolist()],
                "pred_prob": float(top_p[j, 0]), "true_prob": float(probs[j, labels[j]]),
                "loss": float(losses[j]), "clips": k} for j in range(b)]


def score_videos(model, dataset, indices, device, amp, batch_size, num_workers=0):
    for batch in score_batches(model, dataset, indices, device, amp, batch_size, num_workers):
        yield from batch


def summarize(rows: Sequence[dict], num_classes: int) -> dict:
    n = len(rows)
    per_class: Dict[int, List[int]] = {}
    for r in rows:
        per_class.setdefault(r["label_index"], []).append(int(r["pred_index"] == r["label_index"]))
    return {"videos": n,
            "top1": sum(r["pred_index"] == r["label_index"] for r in rows) / max(n, 1),
            "top5": sum(r["label_index"] in r["top5_index"] for r in rows) / max(n, 1),
            "loss": sum(r["loss"] for r in rows) / max(n, 1),
            "mean_class_top1": sum(sum(v) / len(v) for v in per_class.values()) / max(len(per_class), 1),
            "classes_in_test": len(per_class), "num_classes": num_classes}


# --- one split, resumable ------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)


def _same_file(a, b) -> bool:
    return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()


def _check_run_matches_split(sp: SplitPaths, best: BestCheckpoint) -> None:
    cfg = best.config
    for key, want in (("train_manifest", sp.train), ("val_manifest", sp.validation)):
        if not _same_file(cfg[key], want):
            raise CheckpointError(f"{sp.run_dir} was trained with {key}={cfg[key]}, expected {want}")
    latest = sp.run_dir / pilot.CHECKPOINT_NAME
    saved = pilot.load_checkpoint(latest).get("fingerprint") if latest.is_file() else None
    if saved:
        adapter = pilot.CsvManifestAdapter(cfg["path_column"], cfg["label_column"], cfg.get("video_root"))
        train = pilot._subset(adapter.load(sp.train), cfg.get("max_train_videos", 0), cfg["seed"])
        val = pilot._subset(adapter.load(sp.validation), cfg.get("max_val_videos", 0), cfg["seed"] + 1)
        if (pilot._digest(train), pilot._digest(val)) != (saved["train_digest"], saved["val_digest"]):
            raise CheckpointError(f"train/validation manifest contents changed since {sp.run_dir} was trained")
        if saved["label_index"] != best.label_index:
            raise CheckpointError("best.pt and latest.pt label indexes differ")


def _read_partial(path: Path) -> Dict[int, dict]:
    done: Dict[int, dict] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # torn last line from a disconnect
                continue
            done[row["index"]] = row
    return done


def _write_predictions(path: Path, rows, records, classes: Dict[int, str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video_id", "class_name", "video_path", "label", "pred", "correct_top1", "correct_top5",
                    "top5", "top5_prob", "pred_prob", "true_prob", "loss", "clips"])
        for r in rows:
            video = Path(records[r["index"]].path)
            w.writerow([video.stem, video.parent.name or _class_of(video.stem), str(video),
                        classes[r["label_index"]], classes[r["pred_index"]],
                        int(r["pred_index"] == r["label_index"]), int(r["label_index"] in r["top5_index"]),
                        " ".join(classes[i] for i in r["top5_index"]), " ".join(map(str, r["top5_prob"])),
                        f"{r['pred_prob']:.6f}", f"{r['true_prob']:.6f}", f"{r['loss']:.6f}", r["clips"]])
    os.replace(tmp, path)


def evaluate_split(sp: SplitPaths, reader=None, model_factory=None, gpu_check: Optional[Callable[[str], None]] = None,
                   batch_size: int = 0, num_workers: Optional[int] = None, max_batches: int = 0,
                   device: Optional[str] = None) -> dict:
    """Evaluate best.pt of sp.run_dir on the official test list; resume or reuse sp.eval_dir."""
    best = select_best_checkpoint(sp.run_dir)
    cfg = best.config
    _check_run_matches_split(sp, best)
    membership = verify_membership(sp, cfg["path_column"], cfg["label_column"])
    records = load_test_records(sp.test, cfg["path_column"], cfg["label_column"], cfg.get("video_root"))
    unknown = sorted({r.label for r in records} - set(best.label_index))
    if unknown:
        raise MembershipError(f"test labels unseen in training: {unknown[:10]}")

    fingerprint = {"split": sp.split, "checkpoint": str(best.path), "checkpoint_sha256": _sha256(best.path),
                   "epoch": best.epoch, "val_top1": best.val_top1, "test_digest": pilot._digest(records),
                   "label_index": best.label_index, "val_clips": cfg["val_clips"], "clip_len": cfg["clip_len"],
                   "target_fps": cfg["target_fps"], "transform": TRANSFORM_NAME}
    out = sp.eval_dir
    fp_path, partial_path, metrics_path = out / "eval_fingerprint.json", out / "test_predictions.partial.jsonl", \
        out / "test_metrics.json"
    if fp_path.is_file():
        saved = json.loads(fp_path.read_text())
        if saved != fingerprint:
            diff = sorted(k for k in fingerprint if saved.get(k) != fingerprint[k])
            raise CheckpointError(f"{out} holds an evaluation with different {diff}; move it aside first")
        if metrics_path.is_file():
            return {**json.loads(metrics_path.read_text()), "reused": True}
    elif out.exists() and any(out.iterdir()):
        raise CheckpointError(f"{out} is non-empty and has no eval_fingerprint.json; pick another --pilot-dir")
    if gpu_check is not None:
        gpu_check(device or cfg["device"])
    out.mkdir(parents=True, exist_ok=True)
    _write_json(fp_path, fingerprint)
    handler = logging.FileHandler(out / "eval.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    try:
        return _run_eval(sp, best, records, membership, partial_path, metrics_path, reader, model_factory,
                         batch_size or cfg["val_batch_size"], cfg["num_workers"] if num_workers is None else num_workers,
                         max_batches, device or cfg["device"])
    finally:
        log.removeHandler(handler)
        handler.close()


def _run_eval(sp, best, records, membership, partial_path, metrics_path, reader, model_factory,
              batch_size, num_workers, max_batches, device_name) -> dict:
    cfg = best.config
    done = _read_partial(partial_path)
    todo = [i for i in range(len(records)) if i not in done]
    log.info("split %d: best.pt epoch %d (val top1 %.4f); %d test videos, %d already scored, %d clips each",
             sp.split, best.epoch, best.val_top1, len(records), len(done), cfg["val_clips"])
    device = pilot._resolve_device(device_name)
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    if todo:
        factory = model_factory or (lambda n: pilot.build_model(n, pretrained=False))
        model = factory(len(best.label_index))
        model.load_state_dict(best.state)
        model.to(device)
        ds = pilot.VideoClipDataset(records, best.label_index, reader or pilot.PyAVReader(),
                                    pilot.pretrained_transform(), train=False, num_clips=cfg["val_clips"],
                                    clip_len=cfg["clip_len"], target_fps=cfg["target_fps"])
        t0 = time.monotonic()
        with partial_path.open("a") as fh:
            for n, batch in enumerate(score_batches(model, ds, todo, device, amp, batch_size, num_workers), 1):
                for row in batch:
                    fh.write(json.dumps(row) + "\n")
                    done[row["index"]] = row
                fh.flush()
                os.fsync(fh.fileno())
                if n % 50 == 0:
                    log.info("split %d: %d/%d videos, %.2fs/batch", sp.split, len(done), len(records),
                             (time.monotonic() - t0) / n)
                if max_batches and n >= max_batches and len(done) < len(records):
                    log.info("split %d: paused at %d/%d videos; rerun to resume", sp.split, len(done), len(records))
                    return {"status": "paused", "split": sp.split, "videos_done": len(done)}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rows = [done[i] for i in range(len(records))]
    classes = {i: lab for lab, i in best.label_index.items()}
    _write_predictions(sp.eval_dir / "test_predictions.csv", rows, records, classes)
    metrics = {**summarize(rows, len(best.label_index)), "status": "completed", "split": sp.split,
               "checkpoint": {"path": str(best.path), "epoch": best.epoch, "val_top1": best.val_top1},
               "val_clips": cfg["val_clips"], "clip_len": cfg["clip_len"], "target_fps": cfg["target_fps"],
               "transform": TRANSFORM_NAME, "membership": membership, "test_manifest": str(sp.test),
               "run_dir": str(sp.run_dir), "reused": False}
    _write_json(metrics_path, metrics)
    partial_path.unlink()
    log.info("split %d: test video top1 %.4f top5 %.4f (%d videos)", sp.split, metrics["top1"],
             metrics["top5"], metrics["videos"])
    return metrics


# --- command line -----------------------------------------------------------------------


def setup_logging() -> None:
    if not any(isinstance(h, logging.StreamHandler) and h.stream is sys.stdout for h in log.handlers):
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)
    log.setLevel(logging.INFO)
    log.propagate = False


def add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--project-root", default=str(DEFAULT_PROJECT))
    p.add_argument("--pilot-dir", default=None, help="default: <project-root>/outputs/pilots/r2plus1d_18")
    p.add_argument("--lock", default=str(DEFAULT_LOCK), help="GPU lock shared with the split 1 training run")
    p.add_argument("--batch-size", type=int, default=0, help="videos per eval batch; default: run's --val-batch-size")
    p.add_argument("--num-workers", type=int, default=None, help="default: run's --num-workers")
    p.add_argument("--skip-gpu-check", action="store_true", help="do not refuse when other GPU users are seen")


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", type=int, choices=(1, 2, 3), required=True)
    add_common_args(p)
    a = p.parse_args(argv)
    setup_logging()
    sp = SplitPaths.for_split(a.project_root, a.split, a.pilot_dir)
    check = None if a.skip_gpu_check else ensure_gpu_free
    with GpuLock(a.lock):
        result = evaluate_split(sp, gpu_check=check, batch_size=a.batch_size, num_workers=a.num_workers)
    print(json.dumps({k: v for k, v in result.items() if k != "membership"}, indent=2, sort_keys=True))
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
