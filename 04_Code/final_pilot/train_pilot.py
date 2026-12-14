"""UCF101 RGB validation pilot: Kinetics-400 pretrained R(2+1)D-18 fine-tuning.

Standalone script for one Colab T4. Trains the classifier head first, then
optionally unfreezes the upper residual block(s). Data comes from explicit
train and validation manifests (one row per video: path + label); the official
UCF101 test split is never read. Validation is video-level: logits from several
evenly spaced 16-frame clips (~15 fps) per video are averaged.

All outputs (checkpoints, metrics, logs) go to a required --output-dir that must
not already hold another run. A run resumes from <output-dir>/latest.pt,
including mid-epoch, so a disconnected Colab session can simply rerun the same
command.

Example (from 04_Code/final_pilot, processed split CSVs with zero-based integer labels):
    pip install -r ../JointRGB-Pose/requirements.txt
    python train_pilot.py \
        --train-manifest /path/to/processed_32f_256/split_1/train.csv \
        --val-manifest /path/to/processed_32f_256/split_1/validation.csv \
        --path-column source_path --label-column label \
        --video-root /path/to/UCF-101 \
        --output-dir /path/to/new_run/split_1 \
        --head-epochs 2 --upper-epochs 2

The script was originally run on a Colab T4. It expects a CUDA device for
practical training; CPU execution is possible but far too slow.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import logging
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union

import torch
from torch import nn

PathLike = Union[str, "os.PathLike[str]"]


# --- manifests -------------------------------------------------------------


@dataclass(frozen=True)
class VideoRecord:
    path: str
    label: str


class ManifestAdapter(Protocol):
    """Turns a manifest source into VideoRecords. Implement this for other formats."""

    def load(self, source: PathLike) -> List[VideoRecord]: ...


class CsvManifestAdapter:
    """CSV/TSV manifest with a header row. Relative paths are joined to video_root.

    Other columns are ignored. If a 'split' column exists, rows marked 'test' are refused.
    """

    def __init__(
        self,
        path_column: str = "video_path",
        label_column: str = "label",
        video_root: Optional[PathLike] = None,
    ) -> None:
        self.path_column = path_column
        self.label_column = label_column
        self.video_root = None if video_root is None else str(video_root)

    def load(self, source: PathLike) -> List[VideoRecord]:
        source = Path(source)
        with source.open(newline="") as fh:
            sample = fh.read(4096)
            fh.seek(0)
            delimiter = "\t" if source.suffix.lower() == ".tsv" or ("\t" in sample and "," not in sample) else ","
            reader = csv.DictReader(fh, delimiter=delimiter)
            fields = reader.fieldnames or []
            for col in (self.path_column, self.label_column):
                if col not in fields:
                    raise ValueError(f"{source}: missing column {col!r} (found {fields})")
            records = []
            for row in reader:
                path = row[self.path_column].strip()
                label = row[self.label_column].strip()
                if not path:
                    continue
                if (row.get("split") or "").strip().lower() == "test":
                    raise ValueError(f"{source}: row for {path} has split=test; the official test split is not used")
                if self.video_root and not os.path.isabs(path):
                    path = os.path.join(self.video_root, path)
                records.append(VideoRecord(path, label))
        return records


def load_adapter(spec: str, **kwargs) -> ManifestAdapter:
    """Build an adapter from 'module:factory'; kwargs go to the factory."""
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"adapter spec must look like 'module:factory', got {spec!r}")
    factory = getattr(importlib.import_module(module_name), attr)
    return factory(**kwargs)


def build_label_index(records: Sequence[VideoRecord]) -> Dict[str, int]:
    labels = {r.label for r in records}
    if all(lab.lstrip("-").isdigit() for lab in labels):
        ordered = sorted(labels, key=int)
    else:
        ordered = sorted(labels)
    return {lab: i for i, lab in enumerate(ordered)}


def validate_split(
    train: Sequence[VideoRecord], val: Sequence[VideoRecord], label_index: Dict[str, int]
) -> None:
    if not train or not val:
        raise ValueError("train and validation manifests must both be non-empty")
    overlap = {os.path.normpath(r.path) for r in train} & {os.path.normpath(r.path) for r in val}
    if overlap:
        raise ValueError(f"train/val overlap in {len(overlap)} videos, e.g. {sorted(overlap)[:3]}")
    unseen = sorted({r.label for r in val} - set(label_index))
    if unseen:
        raise ValueError(f"validation labels missing from train: {unseen[:10]}")


# --- frame sampling ----------------------------------------------------------

CLIP_LEN = 16
TARGET_FPS = 15.0


def _offsets(src_fps: float, clip_len: int, target_fps: float) -> List[int]:
    step = float(src_fps) / float(target_fps)
    return [int(i * step + 1e-6) for i in range(clip_len)]


def _max_start(num_frames: int, src_fps: float, clip_len: int, target_fps: float) -> int:
    return max(0, num_frames - 1 - _offsets(src_fps, clip_len, target_fps)[-1])


def clip_indices(
    num_frames: int, src_fps: float, start: int, clip_len: int = CLIP_LEN, target_fps: float = TARGET_FPS
) -> List[int]:
    """Source-frame indices of one clip resampled to target_fps, clamped to the last frame."""
    if num_frames < 1:
        raise ValueError("video has no frames")
    last = num_frames - 1
    return [min(start + off, last) for off in _offsets(src_fps, clip_len, target_fps)]


def eval_clip_starts(
    num_frames: int, src_fps: float, num_clips: int, clip_len: int = CLIP_LEN, target_fps: float = TARGET_FPS
) -> List[int]:
    """Evenly spaced clip starts covering the video; one clip is centred."""
    hi = _max_start(num_frames, src_fps, clip_len, target_fps)
    if num_clips == 1:
        return [hi // 2]
    return [round(k * hi / (num_clips - 1)) for k in range(num_clips)]


def random_clip_start(
    num_frames: int, src_fps: float, rng, clip_len: int = CLIP_LEN, target_fps: float = TARGET_FPS
) -> int:
    return rng.randint(0, _max_start(num_frames, src_fps, clip_len, target_fps))


# --- model stages ------------------------------------------------------------

HEAD_PREFIXES = ("fc.",)


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    model = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def stage_for_epoch(epoch: int, head_epochs: int) -> str:
    return "head" if epoch < head_epochs else "upper"


def _trainable_prefixes(stage: str, unfreeze_blocks: Sequence[str]) -> Tuple[str, ...]:
    if stage == "head":
        return HEAD_PREFIXES
    if stage == "upper":
        return HEAD_PREFIXES + tuple(f"{b}." for b in unfreeze_blocks)
    raise ValueError(f"unknown stage {stage!r}")


def configure_stage(model: nn.Module, stage: str, unfreeze_blocks: Sequence[str] = ("layer4",)) -> None:
    prefixes = _trainable_prefixes(stage, unfreeze_blocks)
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(prefixes)


def set_train_mode(model: nn.Module) -> None:
    """model.train(), but BatchNorm layers whose params are frozen keep running stats fixed."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in module.parameters(recurse=False)):
                module.eval()


def make_optimizer(
    model: nn.Module, lr_head: float, lr_backbone: float, weight_decay: float, momentum: float = 0.9
) -> torch.optim.Optimizer:
    head, backbone = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (head if name.startswith(HEAD_PREFIXES) else backbone).append(param)
    groups = [{"params": head, "lr": lr_head}]
    if backbone:
        groups.append({"params": backbone, "lr": lr_backbone})
    return torch.optim.SGD(groups, momentum=momentum, weight_decay=weight_decay)


# --- decoding and datasets ---------------------------------------------------

VideoReader = Callable[[str], Tuple[torch.Tensor, float]]  # -> uint8 (T, H, W, C), fps


class PyAVReader:
    """Decodes every frame of a video with PyAV (pip install av)."""

    def __init__(self, default_fps: float = 25.0) -> None:
        self.default_fps = default_fps

    def __call__(self, path: str) -> Tuple[torch.Tensor, float]:
        import av
        import numpy as np

        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            rate = stream.average_rate or stream.guessed_rate
            fps = float(rate) if rate else self.default_fps
            frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
        if not frames:
            raise RuntimeError("no decodable frames")
        return torch.from_numpy(np.stack(frames)), fps


def pretrained_transform():
    """The Kinetics-400 preset for these weights: resize 128x171, crop 112, normalise, (T,C,H,W)->(C,T,H,W)."""
    from torchvision.models.video import R2Plus1D_18_Weights

    return R2Plus1D_18_Weights.KINETICS400_V1.transforms()


class VideoClipDataset(torch.utils.data.Dataset):
    """Train: one random clip per video. Eval: num_clips evenly spaced clips, stacked."""

    def __init__(
        self,
        records: Sequence[VideoRecord],
        label_index: Dict[str, int],
        reader: VideoReader,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]],
        train: bool,
        num_clips: int = 5,
        clip_len: int = CLIP_LEN,
        target_fps: float = TARGET_FPS,
        flip_prob: float = 0.5,
    ) -> None:
        self.records = list(records)
        self.label_index = label_index
        self.reader = reader
        self.transform = transform
        self.train = train
        self.num_clips = num_clips
        self.clip_len = clip_len
        self.target_fps = target_fps
        self.flip_prob = flip_prob

    def __len__(self) -> int:
        return len(self.records)

    def _clip(self, frames: torch.Tensor, fps: float, start: int) -> torch.Tensor:
        idx = clip_indices(frames.shape[0], fps, start, self.clip_len, self.target_fps)
        clip = frames[idx].permute(0, 3, 1, 2)  # (T, C, H, W)
        if self.train and self.flip_prob > 0 and random.random() < self.flip_prob:
            clip = clip.flip(-1)
        return self.transform(clip) if self.transform is not None else clip

    def __getitem__(self, i: int):
        rec = self.records[i]
        try:
            frames, fps = self.reader(rec.path)
        except Exception as exc:
            raise RuntimeError(f"failed to decode {rec.path}: {exc}") from exc
        n = frames.shape[0]
        if self.train:
            out = self._clip(frames, fps, random_clip_start(n, fps, random, self.clip_len, self.target_fps))
        else:
            starts = eval_clip_starts(n, fps, self.num_clips, self.clip_len, self.target_fps)
            out = torch.stack([self._clip(frames, fps, s) for s in starts])
        return out, self.label_index[rec.label], i


# --- resume plumbing ---------------------------------------------------------

CHECKPOINT_NAME = "latest.pt"


class UnsafeOutputDirError(RuntimeError):
    """Raised instead of writing into a directory that could hold someone else's results."""


def epoch_order(n: int, seed: int, epoch: int) -> List[int]:
    g = torch.Generator().manual_seed(seed * 100_003 + epoch)
    return torch.randperm(n, generator=g).tolist()


class ResumeSampler(torch.utils.data.Sampler):
    """Yields order[start:], so a resumed epoch continues where it stopped."""

    def __init__(self, order: Sequence[int], start: int = 0) -> None:
        self.order = list(order)
        self.start = start

    def __iter__(self):
        return iter(self.order[self.start :])

    def __len__(self) -> int:
        return max(0, len(self.order) - self.start)


def save_checkpoint(path: PathLike, state: dict) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: PathLike, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def prepare_output_dir(output_dir: PathLike, forbidden_roots: Sequence[PathLike]) -> Optional[Path]:
    """Create the run dir. Returns the checkpoint to resume from, or None for a fresh run."""
    out = Path(output_dir).expanduser().resolve()
    for root in forbidden_roots:
        root = Path(root).expanduser().resolve()
        if _is_within(out, root):
            raise UnsafeOutputDirError(f"output dir {out} must be separate from input data at {root}")
    ckpt = out / CHECKPOINT_NAME
    if ckpt.is_file():
        return ckpt
    if out.exists() and any(out.iterdir()):
        raise UnsafeOutputDirError(f"{out} is non-empty and has no {CHECKPOINT_NAME}; pick a new --output-dir")
    out.mkdir(parents=True, exist_ok=True)
    return None


# --- video-level evaluation --------------------------------------------------


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device, amp: bool) -> dict:
    """Average logits over each video's clips; report video-level top-1/top-5 and loss."""
    model.eval()
    loss_sum, top1, top5, videos = 0.0, 0, 0, 0
    predictions = []
    for clips, labels, indices in loader:
        b, k = clips.shape[:2]
        clips = clips.to(device, non_blocking=True).flatten(0, 1)
        labels = labels.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(clips)
        logits = logits.float().view(b, k, -1).mean(dim=1)
        loss_sum += float(nn.functional.cross_entropy(logits, labels, reduction="sum"))
        topk = logits.topk(min(5, logits.shape[1]), dim=1).indices
        top1 += int((topk[:, 0] == labels).sum())
        top5 += int((topk == labels[:, None]).any(dim=1).sum())
        videos += b
        for i, lab, pred in zip(indices.tolist(), labels.tolist(), topk[:, 0].tolist()):
            predictions.append({"index": i, "label": lab, "pred": pred})
    return {
        "videos": videos,
        "loss": loss_sum / max(videos, 1),
        "top1": top1 / max(videos, 1),
        "top5": top5 / max(videos, 1),
        "predictions": predictions,
    }


# --- training run --------------------------------------------------------------


@dataclass
class PilotConfig:
    train_manifest: str
    val_manifest: str
    output_dir: str
    video_root: Optional[str] = None
    path_column: str = "video_path"
    label_column: str = "label"
    adapter: Optional[str] = None  # "module:factory"; gets path_column, label_column, video_root
    head_epochs: int = 3
    upper_epochs: int = 0  # 0 = head only
    unfreeze_blocks: Tuple[str, ...] = ("layer4",)
    lr_head: float = 0.01
    lr_upper_head: float = 0.001
    lr_backbone: float = 0.001
    weight_decay: float = 1e-4
    batch_size: int = 16
    val_batch_size: int = 4
    num_workers: int = 2
    clip_len: int = CLIP_LEN
    target_fps: float = TARGET_FPS
    val_clips: int = 5
    flip_prob: float = 0.5
    max_train_videos: int = 0  # 0 = all; else a seeded subset
    max_val_videos: int = 0
    checkpoint_every_steps: int = 100
    checkpoint_every_minutes: float = 10.0
    max_steps_this_run: int = 0  # 0 = no limit; else pause after this many steps (time-boxing)
    log_every_steps: int = 20
    seed: int = 0
    pretrained: bool = True
    amp: bool = True
    device: str = "auto"


# Settings that a resumed run must share with the checkpoint.
RESUME_KEYS = ("clip_len", "target_fps", "batch_size", "seed", "unfreeze_blocks", "head_epochs",
               "max_train_videos", "max_val_videos", "val_clips")


def _subset(records: List[VideoRecord], limit: int, seed: int) -> List[VideoRecord]:
    if not limit or limit >= len(records):
        return records
    keep = sorted(epoch_order(len(records), seed, epoch=-1)[:limit])
    return [records[i] for i in keep]


def _digest(records: Sequence[VideoRecord]) -> str:
    h = hashlib.sha1()
    for r in records:
        h.update(f"{r.path}\t{r.label}\n".encode())
    return h.hexdigest()


def _fingerprint(cfg: PilotConfig, label_index, train, val) -> dict:
    fp = {k: getattr(cfg, k) for k in RESUME_KEYS}
    fp["unfreeze_blocks"] = list(fp["unfreeze_blocks"])
    fp.update(label_index=label_index, train_digest=_digest(train), val_digest=_digest(val))
    return fp


def _check_fingerprint(saved: dict, current: dict) -> None:
    diffs = [k for k in current if saved.get(k) != current[k]]
    if diffs:
        raise ValueError(f"checkpoint was made with different settings: {diffs}; use a new --output-dir")


def _logger(path: Path) -> logging.Logger:
    log = logging.getLogger("ucf101_pilot")
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, path)


def _write_lines(path: Path, lines: Sequence[str]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in lines))
    os.replace(tmp, path)


def _write_predictions(path: Path, predictions, val, classes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video_path", "label", "pred", "correct"])
        for p in sorted(predictions, key=lambda p: p["index"]):
            label, pred = classes[p["label"]], classes[p["pred"]]
            writer.writerow([val[p["index"]].path, label, pred, int(label == pred)])
    os.replace(tmp, path)


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run(
    cfg: PilotConfig,
    reader: Optional[VideoReader] = None,
    adapter: Optional[ManifestAdapter] = None,
    model_factory: Optional[Callable[[int], nn.Module]] = None,
) -> dict:
    """Train/validate per cfg; resumes from <output_dir>/latest.pt. Returns the run summary."""
    resume_path = prepare_output_dir(cfg.output_dir, [cfg.video_root] if cfg.video_root else [])
    out = Path(cfg.output_dir).expanduser().resolve()
    log = _logger(out / "train.log")

    if adapter is None:
        kw = dict(path_column=cfg.path_column, label_column=cfg.label_column, video_root=cfg.video_root)
        adapter = load_adapter(cfg.adapter, **kw) if cfg.adapter else CsvManifestAdapter(**kw)
    train = _subset(adapter.load(cfg.train_manifest), cfg.max_train_videos, cfg.seed)
    val = _subset(adapter.load(cfg.val_manifest), cfg.max_val_videos, cfg.seed + 1)
    label_index = build_label_index(train)
    validate_split(train, val, label_index)
    classes = {i: lab for lab, i in label_index.items()}
    _write_json(out / "class_index.json", label_index)
    fingerprint = _fingerprint(cfg, label_index, train, val)

    device = _resolve_device(cfg.device)
    amp = cfg.amp and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    model = (model_factory or (lambda n: build_model(n, pretrained=cfg.pretrained)))(len(label_index)).to(device)

    st = {"epoch": 0, "batch_in_epoch": 0, "global_step": 0, "best_top1": -1.0, "best_epoch": None,
          "history": [], "epoch_loss_sum": 0.0, "epoch_correct": 0, "epoch_seen": 0}
    ckpt = None
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path)
        _check_fingerprint(ckpt["fingerprint"], fingerprint)
        model.load_state_dict(ckpt["model"])
        st.update(ckpt["state"])
        log.info("resumed from %s at epoch %d batch %d (step %d)", resume_path, st["epoch"] + 1,
                 st["batch_in_epoch"], st["global_step"])
    else:
        log.info("fresh run: %d train / %d val videos, %d classes, device=%s amp=%s",
                 len(train), len(val), len(label_index), device, amp)
    log.info("config %s", json.dumps(asdict(cfg), sort_keys=True))

    transform = pretrained_transform()
    common = dict(reader=reader or PyAVReader(), transform=transform, clip_len=cfg.clip_len, target_fps=cfg.target_fps)
    train_ds = VideoClipDataset(train, label_index, train=True, flip_prob=cfg.flip_prob, **common)
    val_ds = VideoClipDataset(val, label_index, train=False, num_clips=cfg.val_clips, **common)
    loader_kw = dict(num_workers=cfg.num_workers, pin_memory=device.type == "cuda")
    if cfg.num_workers > 0:
        loader_kw["prefetch_factor"] = 2
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=cfg.val_batch_size, shuffle=False, **loader_kw)

    total_epochs = cfg.head_epochs + cfg.upper_epochs
    stage, optimizer, scaler = None, None, None
    steps_this_run = 0
    last_save = time.monotonic()

    def save(status: str) -> None:
        nonlocal last_save
        save_checkpoint(out / CHECKPOINT_NAME, {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer else None,
            "scaler": scaler.state_dict() if scaler else None,
            "stage": stage, "state": dict(st), "fingerprint": fingerprint,
            "config": asdict(cfg), "status": status,
        })
        last_save = time.monotonic()

    def summary(status: str) -> dict:
        s = {"status": status, "global_step": st["global_step"], "epochs_done": st["epoch"],
             "total_epochs": total_epochs, "best_val_top1": st["best_top1"] if st["best_epoch"] else None,
             "best_epoch": st["best_epoch"], "history": st["history"], "output_dir": str(out)}
        _write_json(out / "summary.json", s)
        return s

    while st["epoch"] < total_epochs:
        epoch = st["epoch"]
        epoch_stage = stage_for_epoch(epoch, cfg.head_epochs)
        if epoch_stage != stage:
            stage = epoch_stage
            configure_stage(model, stage, cfg.unfreeze_blocks)
            lr_head = cfg.lr_head if stage == "head" else cfg.lr_upper_head
            optimizer = make_optimizer(model, lr_head, cfg.lr_backbone, cfg.weight_decay)
            scaler = torch.amp.GradScaler(device.type, enabled=amp)
            if ckpt is not None and ckpt.get("stage") == stage and ckpt.get("optimizer"):
                optimizer.load_state_dict(ckpt["optimizer"])
                if ckpt.get("scaler"):
                    scaler.load_state_dict(ckpt["scaler"])
            ckpt = None
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            log.info("epoch %d: stage=%s trainable_params=%d", epoch + 1, stage, trainable)

        order = epoch_order(len(train_ds), cfg.seed, epoch)
        sampler = ResumeSampler(order, start=st["batch_in_epoch"] * cfg.batch_size)
        loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, **loader_kw)
        set_train_mode(model)
        t0 = time.monotonic()
        for clips, labels, _ in loader:
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(clips)
                loss = nn.functional.cross_entropy(logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            st["batch_in_epoch"] += 1
            st["global_step"] += 1
            steps_this_run += 1
            st["epoch_loss_sum"] += float(loss.detach()) * labels.shape[0]
            st["epoch_correct"] += int((logits.argmax(1) == labels).sum())
            st["epoch_seen"] += labels.shape[0]
            if st["global_step"] % cfg.log_every_steps == 0:
                log.info("epoch %d step %d (batch %d) loss %.4f train_acc %.4f %.2fs/batch", epoch + 1,
                         st["global_step"], st["batch_in_epoch"], st["epoch_loss_sum"] / st["epoch_seen"],
                         st["epoch_correct"] / st["epoch_seen"], (time.monotonic() - t0) / steps_this_run)
            if cfg.max_steps_this_run and steps_this_run >= cfg.max_steps_this_run:
                save("paused")
                log.info("paused after %d steps this run (step %d); rerun the same command to resume",
                         steps_this_run, st["global_step"])
                return summary("paused")
            due_steps = cfg.checkpoint_every_steps and st["global_step"] % cfg.checkpoint_every_steps == 0
            elapsed = time.monotonic() - last_save
            due_time = cfg.checkpoint_every_minutes and elapsed >= cfg.checkpoint_every_minutes * 60
            if due_steps or due_time:
                save("running")

        result = evaluate(model, val_loader, device, amp)
        seen = max(st["epoch_seen"], 1)
        row = {"epoch": epoch + 1, "stage": stage, "global_step": st["global_step"],
               "train_loss": st["epoch_loss_sum"] / seen, "train_clip_acc": st["epoch_correct"] / seen,
               "val_loss": result["loss"], "val_top1": result["top1"], "val_top5": result["top5"],
               "val_videos": result["videos"], "val_clips_per_video": cfg.val_clips}
        _write_predictions(out / f"val_predictions_epoch{epoch + 1:03d}.csv", result["predictions"], val, classes)
        if result["top1"] > st["best_top1"]:
            st["best_top1"], st["best_epoch"] = result["top1"], epoch + 1
            save_checkpoint(out / "best.pt", {"model": model.state_dict(), "label_index": label_index,
                                              "epoch": epoch + 1, "val_top1": result["top1"], "config": asdict(cfg)})
        st["history"] = st["history"] + [row]
        st.update(epoch=epoch + 1, batch_in_epoch=0, epoch_loss_sum=0.0, epoch_correct=0, epoch_seen=0)
        _write_lines(out / "metrics.jsonl", [json.dumps(r, sort_keys=True) for r in st["history"]])
        save("running")
        log.info("epoch %d done: val video top1 %.4f top5 %.4f loss %.4f (best %.4f @ epoch %s)", epoch + 1,
                 result["top1"], result["top5"], result["loss"], st["best_top1"], st["best_epoch"])

    if stage is None:  # resumed an already finished run
        stage = stage_for_epoch(max(total_epochs - 1, 0), cfg.head_epochs)
    save("completed")
    log.info("completed: best val video top1 %.4f at epoch %s", st["best_top1"], st["best_epoch"])
    return summary("completed")


# --- command line ------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> PilotConfig:
    d = PilotConfig("", "", "")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-manifest", required=True)
    p.add_argument("--val-manifest", required=True)
    p.add_argument("--output-dir", required=True, help="new or resumable run dir, separate from the data")
    p.add_argument("--video-root", default=None, help="prefix for relative manifest paths")
    p.add_argument("--path-column", default=d.path_column)
    p.add_argument("--label-column", default=d.label_column)
    p.add_argument("--adapter", default=None, help="custom manifest adapter 'module:factory'")
    p.add_argument("--head-epochs", type=int, default=d.head_epochs)
    p.add_argument("--upper-epochs", type=int, default=d.upper_epochs, help="0 = head only")
    p.add_argument("--unfreeze-blocks", nargs="+", default=list(d.unfreeze_blocks),
                   choices=["stem", "layer1", "layer2", "layer3", "layer4"])
    for name in ("lr_head", "lr_upper_head", "lr_backbone", "weight_decay", "target_fps", "flip_prob",
                 "checkpoint_every_minutes"):
        p.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(d, name))
    for name in ("batch_size", "val_batch_size", "num_workers", "clip_len", "val_clips", "max_train_videos",
                 "max_val_videos", "checkpoint_every_steps", "max_steps_this_run", "log_every_steps", "seed"):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(d, name))
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--device", default=d.device)
    ns = vars(p.parse_args(argv))
    ns["unfreeze_blocks"] = tuple(ns["unfreeze_blocks"])
    return PilotConfig(**ns)


def main(argv: Optional[Sequence[str]] = None) -> int:
    summary = run(parse_args(argv))
    return 0 if summary["status"] in ("completed", "paused") else 1


if __name__ == "__main__":
    sys.exit(main())
