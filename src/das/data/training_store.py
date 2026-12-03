"""Read split waveforms and dense targets directly from HDF5 or Zarr."""

import os
from contextlib import closing, nullcontext
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

import h5py
import lightning as L
import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader, Dataset

from .audio_dir import (
    _compute_chunk_starts,
    _label_frame_count,
    _normalize_class_types,
    _normalize_chunk,
    _normalize_include_labels,
    _resolve_chunk_stride,
    _validate_include_labels,
)


class SplitInfo(NamedTuple):
    audio_shape: tuple[int, ...]
    label_shape: tuple[int, int]
    region_ends: np.ndarray


class TrainingStoreInfo(NamedTuple):
    attrs: dict
    splits: dict[str, SplitInfo]


def _open_store(path):
    if path.suffix.lower() == ".zarr":
        return zarr.open(path, mode="r")
    return h5py.File(path, "r")


def training_store_info(path: str | Path) -> TrainingStoreInfo | None:
    path = Path(path)
    if not ((path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}) or (path.is_dir() and path.suffix.lower() == ".zarr")):
        return None
    store = _open_store(path)
    with closing(store) if isinstance(store, h5py.File) else nullcontext(store):
        if isinstance(store, zarr.Array) or "train/x" not in store or "train/y" not in store:
            return None
        attrs = dict(store.attrs)
        for key, alias in (("class_names", "classnames"), ("class_types", "classtype")):
            values = attrs.get(key, attrs.get(alias, []))
            attrs[key] = [v.decode() if isinstance(v, bytes) else str(v) for v in values]
        splits = {}
        for name in ("train", "val", "test"):
            if name in store:
                split = store[name]
                x, y = split["x"], split["y"]
                if x.ndim not in {1, 2} or y.ndim != 2:
                    raise ValueError(f"{name} requires x[time, optional channel] and y[time, class].")
                if not x.shape[0] and name != "train":
                    continue
                ends = split["region_ends"][:] if "region_ends" in split else [x.shape[0]]
                ends = np.asarray(ends, dtype=np.int64)
                if ends.ndim != 1 or not ends.size or ends[-1] != x.shape[0] or np.any(np.diff(ends, prepend=0) <= 0):
                    raise ValueError(f"Invalid region lengths in split '{name}'.")
                splits[name] = SplitInfo(x.shape, y.shape, ends)
        return TrainingStoreInfo(attrs, splits)


class _TrainingSplit(Dataset):
    def __init__(
        self,
        *,
        path: Path,
        split: str,
        region_ends: np.ndarray,
        num_classes: int,
        num_time_steps: int,
        chunk_stride: int | None,
        hop_s: float,
        samplerate_x_hz: float,
        samplerate_y_hz: float,
        ignore_class_names: bool = False,
        include_label_indices: Optional[Sequence[int]] = None,
    ):
        self.path = path
        self.split = split
        self.region_ends = region_ends
        self.num_classes = num_classes
        self.num_time_steps = int(num_time_steps)
        self.chunk_stride = _resolve_chunk_stride(self.num_time_steps, chunk_stride)
        self.hop_s = float(hop_s)
        self.samplerate_x_hz = float(samplerate_x_hz)
        self.samplerate_y_hz = float(samplerate_y_hz)
        self.ignore_class_names = bool(ignore_class_names)
        self.include_label_indices = None if include_label_indices is None else [int(index) for index in include_label_indices]

        starts = []
        lengths = []
        region_start = 0
        for end in region_ends:
            offsets = _compute_chunk_starts(end - region_start, self.num_time_steps, self.chunk_stride)
            starts.append(region_start + offsets)
            lengths.append(np.minimum(self.num_time_steps, end - region_start - offsets))
            region_start = end
        self.chunk_start_samples = np.concatenate(starts)
        self.chunk_input_lengths = np.concatenate(lengths)
        self._store = None
        self._pid = None

    def __len__(self):
        return len(self.chunk_start_samples)

    def __getstate__(self):
        return {**self.__dict__, "_store": None, "_pid": None, "_x": None, "_y": None}

    def _load_arrays(self):
        if self._pid != os.getpid():
            self._store = _open_store(self.path)
            self._x = self._store[f"{self.split}/x"]
            self._y = self._store[f"{self.split}/y"]
            self._pid = os.getpid()

    def _read_chunk(self, idx: int) -> tuple[np.ndarray, int, int]:
        self._load_arrays()

        start = int(self.chunk_start_samples[idx])
        input_length = int(self.chunk_input_lengths[idx])
        stop = start + input_length
        chunk = np.asarray(self._x[start:stop], dtype=np.float32)

        return _normalize_chunk(chunk, self.num_time_steps), start, input_length

    def _build_labels(self, start: int, input_length: int) -> tuple[np.ndarray, int]:
        hop_x = max(int(round(self.hop_s * self.samplerate_x_hz)), 1)
        total_frames = _label_frame_count(self.num_time_steps, hop_x)
        target_length = _label_frame_count(input_length, hop_x)

        labels = np.zeros((total_frames, self.num_classes), dtype=np.float32)
        if self.num_classes > 0:
            labels[:, 0] = 1.0
        if target_length == 0:
            return labels, target_length

        frame_positions_x = start + (np.arange(target_length, dtype=np.int64) * hop_x)
        frame_positions_y = np.rint(
            frame_positions_x.astype(np.float64) * (self.samplerate_y_hz / self.samplerate_x_hz)
        ).astype(np.int64)
        end = self.region_ends[self.region_ends.searchsorted(start, side="right")]
        valid = (frame_positions_x < end) & (frame_positions_y < self._y.shape[0])
        if not np.any(valid):
            return labels, target_length

        positions = frame_positions_y[valid]
        block = self._y[positions[0] : positions[-1] + 1]
        sampled = np.asarray(block[positions - positions[0]], dtype=np.float32)
        sampled = np.nan_to_num(sampled, nan=0.0, posinf=0.0, neginf=0.0)
        if self.include_label_indices is None:
            selected_positive = sampled[:, 1:] if sampled.shape[1] > 1 else np.zeros((sampled.shape[0], 0), dtype=np.float32)
        elif self.include_label_indices:
            selected_positive = sampled[:, self.include_label_indices]
        else:
            selected_positive = np.zeros((sampled.shape[0], 0), dtype=np.float32)

        if self.ignore_class_names:
            positive = (
                np.max(selected_positive, axis=1)
                if selected_positive.shape[1] > 0
                else np.zeros(sampled.shape[0], dtype=np.float32)
            )
            sampled = np.stack([1.0 - positive, positive], axis=1).astype(np.float32)
        elif self.include_label_indices is not None:
            positive_sum = np.sum(selected_positive, axis=1)
            noise = np.clip(1.0 - positive_sum, 0.0, 1.0)
            sampled = np.concatenate([noise[:, None], selected_positive], axis=1).astype(np.float32)
        labels[np.flatnonzero(valid)[:total_frames]] = sampled[:total_frames]
        return labels, target_length

    def __getitem__(self, idx):
        chunk, start, input_length = self._read_chunk(idx)
        labels, target_length = self._build_labels(start, input_length)
        return chunk, input_length, labels, target_length


class TrainingStoreDataModule(L.LightningDataModule):
    def __init__(
        self,
        *,
        path: str | Path,
        info: TrainingStoreInfo,
        batch_size: int = 32,
        num_time_steps: int = 512,
        chunk_stride: int | None = None,
        hop_s: float = 0.001,
        num_workers: Optional[int] = 2,
        persistent_workers: bool = True,
        ignore_class_names: bool = False,
        include_labels: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.data_dir = Path(path)
        attrs, self.splits = info
        self.batch_size = int(batch_size)
        self.num_time_steps = int(num_time_steps)
        self.chunk_stride = _resolve_chunk_stride(self.num_time_steps, chunk_stride)
        self.hop_s = float(hop_s)
        self.num_workers = int(num_workers) if num_workers is not None else 0
        self.persistent_workers = bool(persistent_workers)
        self.ignore_class_names = bool(ignore_class_names)
        self.include_labels = _normalize_include_labels(include_labels)
        self.samplerate_x_hz = float(attrs["samplerate_x_Hz"])
        self.samplerate_y_hz = float(attrs.get("samplerate_y_Hz", self.samplerate_x_hz))
        if not all(np.isfinite(rate) and rate > 0 for rate in (self.samplerate_x_hz, self.samplerate_y_hz)):
            raise ValueError("Training datasets need positive, finite sample rates.")
        train_x_shape, train_y_shape, _ = self.splits["train"]
        self.input_num_channels = 1 if len(train_x_shape) == 1 else int(train_x_shape[1])
        for name, (x_shape, y_shape, _) in self.splits.items():
            if (x_shape[1:] or (1,)) != (self.input_num_channels,) or y_shape[1] != train_y_shape[1]:
                raise ValueError(f"Channel or class count in {name} differs from train.")
        inferred_class_names = [str(name) for name in attrs.get("class_names", [])]
        if not inferred_class_names:
            inferred_class_names = [f"class_{idx}" for idx in range(train_y_shape[1])]
        if len(inferred_class_names) != int(train_y_shape[1]):
            raise ValueError(f"class_names has length {len(inferred_class_names)}, but train/y has {train_y_shape[1]} columns.")
        inferred_class_types = _normalize_class_types(
            class_names=inferred_class_names,
            class_types=attrs.get("class_types"),
        )
        label_to_index = {label: index for index, label in enumerate(inferred_class_names) if index != 0 and label != "noise"}
        _validate_include_labels(self.include_labels, set(label_to_index))
        self.include_label_indices = (
            None if not self.include_labels else [label_to_index[label] for label in self.include_labels]
        )
        if self.ignore_class_names:
            self.class_names = ["noise", "song"]
            self.class_types = ["segment", "segment"]
        elif self.include_labels:
            self.class_names = ["noise", *self.include_labels]
            self.class_types = [
                "segment",
                *[inferred_class_types[label_to_index[label]] for label in self.include_labels],
            ]
        else:
            self.class_names = inferred_class_names
            self.class_types = inferred_class_types
        self.num_classes = len(self.class_names)

    @property
    def has_val(self):
        return "val" in self.splits

    @property
    def has_test(self):
        return "test" in self.splits

    def split_stats(self) -> list[dict[str, float | int | str]]:
        stats = []
        for split, (x_shape, y_shape, _) in self.splits.items():
            x_samples, y_samples = x_shape[0], y_shape[0]
            stats.append(
                {
                    "split": split,
                    "audio_file_count": 1,
                    "audio_minutes": x_samples / self.samplerate_x_hz / 60.0,
                    "annotation_file_count": 1,
                    "annotation_minutes": y_samples / self.samplerate_y_hz / 60.0,
                }
            )
        return stats

    def _dataloader(self, stage: str):
        if stage not in self.splits:
            raise ValueError(f"No '{stage}' split was found in '{self.data_dir}'.")

        dataset = _TrainingSplit(
            path=self.data_dir,
            split=stage,
            region_ends=self.splits[stage].region_ends,
            num_classes=self.num_classes,
            num_time_steps=self.num_time_steps,
            chunk_stride=self.chunk_stride,
            hop_s=self.hop_s,
            samplerate_x_hz=self.samplerate_x_hz,
            samplerate_y_hz=self.samplerate_y_hz,
            ignore_class_names=self.ignore_class_names,
            include_label_indices=self.include_label_indices,
        )

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=stage == "train",
            num_workers=self.num_workers,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self):
        return self._dataloader("train")

    def val_dataloader(self):
        return self._dataloader("val")

    def test_dataloader(self):
        return self._dataloader("test")
