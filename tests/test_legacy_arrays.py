from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from das.data._legacy_arrays import LegacyStoreDataModule
from das.data.legacy_store import materialize_legacy_store


def _write_legacy_store(tmp_path: Path, channels: int = 1) -> Path:
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as store:
        store.attrs.update(
            class_names=["noise", "song"], class_types=["segment", "segment"],
            samplerate_x_Hz=16_000, samplerate_y_Hz=16_000,
        )
        for split, samples in {"train": 128, "val": 64, "test": 64}.items():
            group = store.create_group(split)
            shape = (samples,) if channels == 1 else (samples, channels)
            x = np.zeros(shape, dtype=np.float16)
            x[8:16] = 0.5
            y = np.zeros((samples, 2), dtype=np.float16)
            y[:, 0] = 1.0
            y[24:40] = (0, 1)
            group.create_dataset("x", data=x)
            group.create_dataset("y", data=y)
    return path


def test_legacy_arrays_read_attrs_and_return_waveform_batches(tmp_path: Path):
    directory, attrs = materialize_legacy_store(_write_legacy_store(tmp_path))

    datamodule = LegacyStoreDataModule(
        directory=directory,
        attrs=attrs,
        batch_size=2,
        num_time_steps=32,
        chunk_stride=16,
        hop_s=4 / 16_000,
        num_workers=0,
        persistent_workers=False,
    )
    batch = next(iter(datamodule.train_dataloader()))
    inputs, input_lengths, targets, target_lengths = batch

    assert datamodule.class_names == ["noise", "song"]
    assert datamodule.num_classes == 2
    assert datamodule.samplerate_x_hz == 16_000
    assert datamodule.samplerate_y_hz == 16_000
    assert datamodule.input_num_channels == 1
    assert datamodule.has_val is True
    assert datamodule.has_test is True
    assert inputs.shape == (2, 32)
    assert torch.equal(input_lengths, torch.tensor([32, 32]))
    assert targets.shape == (2, 9, 2)
    assert torch.equal(target_lengths, torch.tensor([9, 9]))


def test_legacy_arrays_preserve_multichannel_waveforms(tmp_path: Path):
    directory, attrs = materialize_legacy_store(_write_legacy_store(tmp_path, channels=2))

    datamodule = LegacyStoreDataModule(
        directory=directory,
        attrs=attrs,
        batch_size=2,
        num_time_steps=32,
        chunk_stride=16,
        hop_s=1 / 16_000,
        num_workers=0,
        persistent_workers=False,
    )
    inputs, input_lengths, targets, target_lengths = next(iter(datamodule.train_dataloader()))

    assert datamodule.input_num_channels == 2
    assert inputs.shape == (2, 2, 32)
    assert torch.equal(input_lengths, torch.tensor([32, 32]))
    assert targets.shape == (2, 32, 2)
    assert torch.equal(target_lengths, torch.tensor([32, 32]))


def test_legacy_array_split_stats_report_files_and_minutes(tmp_path: Path):
    directory, attrs = materialize_legacy_store(_write_legacy_store(tmp_path))

    datamodule = LegacyStoreDataModule(
        directory=directory,
        attrs=attrs,
        batch_size=2,
        num_time_steps=32,
        chunk_stride=16,
        hop_s=4 / 16_000,
        num_workers=0,
        persistent_workers=False,
    )
    stats = {row["split"]: row for row in datamodule.split_stats()}

    assert stats["train"]["audio_file_count"] == 1
    assert stats["train"]["audio_minutes"] == pytest.approx(128 / 16_000 / 60)
    assert stats["train"]["annotation_file_count"] == 1
    assert stats["train"]["annotation_minutes"] == pytest.approx(128 / 16_000 / 60)
    assert stats["val"]["audio_minutes"] == pytest.approx(64 / 16_000 / 60)
    assert stats["test"]["annotation_minutes"] == pytest.approx(64 / 16_000 / 60)


@pytest.mark.parametrize("ignore_class_names", [False, True])
def test_legacy_array_include_labels_remaps_targets_and_noise(tmp_path: Path, ignore_class_names: bool):
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as store:
        store.attrs.update(
            class_names=["noise", "pulse", "sine"], class_types=["segment", "event", "segment"],
            samplerate_x_Hz=1_000, samplerate_y_Hz=1_000,
        )
        train = store.create_group("train")
        train.create_dataset("x", data=np.zeros(64, dtype=np.float32))
        y = np.zeros((64, 3), dtype=np.float32)
        y[:, 0] = 1.0
        y[10:20] = (0, 1, 0)
        y[30:40] = (0, 0, 1)
        train.create_dataset("y", data=y)

    directory, attrs = materialize_legacy_store(path)
    datamodule = LegacyStoreDataModule(
        directory=directory,
        attrs=attrs,
        batch_size=1,
        num_time_steps=64,
        chunk_stride=64,
        hop_s=1 / 1_000,
        ignore_class_names=ignore_class_names,
        include_labels=["pulse"],
        num_workers=0,
        persistent_workers=False,
    )
    _, _, targets, _ = next(iter(datamodule.train_dataloader()))

    if ignore_class_names:
        assert datamodule.class_names == ["noise", "song"]
        assert datamodule.class_types == ["segment", "segment"]
    else:
        assert datamodule.class_names == ["noise", "pulse"]
        assert datamodule.class_types == ["segment", "event"]
    assert targets.shape == (1, 64, 2)
    assert torch.all(targets[0, 10:20, 1] == 1.0)
    assert torch.all(targets[0, 30:40, 1] == 0.0)
    assert torch.all(targets[0, 30:40, 0] == 1.0)
