from pathlib import Path

from contextlib import nullcontext

import zarr
import h5py
import numpy as np
import pytest
import torch

from das.api import _build_train_datamodule
from das.config import Config
from das.data.training_store import TrainingStoreDataModule, training_store_info


def _write_legacy_store(tmp_path: Path, channels: int = 1) -> Path:
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as store:
        store.attrs.update(
            class_names=["noise", "song"],
            class_types=["segment", "segment"],
            samplerate_x_Hz=16_000,
            samplerate_y_Hz=16_000,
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


def test_store_read_attrs_and_return_waveform_batches(tmp_path: Path):
    path = _write_legacy_store(tmp_path)

    datamodule = TrainingStoreDataModule(
        path=path,
        info=training_store_info(path),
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


def test_store_preserve_multichannel_waveforms(tmp_path: Path):
    path = _write_legacy_store(tmp_path, channels=2)

    datamodule = TrainingStoreDataModule(
        path=path,
        info=training_store_info(path),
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


def test_store_split_stats_report_files_and_minutes(tmp_path: Path):
    path = _write_legacy_store(tmp_path)

    datamodule = TrainingStoreDataModule(
        path=path,
        info=training_store_info(path),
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
def test_store_include_labels_remaps_targets_and_noise(tmp_path: Path, ignore_class_names: bool):
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as store:
        store.attrs.update(
            class_names=["noise", "pulse", "sine"],
            class_types=["segment", "event", "segment"],
            samplerate_x_Hz=1_000,
            samplerate_y_Hz=1_000,
        )
        train = store.create_group("train")
        train.create_dataset("x", data=np.zeros(64, dtype=np.float32))
        y = np.zeros((64, 3), dtype=np.float32)
        y[:, 0] = 1.0
        y[10:20] = (0, 1, 0)
        y[30:40] = (0, 0, 1)
        train.create_dataset("y", data=y)

    datamodule = TrainingStoreDataModule(
        path=path,
        info=training_store_info(path),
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


@pytest.mark.parametrize("suffix, version", [(".h5", None), (".zarr", 2), (".zarr", 3)])
def test_prebuilt_legacy_dataset_supplies_training_batches(tmp_path: Path, suffix: str, version):
    path = tmp_path / f"data{suffix}"
    if suffix == ".h5":
        context = h5py.File(path, "w")
    else:
        context = nullcontext(zarr.open_group(path, mode="w", zarr_format=version))
    with context as store:
        store.attrs["samplerate_x_Hz"] = 1_000
        store.attrs["samplerate_y_Hz"] = 1_000
        store.attrs["classnames"] = ["noise", "song"]
        store.attrs["classtype"] = ["segment", "segment"]
        for split in ("train", "val"):
            group = store.create_group(split)
            create_array = group.create_array if hasattr(group, "create_array") else group.create_dataset
            create_array("x", data=np.zeros(128, dtype=np.float32))
            labels = np.zeros((128, 2), dtype=np.float32)
            labels[:, 0] = 1
            create_array("y", data=labels)

    assert training_store_info(path) is not None
    module, samplerate, _ = _build_train_datamodule(
        Config(mode="train", data_dir=str(path), frontend_type="raw", batch_size=1, num_time_steps=64)
    )
    assert samplerate == 1_000
    assert module.class_names == ["noise", "song"]
    audio, _, labels, _ = next(iter(module.train_dataloader()))
    assert audio.shape == (1, 64)
    assert labels.shape == (1, 64, 2)


def test_package_preserves_mmap_channels_labels_and_region_boundaries(tmp_path):
    import json
    from das.data.training_package import export_training_package
    from das.gui_helpers import describe_dataset_path

    samples = np.stack([np.arange(100, dtype="f4"), -np.arange(100, dtype="f4")], axis=1)
    source = tmp_path / "source"
    source.mkdir()
    audio = source / "clip.mmap"
    samples.tofile(audio)
    (source / "clip.mmap.audio.json").write_text(json.dumps({"dtype": "float32", "shape": [100, 2], "samplerate_hz": 1000}))
    (source / "clip_annotations.csv").write_text(
        "name,start_seconds,stop_seconds\nannotation_start,.010,.010\n"
        "pulse,.014,.014\nannotation_end,.020,.020\n"
        "annotation_start,.030,.030\nsong,.031,.034\nannotation_end,.040,.040\n"
    )
    package = export_training_package(source, tmp_path / "portable.h5", validation_fraction=0, test_fraction=0)
    with h5py.File(package) as store:
        train = store["train"]
        np.testing.assert_array_equal(train["x"][:], np.concatenate((samples[10:20], samples[30:40])))
        np.testing.assert_array_equal(train["region_ends"][:], [10, 20])
        labels = train["y"][:]
        assert list(store.attrs["class_types"]) == ["segment", "event", "segment"]
        np.testing.assert_array_equal(np.flatnonzero(labels[:, 1]), [2, 3, 4, 5])
        np.testing.assert_array_equal(np.flatnonzero(labels[:, 2]), [10, 11, 12, 13, 14])
    assert describe_dataset_path(str(package))["classes"] == ["noise", "pulse", "song"]
    module = TrainingStoreDataModule(
        path=package, info=training_store_info(package), num_time_steps=16, hop_s=0.001, batch_size=1, num_workers=0
    )
    dataset = module.train_dataloader().dataset
    for idx, first in enumerate([10, 30]):
        wave, length, _, _ = dataset[idx]
        assert length == 10
        np.testing.assert_array_equal(wave[:, :10], samples[first : first + 10].T)
        np.testing.assert_array_equal(wave[:, 10:], 0)
    with pytest.raises(FileExistsError):
        export_training_package(source, package)


def test_failed_package_export_leaves_no_partial_file(tmp_path):
    import soundfile as sf
    from das.data.training_package import export_training_package

    for name in ("good", "broken"):
        sf.write(tmp_path / f"{name}.wav", np.zeros(100), 1000)
        (tmp_path / f"{name}_annotations.csv").write_text("name,start_seconds,stop_seconds\nsong,0,.01\n")
    (tmp_path / "broken.wav").write_bytes(b"broken")
    output = tmp_path / "out.h5"
    with pytest.raises(ValueError, match="broken.wav"):
        export_training_package(tmp_path, output)
    assert not output.exists()
