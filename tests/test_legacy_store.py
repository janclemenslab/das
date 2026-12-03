from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import pytest
import zarr

from das.api import _build_train_datamodule
from das.config import Config
from das.data.legacy_store import is_legacy_store


@pytest.mark.parametrize("suffix", [".h5", ".zarr"])
def test_prebuilt_legacy_dataset_supplies_training_batches(tmp_path: Path, suffix: str):
    path = tmp_path / f"data{suffix}"
    if suffix == ".h5":
        context = h5py.File(path, "w")
    else:
        context = nullcontext(zarr.open_group(path, mode="w", zarr_format=2))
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

    assert is_legacy_store(path)
    module, samplerate, _ = _build_train_datamodule(
        Config(mode="train", data_dir=str(path), frontend_type="raw", batch_size=1, num_time_steps=64)
    )
    assert samplerate == 1_000
    assert module.class_names == ["noise", "song"]
    audio, _, labels, _ = next(iter(module.train_dataloader()))
    assert audio.shape == (1, 64)
    assert labels.shape == (1, 64, 2)
