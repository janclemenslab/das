from pathlib import Path

import numpy as np
import pytest
import yaml

from das import models, utils


def _load(tmp_path: Path, contents: str):
    trunk = tmp_path / "model"
    trunk.with_name("model_params.yaml").write_text(contents, encoding="utf-8")
    return utils.load_params(str(trunk))


@pytest.mark.parametrize("module", ["numpy.core.multiarray", "numpy._core.multiarray"])
def test_load_legacy_numpy_metadata(tmp_path, module):
    params = {
        "dilations": (1, 2),
        "class_weights": [np.float64(1.5)],
        "samplerate_x_Hz": np.int64(10000),
        "data_splits": {np.str_("train"): [[0, 100]]},
        "empty": [np.str_(""), np.bytes_("")],
    }
    contents = yaml.dump(params).replace("numpy.core.multiarray", module).replace("numpy._core.multiarray", module)
    loaded = _load(tmp_path, contents)
    assert loaded == params
    assert type(loaded["samplerate_x_Hz"]) is int
    assert type(next(iter(loaded["data_splits"]))) is str
    assert type(loaded["class_weights"][0]) is float


@pytest.mark.parametrize(
    "contents",
    [
        "value: !!python/object/apply:builtins.str [hello]",
        "value: !!python/name:builtins.str",
        "value: !!python/object/new:builtins.str [hello]",
        "value: !!python/object/apply:numpy.dtype {args: [O8, false, true], state: !!python/tuple [3, '|', null, null, null, -1, -1, 63]}",
        "value: !!python/object/apply:numpy.core.multiarray.scalar [hello, !!binary YQ==]",
    ],
)
def test_reject_unsafe_or_invalid_tags(tmp_path, contents):
    with pytest.raises(yaml.constructor.ConstructorError):
        _load(tmp_path, contents)


def test_load_plain_params(tmp_path):
    params = {"class_names": ["noise", "song"], "samplerate_x_Hz": 10000, "upsample": True}
    assert _load(tmp_path, yaml.safe_dump(params)) == params


def test_save_params_writes_plain_yaml(tmp_path):
    trunk = str(tmp_path / "model")
    expected = {"class_weights": [1.5, 2.0], "dilations": [1, 2], "splits": {"train": [0, 100]}}
    utils.save_params(
        {
            "class_weights": np.array([1.5, 2.0]),
            "dilations": (np.int64(1), np.int64(2)),
            "splits": {np.str_("train"): [np.int64(0), np.int64(100)]},
        },
        trunk,
    )
    assert yaml.safe_load(Path(trunk + "_params.yaml").read_text()) == expected
    assert utils.load_params(trunk) == expected


def test_model_loading_rejects_python_tags_before_loading_weights(tmp_path):
    trunk = tmp_path / "model"
    trunk.with_name("model_model.h5").write_bytes(b"not a model")
    trunk.with_name("model_params.yaml").write_text("value: !!python/object/apply:builtins.str [hello]")
    with pytest.raises(yaml.constructor.ConstructorError):
        models.load_model_and_params(str(trunk))


def test_downloaded_params_use_restricted_loader(tmp_path, monkeypatch):
    path = tmp_path / "downloaded.yaml"
    path.write_text("value: !!python/object/apply:builtins.str [hello]")
    monkeypatch.setattr(utils, "_download_if_url", lambda url: path)
    with pytest.raises(yaml.constructor.ConstructorError):
        utils.load_params("https://example.invalid/model")
