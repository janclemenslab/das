from pathlib import Path

import numpy as np
import pytest
import yaml

from das.das_legacy import load_legacy_params, load_legacy_predictor


def _load(tmp_path: Path, contents: str):
    trunk = tmp_path / "model"
    trunk.with_name("model_params.yaml").write_text(contents, encoding="utf-8")
    return load_legacy_params(trunk)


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


def test_predictor_rejects_python_tags_before_loading_weights(tmp_path):
    trunk = tmp_path / "model"
    trunk.with_name("model_model.h5").write_bytes(b"not a model")
    trunk.with_name("model_params.yaml").write_text("value: !!python/object/apply:builtins.str [hello]")
    with pytest.raises(yaml.constructor.ConstructorError):
        load_legacy_predictor(str(trunk))
