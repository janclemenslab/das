from pathlib import Path

import pytest
import yaml

from das.das_legacy import is_legacy_model_source, load_legacy_predictor, resolve_legacy_trunk


def _write_legacy_fixture(tmp_path: Path, *, name: str = "test", params: dict | None = None) -> Path:
    trunk = tmp_path / name
    trunk.with_name(f"{name}_model.h5").write_bytes(b"legacy")
    trunk.with_name(f"{name}_params.yaml").write_text(
        yaml.safe_dump(
            params
            or {
                "model_name": "tcn",
                "nb_hist": 64,
                "kernel_size": 3,
                "nb_conv": 1,
                "nb_filters": 4,
                "nb_freq": 1,
                "nb_classes": 2,
                "samplerate_x_Hz": 10_000,
                "class_names": ["noise", "song"],
            }
        )
    )
    return trunk


def test_legacy_source_detection_accepts_trunk_and_model_h5(tmp_path: Path):
    trunk = _write_legacy_fixture(tmp_path)

    assert is_legacy_model_source(str(trunk)) is True
    assert is_legacy_model_source(str(trunk.with_name("test_model.h5"))) is True
    assert is_legacy_model_source(str(tmp_path / "model.ckpt")) is False
    assert resolve_legacy_trunk(str(trunk.with_name("test_model.h5"))) == trunk


def test_load_legacy_predictor_rejects_unsupported_legacy_models(tmp_path: Path):
    trunk = _write_legacy_fixture(
        tmp_path,
        params={
            "model_name": "tcn",
            "nb_hist": 64,
            "kernel_size": 3,
            "nb_conv": 1,
            "nb_filters": 4,
            "nb_freq": 1,
            "nb_classes": 2,
            "samplerate_x_Hz": 10_000,
            "class_names": ["noise", "song"],
            "nb_lstm_units": 8,
        },
    )

    with pytest.raises(ValueError, match="LSTM"):
        load_legacy_predictor(str(trunk))
