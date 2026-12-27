"""Opt-in compatibility coverage for published DAS models and Keras exports."""

import json
import os
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch
import yaml

from das.cli import cli_main
from das.das_legacy import load_legacy_predictor


pytestmark = [
    pytest.mark.legacy_release,
    pytest.mark.skipif(os.environ.get("DAS_LEGACY_RELEASE_TESTS") != "1", reason="legacy release tests are opt-in"),
]
MENAGERIE = "https://github.com/janclemenslab/das-menagerie/releases/download"
MODELS = [
    ("dmel_single", "Dmel_single_v1.0", "pulse+sine"),
    ("dmel_multi", "Dmel_multi_v1.0", "pulse"),
    ("dmel_multi", "Dmel_multi_v1.0", "sine"),
    ("bengalese_finch", "bengalese_finch_v1.0", "fourmales"),
    ("zebra_finch", "zebra_finch_v1.0", "directed"),
    ("marmoset", "marmoset_v1.0", "calls"),
    ("mouse", "mouse_v1.0", "USV"),
]
REFERENCES = Path(__file__).parents[1] / "fixtures" / "checkpoint_compatibility" / "menagerie-0.33.json"


def _menagerie_model(tmp_path: Path, group: str, tag: str, name: str) -> Path:
    if local_dir := os.environ.get("DAS_LEGACY_MODEL_DIR"):
        release = Path(local_dir) / group / "release"
        model = release / f"{name}_model.h5"
        if not model.is_file() and group == "dmel_single":
            model = release / "pulse&sine_model.h5"
        if not model.is_file() and group == "mouse":
            model = release / "USV.h5"
        assert model.is_file(), f"Missing local model: {model}"
        return model

    model = tmp_path / ("USV.h5" if group == "mouse" else f"{name}_model.h5")
    params = tmp_path / ("USV.yaml" if group == "mouse" else f"{name}_params.yaml")
    urlretrieve(f"{MENAGERIE}/{tag}/{quote(name + '_model.h5')}", model)
    urlretrieve(f"{MENAGERIE}/{tag}/{quote(name + '_params.yaml')}", params)
    return model


def _waveform(num_samples: int, num_channels: int) -> np.ndarray:
    time = np.arange(2 * num_samples, dtype=np.float64)[:, None]
    channels = np.arange(1, num_channels + 1, dtype=np.float64)[None, :]
    audio = 0.2 * np.sin(time * (0.03 + 0.01 * channels)) + 0.05 * np.cos(time**2 * 0.0007)
    return audio.astype(np.float32)


@pytest.mark.parametrize("group,tag,name", MODELS, ids=[name for _, _, name in MODELS])
def test_published_legacy_model(tmp_path, group, tag, name):
    source = _menagerie_model(tmp_path, group, tag, name)
    model, runtime = load_legacy_predictor(str(source))
    width = runtime["num_time_steps"]
    waveform = _waveform(width, model.num_channels)
    inputs = torch.from_numpy(waveform.reshape(2, width, model.num_channels)).transpose(1, 2)
    with torch.inference_mode():
        logits, lengths = model(inputs)
    expected = json.loads(REFERENCES.read_text())[name]
    assert runtime["class_names"] == expected["class_names"]
    assert logits.device == lengths.device == inputs.device
    assert lengths.tolist() == [width, width]
    rows = np.linspace(0, width - 1, 7, dtype=int)
    torch.testing.assert_close(logits.softmax(-1)[:, rows], torch.tensor(expected["probabilities"]), rtol=2e-4, atol=2e-5)

    audio = tmp_path / "audio.wav"
    sf.write(audio, waveform, int(runtime["sr"]), subtype="FLOAT")
    output = tmp_path / "predictions"
    written = cli_main([
        "predict", "--checkpoint", str(source), "--data-dir", str(audio), "--output-dir", str(output),
        "--accelerator", "cpu", "--num-devices", "1", "--num-workers", "0", "--batch-size", "2",
    ])
    assert len(written) == 1
    annotations = pd.read_csv(written[0])
    assert set(annotations["name"]) <= set(runtime["class_names"])


def test_legacy_keras_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("KERAS_BACKEND", "torch")
    import keras

    inputs = keras.Input((64, 1))
    outputs = keras.layers.Dense(
        2, activation="softmax", kernel_initializer="zeros", bias_initializer=keras.initializers.Constant([-3, 3]),
    )(inputs)
    source = tmp_path / "example_model.keras"
    keras.Model(inputs, outputs).save(source)
    (tmp_path / "example_params.yaml").write_text(yaml.safe_dump({
        "nb_hist": 64, "stride": 64, "samplerate_x_Hz": 1000, "class_names": ["noise", "call"],
    }))

    waveform = torch.zeros(1, 1, 64)
    # Exercise a non-CPU Keras device scope even on runners without a GPU.
    with keras.device("meta"), torch.inference_mode():
        predictor, _ = load_legacy_predictor(str(source))
        logits, lengths = predictor(waveform)
    assert logits.device == lengths.device == waveform.device

    audio = tmp_path / "audio.wav"
    sf.write(audio, np.zeros(192, dtype=np.float32), 1000)
    written = cli_main([
        "predict", "--checkpoint", str(source), "--data-dir", str(audio), "--output-dir", str(tmp_path / "predictions"),
        "--accelerator", "cpu", "--num-devices", "1", "--num-workers", "0",
    ])
    annotations = pd.read_csv(written[0])
    assert annotations["name"].tolist() == ["call"]
    assert annotations.loc[0, "start_seconds"] == pytest.approx(0.0, abs=0.001)
    assert annotations.loc[0, "stop_seconds"] == pytest.approx(0.192, abs=0.001)
