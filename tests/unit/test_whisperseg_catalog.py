from pathlib import Path

import huggingface_hub
import pytest

from das import cli
from das.config import Config
from das.whisperseg.catalog import MODEL_OPTIONS, MODEL_REPO, resolve_model_checkpoint


def test_published_models_parse_in_cli_and_download_on_use(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "expired-token")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return "/cache/" + kwargs["filename"]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert set(MODEL_OPTIONS) == {
        "whisperseg-aer:tiny-ms", "whisperseg-aer:small-ms",
        "whisperseg-aer:large-ms",
    }
    for index, (alias, (_, filename)) in enumerate(MODEL_OPTIONS.items()):
        train = cli.parse_command_config(
            ["train", "--data-dir", "data", "--encoder", "whisperseg", "--initial-model", alias]
        )
        predict = cli.parse_command_config(["predict", "--data-dir", "data", "--checkpoint", alias])
        assert train.initial_model == alias
        assert predict.checkpoint == alias
        assert len(calls) == index
        assert resolve_model_checkpoint(alias) == "/cache/" + filename
        assert calls[-1] == {"repo_id": MODEL_REPO, "filename": filename, "token": False}
    assert resolve_model_checkpoint(str(Path("/tmp/local.ckpt"))) == str(Path("/tmp/local.ckpt"))

    with pytest.raises(ValueError, match="Unknown WhisperSeg AER model"):
        Config(mode="predict", data_dir="data", checkpoint="whisperseg-aer:unknown").validate()


@pytest.mark.parametrize("cached_path", [None, "/cache/model.ckpt"])
def test_prediction_model_cache_status_is_printed_before_download(monkeypatch, capsys, cached_path):
    alias = "whisperseg-aer:tiny-ms"
    filename = MODEL_OPTIONS[alias][1]
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", "/cache")
    monkeypatch.setattr(huggingface_hub.constants, "ENDPOINT", "https://huggingface.co")

    def lookup(repo_id, model_filename):
        assert (repo_id, model_filename) == (MODEL_REPO, filename)
        return cached_path

    def download(**kwargs):
        assert kwargs == {"repo_id": MODEL_REPO, "filename": filename, "token": False}
        if cached_path is None:
            expected = f"Model not found in cache /cache. Downloading from https://huggingface.co/{MODEL_REPO}."
        else:
            expected = "Model found in cache /cache."
        assert capsys.readouterr().out == expected + "\n"
        return "/cache/model.ckpt"

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lookup)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert resolve_model_checkpoint(alias, verbose=True) == "/cache/model.ckpt"
