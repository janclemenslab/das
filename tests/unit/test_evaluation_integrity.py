import tempfile
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from torch.utils.data import SequentialSampler

from das import api, cli, prediction_results as results
from das.config import Config, save_config
from das.data import audio_dir
from das.whisperseg import datautils


def recording(folder, name="clip", labels="song,0.1,0.3"):
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.wav"
    sf.write(path, np.zeros(1000), 1000)
    if labels is not None:
        (folder / f"{name}_annotations.csv").write_text(f"name,start_seconds,stop_seconds\n{labels}\n")
    return path


def test_preflight_rejects_collisions_and_inputs(tmp_path):
    a, b = [recording(tmp_path / folder) for folder in ("a", "b")]
    config = Config(mode="predict", output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Multiple recordings"):
        api._pending_prediction_audio_paths(config, [a, b])
    with pytest.raises(ValueError, match="overwrite"):
        api._pending_prediction_audio_paths(config.copy(output_dir=None, output_suffix=".wav"), [a])
    assert api._pending_prediction_audio_paths(config.copy(output_dir=None), [a, b]) == [a, b]


def test_annotation_write_and_merge_without_subfolders(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "mkdtemp", Mock(side_effect=PermissionError("Cannot create subfolders")))
    destination = tmp_path / "labels.csv"
    results.write_annotation_file(destination, pd.DataFrame({"start_seconds": [0.2]}))
    results.write_annotation_file(destination, pd.DataFrame({"start_seconds": [0.1]}), merge=True)
    assert pd.read_csv(destination).start_seconds.tolist() == [0.1, 0.2]
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_annotation_write_leaves_original_on_failure(tmp_path, monkeypatch):
    destination = tmp_path / "labels.csv"
    destination.write_text("original")
    monkeypatch.setattr(pd.DataFrame, "to_csv", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError):
        results.write_annotation_file(destination, pd.DataFrame())
    assert destination.read_text() == "original"
    assert list(tmp_path.iterdir()) == [destination]


def test_whisperseg_evaluates_once_against_original_labels(tmp_path, monkeypatch):
    recording(tmp_path)
    recording(tmp_path, "unlabeled", labels=None)
    reference = tmp_path / "clip_annotations.csv"
    original = reference.read_bytes()
    segmenter = Mock(samplerate=1000, cluster_codebook={"song": 0}, default_segmentation_config={"spec_time_step": 0.01})
    segmenter.segment.return_value = {"cluster": ["song"], "onset": [0.6], "offset": [0.8]}
    load = Mock(return_value=segmenter)
    monkeypatch.setattr(api, "_whisper_segmenter", load)
    reports = []
    monkeypatch.setattr(results, "print_evaluation_report", reports.append)
    cfg = Config(mode="predict", data_dir=str(tmp_path), checkpoint="whisperseg-aer:tiny-ms", evaluate=True)
    with pytest.raises(ValueError, match="overwrite"):
        api.predict(cfg, verbose=True)
    assert not (tmp_path / "unlabeled_annotations.csv").exists()
    assert reference.read_bytes() == original
    load.reset_mock()
    paths = api.predict(cfg, output_dir=str(tmp_path / "out"), verbose=True)
    assert len(paths) == 2
    assert segmenter.segment.call_count == 2 and load.call_count == 1
    assert reports[0].summary == {"evaluated_file_count": 1, "skipped_file_count": 1}
    assert reports[0].syllable_matrix[0, 0] == 0
    assert reference.read_bytes() == original


@pytest.mark.parametrize("within", [True, False])
def test_saved_split_reused_despite_seed_and_folder_changes(tmp_path, within):
    for i in range(10):
        recording(tmp_path, str(i))
    args = dict(data_dir=str(tmp_path), num_time_steps=100, chunk_stride=50, num_workers=0, persistent_workers=False)
    initial = audio_dir.AudioDirDataModule(**args, split_seed=1, split_within_files=within)
    manifest = initial.split_manifest()
    recording(tmp_path, "new")
    restored = audio_dir.AudioDirDataModule(**args, split_seed=2, saved_splits=manifest)
    assert restored.split_manifest() == manifest
    assert manifest["test"]
    assert isinstance(api._load_stage_dataloader(restored, "train").sampler, SequentialSampler)
    for name, intervals in manifest["test"].items():
        for start, stop, _ in intervals:
            assert all(b <= start or a >= stop for a, b, _ in manifest["train"].get(name, []))
    (tmp_path / next(iter(manifest["test"]))).unlink()
    with pytest.raises(ValueError, match="Missing annotated recording"):
        audio_dir.AudioDirDataModule(**args, saved_splits=manifest)


def test_whisperseg_infers_only_held_out_samples(tmp_path, monkeypatch):
    path = recording(tmp_path)
    manifest = {}
    records = datautils.build_vocalseg_clip_records(
        [path], [tmp_path / "clip_annotations.csv"], cluster_codebook={"song": 0}, total_spec_columns=100,
        default_config={"sr": 1000, "input_sr": 1000, "frequency_scale": 1.0, "spec_time_step": 0.001,
                        "min_frequency": 0, "max_frequency": 400},
        validation_fraction=0.2, test_fraction=0.2, split_manifest=manifest,
    )
    for name, split_records in zip(("train", "val", "test"), records, strict=True):
        assert manifest[name][str(path)] == [[split_records[0].interval_start_sample, split_records[0].interval_stop_sample, 1000]]
    saved = {name: {path.name: rows[str(path)]} for name, rows in manifest.items()}
    segmenter = Mock(samplerate=1000, cluster_codebook={"song": 0}, default_segmentation_config={"spec_time_step": 0.01})
    segmenter.segment.return_value = {"cluster": ["song"], "onset": [0.01], "offset": [0.10]}
    monkeypatch.setattr(api, "_whisper_segmenter", lambda *a, **k: segmenter)
    config = Config(mode="predict", data_dir=str(tmp_path), checkpoint="fake", evaluate=True, split="test", output_dir="")
    predictions = api._predict_whisperseg(config, audio=None, samplerate=None, verbose=True, splits=saved)
    start, stop, rate = saved["test"][path.name][0]
    assert len(segmenter.segment.call_args.args[0]) == stop - start
    assert predictions.iloc[0].start_seconds == pytest.approx(start / rate + 0.01)


def test_native_scoring_ignores_unreviewed_frames_and_new_sidecars(tmp_path):
    recording(tmp_path, labels="annotation_start,0,0\nsong,0.1,0.2\nannotation_end,0.5,0.5")
    recording(tmp_path, "other", labels=None)
    module = audio_dir.AudioDirDataModule(data_dir=str(tmp_path), num_time_steps=1000, hop_s=0.01)
    dataset = module.predict_dataloader().dataset
    recording(tmp_path, "other")
    probabilities = np.zeros((100, 2), dtype=np.float32)
    probabilities[:, 0] = 1
    probabilities[10:20] = probabilities[60:70] = [0, 1]
    result = results.evaluate_file_predictions(
        dataset=dataset, chunk_probabilities=[probabilities] * 2,
        context=results.PredictionResultContext(["noise", "song"], None, 100, 0, 0, 0.01),
    )
    assert result.summary == {"evaluated_file_count": 1, "skipped_file_count": 1}
    np.testing.assert_array_equal(result.dense_matrix, np.eye(2))
    assert result.syllable_matrix[0, 0] == 1
    assert result.syllable_wer == 0


def test_indexed_targets_match_long_overlapping_and_point_events():
    annotations = pd.DataFrame({"start_seconds": [0.501, 0.01, 0.199, 0.13],
                                "stop_seconds": [0.501, 0.92, 0.199, 0.26],
                                "name": ["pulse", "call", "pulse", "song"]})
    index = audio_dir.AnnotationIndex(annotations, 0.004)
    for start in range(0, 1000, 100):
        args = (["noise", "pulse", "call", "song"], start, start + 100, 1000, 1, 100, 0.004)
        np.testing.assert_array_equal(audio_dir.dense_targets(index, *args), audio_dir.dense_targets(annotations, *args))


def test_explicit_defaults_override_checkpoint_and_legacy_merge():
    cfg = cli.parse_command_config(["predict", "--data-dir", "folder", "--checkpoint", "m.ckpt", "--event-threshold", "0.5"])
    rt = api.PredictRuntime(1000, 0.001, 100, 50, ["noise", "pulse"], None, event_threshold=0.81, fill_gap_ms=3)
    context = api._prediction_result_context(cfg, rt)
    assert context.event_threshold == 0.5
    assert context.fill_gap_seconds == 0.003
    assert Config.from_mapping({"merge": True}).existing_annotations == "merge"


def test_ambiguous_labels_rejected_by_both_backends(tmp_path):
    recording(tmp_path)
    (tmp_path / "clip.csv").write_text("name,start_seconds,stop_seconds\nother,0.3,0.4\n")
    with pytest.raises(ValueError, match="Multiple annotation files"):
        audio_dir.AudioDirDataModule(data_dir=str(tmp_path))
    with pytest.raises(ValueError, match="Multiple annotation files"):
        datautils.get_audio_and_label_paths(tmp_path)


def test_predict_yaml_keeps_inherited_and_explicit_settings_distinct(tmp_path):
    path = tmp_path / "predict.yaml"
    cfg = Config(mode="predict", checkpoint="model.ckpt", output_dir="", event_threshold=0.5)
    save_config(cfg, path)
    loaded = Config.from_config_sources([str(path)])
    assert "fill_gap_ms" in loaded._default_fields
    assert "event_threshold" not in loaded._default_fields
    assert loaded.output_dir == ""


def test_clip_crossing_calls_and_assign_boundary_points_once():
    annotations = pd.DataFrame({"start_seconds": [0.3, 0.5], "stop_seconds": [0.7, 0.5], "name": ["call", "pulse"]})
    before = audio_dir._annotations_clipped_to_intervals(annotations, [(0, 0.5)])
    after = audio_dir._annotations_clipped_to_intervals(annotations, [(0.5, 1)])
    assert before.name.tolist() == ["call"]
    assert before.stop_seconds.tolist() == [0.5]
    assert after.name.tolist() == ["call", "pulse"]
    assert after.start_seconds.tolist() == [0.5, 0.5]


def test_checkpoint_without_saved_split_warns():
    with pytest.warns(RuntimeWarning, match="no saved split"):
        assert api._evaluation_splits(Config(mode="predict", split="test"), None) is None
