from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import threading
import warnings

import lightning as L
import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table
import torch
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint, TQDMProgressBar
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm.auto import tqdm

from .whisperseg.catalog import MODEL_OPTIONS, resolve_model_checkpoint
from .config import Config, SplitName
from .data import (
    AudioDirDataModule,
    audio_file_info,
    iter_audio_candidate_paths,
    load_audio_array,
    resolve_training_data_dir,
)
from .data.training_store import TrainingStoreDataModule, training_store_info
from .data.audio_dir import (
    _annotations_clipped_to_intervals,
    _compute_chunk_starts,
    scan_recordings,
    _whisper_normalize_audio_array,
    _normalize_chunk,
    _resample_audio_array,
    _resolve_chunk_stride,
)
from .das_legacy import is_legacy_model_source, load_legacy_predictor
from .models import DASModel
from .models.frontends import frontend_hop_seconds, normalize_frontend_config
from . import prediction_results
from .prediction_results import (
    PredictionResultContext,
)
from .progress import TrainingLogProgress

ConfigLike = Config | Mapping[str, object] | None
RawAudioLike = np.ndarray | list[float] | list[np.ndarray] | tuple[np.ndarray, ...]


@dataclass
class PredictRuntime:
    sr: float
    hop_seconds: float
    num_time_steps: int
    chunk_stride: int | None
    class_names: list[str]
    class_types: list[str] | None
    batch_size: int | None = None
    fill_gap_ms: float | None = None
    min_syllable_ms: float | None = None
    segment_threshold_low: float | None = None
    segment_threshold_high: float | None = None
    event_threshold: float | None = None
    event_dist_min_ms: float | None = None
    event_dist_max_ms: float | None = None
    syllable_postprocessor: str | None = None
    legacy_data_padding: int = 0
    splits: dict | None = None


@dataclass
class TrainingRuntime:
    input_num_channels: int
    num_time_steps: int
    chunk_stride: int | None


@dataclass
class InferenceRuntime:
    model: object
    runtime: PredictRuntime
    datamodule: AudioDirDataModule
    trainer: object
    device: torch.device
    context: PredictionResultContext


class _RawAudioDataset(Dataset):
    def __init__(
        self,
        *,
        audio_arrays: list[np.ndarray],
        samplerate: int,
        num_time_steps: int,
        chunk_stride: int | None,
        hop_s: float,
        class_names: list[str],
    ):
        self.audio_arrays = [_normalize_raw_audio_array(audio) for audio in audio_arrays]
        self.audio_files = [f"audio_{idx}" for idx in range(len(self.audio_arrays))]
        self.samplerate = int(samplerate)
        self.num_time_steps = int(num_time_steps)
        self.chunk_stride = _resolve_chunk_stride(self.num_time_steps, chunk_stride)
        self.hop_s = float(hop_s)
        self.class_names = list(class_names)

        self.nb_samples_in_file = np.array([len(audio) for audio in self.audio_arrays], dtype=np.int64)
        self.samplerate_per_file = np.full(len(self.audio_arrays), self.samplerate, dtype=np.int64)
        self.file_chunk_starts = [
            _compute_chunk_starts(int(num_samples), self.num_time_steps, self.chunk_stride)
            for num_samples in self.nb_samples_in_file
        ]
        self.nb_chunks_in_file = np.array([len(starts) for starts in self.file_chunk_starts], dtype=np.int64)
        self.chunk_borders = np.concatenate(([0], np.cumsum(self.nb_chunks_in_file)))
        self.nb_total = int(self.nb_chunks_in_file.sum())

        if self.nb_total > 0:
            self.chunk_file_indices = np.concatenate(
                [
                    np.full(len(starts), file_idx, dtype=np.int64)
                    for file_idx, starts in enumerate(self.file_chunk_starts)
                    if len(starts) > 0
                ]
            )
            self.chunk_start_samples = np.concatenate([starts for starts in self.file_chunk_starts if len(starts) > 0])
            self.chunk_input_lengths = np.array(
                [
                    min(self.num_time_steps, max(int(self.nb_samples_in_file[file_idx]) - int(start), 0))
                    for file_idx, starts in enumerate(self.file_chunk_starts)
                    for start in starts
                ],
                dtype=np.int64,
            )
        else:
            self.chunk_file_indices = np.zeros((0,), dtype=np.int64)
            self.chunk_start_samples = np.zeros((0,), dtype=np.int64)
            self.chunk_input_lengths = np.zeros((0,), dtype=np.int64)

    def __len__(self):
        return self.nb_total

    def __getitem__(self, idx):
        file_idx = int(self.chunk_file_indices[idx])
        start = int(self.chunk_start_samples[idx])
        input_length = int(self.chunk_input_lengths[idx])
        chunk = self.audio_arrays[file_idx][start : start + self.num_time_steps]
        return _normalize_chunk(chunk, self.num_time_steps), input_length


class _StopOnEventCallback(Callback):
    def __init__(self, stop_event: threading.Event, *, verbose: bool):
        super().__init__()
        self.stop_event = stop_event
        self.verbose = verbose
        self._logged = False

    def _request_stop(self, trainer) -> None:
        if not self.stop_event.is_set():
            return
        if self.verbose and not self._logged:
            print("Cancellation requested. Stopping training after the current step.")
            self._logged = True
        trainer.should_stop = True

    def on_fit_start(self, trainer, pl_module) -> None:
        del pl_module
        self._request_stop(trainer)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        del pl_module
        self._request_stop(trainer)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        del pl_module, batch, batch_idx
        self._request_stop(trainer)

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0) -> None:
        del pl_module, batch, batch_idx, dataloader_idx
        self._request_stop(trainer)


class _PredictionFileProgressCallback(Callback):
    def __init__(self, chunk_borders, batch_size: int):
        super().__init__()
        self.chunk_borders = np.asarray(chunk_borders[1:])
        self.batch_size = int(batch_size)
        self.progress = None

    def on_predict_start(self, trainer, pl_module) -> None:
        del pl_module
        if trainer.is_global_zero:
            self.progress = tqdm(total=len(self.chunk_borders), desc="Predicting files", unit="file")

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx: int, dataloader_idx: int = 0) -> None:
        del trainer, pl_module, outputs, batch, dataloader_idx
        if self.progress is not None:
            completed = int(np.searchsorted(self.chunk_borders, (batch_idx + 1) * self.batch_size, side="right"))
            self.progress.update(completed - self.progress.n)

    def on_predict_end(self, trainer, pl_module) -> None:
        del trainer, pl_module
        if self.progress is not None:
            self.progress.update(self.progress.total - self.progress.n)
            self.progress.close()


def _print_prediction_summary(annotations: pd.DataFrame | list[pd.DataFrame]) -> None:
    frames = [annotations] if isinstance(annotations, pd.DataFrame) else list(annotations)
    counts = Counter(str(name) for frame in frames if "name" in frame.columns for name in frame["name"].dropna())
    total = sum(counts.values())
    print("Prediction summary:")
    print(f"Total instances: {total}")
    for name in sorted(counts):
        print(f"{name}: {counts[name]}")


class _EpochLogCallback(Callback):
    def _has_validation(self, trainer) -> bool:
        num_val_batches = getattr(trainer, "num_val_batches", 0)
        if isinstance(num_val_batches, int):
            return num_val_batches > 0
        try:
            return sum(int(value) for value in num_val_batches) > 0
        except TypeError:
            return bool(num_val_batches)

    def _format_metric(self, value) -> str:
        if hasattr(value, "item"):
            value = value.item()
        return f"{float(value):.4f}"

    def _summary_text(self, trainer) -> str:
        callback_metrics = getattr(trainer, "callback_metrics", {})
        parts = []
        for name in ("train_loss", "val_loss", "val_acc", "lr"):
            if name in callback_metrics:
                parts.append(f"{name}={self._format_metric(callback_metrics[name])}")
        return ", ".join(parts)

    def on_train_epoch_start(self, trainer, pl_module) -> None:
        del pl_module
        current_epoch = int(trainer.current_epoch) + 1
        max_epochs = int(getattr(trainer, "max_epochs", 0) or 0)
        print(f"Epoch {current_epoch}/{max_epochs}" if max_epochs > 0 else f"Epoch {current_epoch}")

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        del pl_module
        if getattr(trainer, "sanity_checking", False) or self._has_validation(trainer):
            return
        summary = self._summary_text(trainer)
        if summary:
            print(f"Epoch {int(trainer.current_epoch) + 1} complete: {summary}")

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        del pl_module
        if getattr(trainer, "sanity_checking", False):
            return
        summary = self._summary_text(trainer)
        if summary:
            print(f"Epoch {int(trainer.current_epoch) + 1} complete: {summary}")


def _checkpoint_class_names(model) -> list[str]:
    class_names = model.hparams.get("class_names")
    if class_names is None:
        return [f"class_{idx}" for idx in range(model.num_classes)]
    return list(class_names)


def _training_start_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _checkpoint_filename(prefix: str | None, timestamp: str) -> str:
    prefix_text = f"{prefix.strip()}_" if prefix else ""
    return f"{prefix_text}{timestamp}_model"


def _normalize_raw_audio_array(audio) -> np.ndarray:
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim == 1:
        return array
    if array.ndim != 2:
        raise ValueError(f"Expected raw audio with 1 or 2 dimensions, got shape {array.shape}.")
    if array.shape[0] <= 32 < array.shape[1]:
        return array.T
    return array


def _resample_raw_audio_array(audio, source_samplerate: int, target_samplerate: int) -> np.ndarray:
    array = _normalize_raw_audio_array(audio)
    return _resample_audio_array(array, int(source_samplerate), int(target_samplerate), axis=0)


def _format_samplerate(samplerate: float) -> str:
    samplerate = float(samplerate)
    if samplerate.is_integer():
        return f"{int(samplerate)} Hz"
    return f"{samplerate:g} Hz"


def _log_prediction_samplerates(source_samplerates, model_samplerate: float) -> None:
    rates = sorted({int(round(float(rate))) for rate in source_samplerates})
    if not rates:
        return
    source_text = ", ".join(_format_samplerate(rate) for rate in rates)
    model_text = _format_samplerate(model_samplerate)
    model_rate = int(round(float(model_samplerate)))
    action = "resampling to model rate" if any(rate != model_rate for rate in rates) else "no resampling needed"
    label = "Audio sample rate" if len(rates) == 1 else "Audio sample rates"
    print(f"{label}: {source_text}; model sample rate: {model_text}; {action}.")


def _raw_audio_inputs(audio) -> tuple[list[np.ndarray], bool]:
    if isinstance(audio, (list, tuple)) and audio and all(hasattr(item, "shape") for item in audio):
        if all(np.asarray(item).ndim in (1, 2) for item in audio):
            return [np.asarray(item, dtype=np.float32) for item in audio], False
    return [np.asarray(audio, dtype=np.float32)], True


def _whisper_prediction_to_dataframe(prediction: dict, *, filename: str | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "name": [str(value) for value in prediction.get("cluster", [])],
            "start_seconds": [float(value) for value in prediction.get("onset", [])],
            "stop_seconds": [float(value) for value in prediction.get("offset", [])],
        }
    )
    if filename is not None:
        frame.insert(0, "filename", filename)
    return frame


def _whisper_effective_samplerate(samplerate: int, frequency_scale: float) -> int:
    if samplerate <= 0:
        raise ValueError("samplerate must be positive.")
    scaled = int(round(samplerate * frequency_scale))
    if scaled <= 0:
        raise ValueError("frequency_scale produces an effective samplerate below 1 Hz.")
    return scaled


def _whisper_model_samplerate(segmenter) -> int | None:
    value = getattr(segmenter, "samplerate", None)
    if value is None:
        value = getattr(segmenter, "default_segmentation_config", {}).get("sr")
    if value is None:
        return None
    return int(round(float(value)))


def _whisper_scale_prediction_time(frame: pd.DataFrame, scale: float) -> pd.DataFrame:
    if scale == 1.0:
        return frame
    scaled = frame.copy()
    scaled["start_seconds"] = scaled["start_seconds"] * scale
    scaled["stop_seconds"] = scaled["stop_seconds"] * scale
    return scaled


def _whisper_audio_paths(
    data_dir: str,
    *,
    audio_dataset: str | None = None,
    data_samplerate_hz: float | None = None,
) -> list[Path]:
    data_path = Path(data_dir).expanduser()
    if not data_path.exists():
        raise ValueError(f"data_dir '{data_dir}' is neither a file nor a directory.")
    paths = []
    for path in iter_audio_candidate_paths(data_path):
        try:
            audio_file_info(path, audio_dataset=audio_dataset, data_samplerate_hz=data_samplerate_hz)
        except Exception:
            continue
        paths.append(path)
    if not paths:
        raise ValueError(f"No readable audio files found in data_dir '{data_dir}'.")
    return paths


def _whisper_audio_paths_for_config(config: Config) -> list[Path]:
    return _whisper_audio_paths(
        config.data_dir, audio_dataset=config.audio_dataset, data_samplerate_hz=config.data_samplerate_hz
    )


def _resolve_whisper_device(accelerator: str) -> str:
    if accelerator not in {"auto", "tpu"}:
        return accelerator
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _whisper_segmenter(config: Config, *, verbose: bool = False):
    checkpoint = resolve_model_checkpoint(config.checkpoint, verbose=verbose)
    device = _resolve_whisper_device(str(config.accelerator))
    if verbose:
        print(f"Loading model {config.checkpoint} on {device}.", flush=True)

    from .whisperseg.model import WhisperSegmenter

    return WhisperSegmenter(checkpoint, device=device)


def _whisper_segment_audio(
    segmenter, config: Config, audio, samplerate: int, *, filename: str | None = None, verbose: bool = False
) -> pd.DataFrame:
    frequency_scale = (
        float(config.frequency_scale)
        if config.frequency_scale is not None
        else float(getattr(segmenter, "default_segmentation_config", {}).get("frequency_scale", 1.0))
    )
    if frequency_scale <= 0:
        raise ValueError("frequency_scale must be positive.")
    original_sr = int(samplerate)
    model_sr = _whisper_model_samplerate(segmenter)
    if model_sr is None:
        model_input_sr = original_sr
        effective_sr = _whisper_effective_samplerate(original_sr, frequency_scale)
    else:
        model_input_sr = _whisper_effective_samplerate(model_sr, 1.0 / frequency_scale)
        effective_sr = model_sr
    normalized_audio = _whisper_normalize_audio_array(audio)
    if model_input_sr != original_sr:
        normalized_audio = _resample_raw_audio_array(normalized_audio, original_sr, model_input_sr)
    time_scale = effective_sr / model_input_sr
    prediction = segmenter.segment(
        normalized_audio,
        effective_sr,
        min_frequency=config.min_frequency,
        spec_time_step=config.spec_time_step,
        max_length=int(config.generation_max_length),
        batch_size=int(config.batch_size),
        num_trials=int(config.num_trials),
        num_beams=int(config.num_beams),
        top_k=int(config.top_k),
        top_p=float(config.top_p),
        length_penalty=float(config.length_penalty),
        show_progress=verbose,
    )
    frame = _whisper_prediction_to_dataframe(prediction, filename=filename)
    return _whisper_scale_prediction_time(frame, time_scale)


def _evaluation_splits(config, splits):
    if not config.split:
        return None
    if splits is None:
        warnings.warn(
            "This checkpoint has no saved split. A new split may include recordings used for training. "
            "For independent scores, evaluate a held-out folder without --split.",
            RuntimeWarning, stacklevel=3,
        )
    return splits


def _build_whisperseg_report_datamodule(config: Config, data_dir: str | Path, *, splits=None) -> AudioDirDataModule:
    return AudioDirDataModule(
        data_dir=data_dir,
        batch_size=int(config.batch_size),
        num_time_steps=int(config.num_time_steps),
        val_ratio=float(config.validation_fraction),
        test_ratio=float(config.test_fraction),
        split_within_files=bool(config.split_within_files),
        min_annotation_duration_s=float(config.min_annotation_duration_ms) / 1000.0,
        ignore_class_names=bool(config.ignore_class_names),
        include_labels=config.include_labels,
        num_workers=0,
        persistent_workers=False,
        audio_dataset=config.audio_dataset,
        data_samplerate_hz=config.data_samplerate_hz,
        split_seed=config.seed,
        saved_splits=_evaluation_splits(config, splits),
    )


def _whisperseg_report_frame_rate_hz(config: Config, segmenter) -> float:
    spec_time_step = config.spec_time_step
    if spec_time_step is None:
        spec_time_step = getattr(segmenter, "default_segmentation_config", {}).get("spec_time_step", None)
    if spec_time_step is None:
        spec_time_step = 0.0025
    spec_time_step = float(spec_time_step)
    if spec_time_step <= 0:
        raise ValueError("spec_time_step must be positive for WhisperSeg evaluation.")
    return 1.0 / spec_time_step


def _whisperseg_report_class_names(
    segmenter, annotation_tables: list[pd.DataFrame], prediction_tables: list[pd.DataFrame]
) -> list[str]:
    codebook = getattr(segmenter, "cluster_codebook", {}) or {}
    ordered_names = [
        str(name) for name, _cluster_id in sorted(codebook.items(), key=lambda item: int(item[1])) if str(name) != "noise"
    ]
    seen = set(ordered_names)
    for table in [*annotation_tables, *prediction_tables]:
        for name in table.get("name", pd.Series(dtype=str)).dropna().map(str):
            if name != "noise" and name not in seen:
                ordered_names.append(name)
                seen.add(name)
    if not ordered_names:
        ordered_names.append("Vocal")
    return ["noise", *ordered_names]


def _whisperseg_report_annotation_table(annotations: pd.DataFrame, *, ignore_class_names: bool) -> pd.DataFrame:
    table = annotations.copy()
    if ignore_class_names and "name" in table.columns:
        table["name"] = "Vocal"
    return table


def _annotation_table_to_probabilities(
    annotation_table: pd.DataFrame,
    *,
    class_names: list[str],
    frame_count: int,
    frame_rate_hz: float,
) -> np.ndarray:
    probabilities = np.zeros((max(int(frame_count), 0), len(class_names)), dtype=np.float32)
    if probabilities.shape[0] == 0:
        return probabilities
    probabilities[:, 0] = 1.0
    name_to_index = {str(name): index for index, name in enumerate(class_names)}
    for row in prediction_results.load_reference_syllables(annotation_file=annotation_table, class_names=class_names):
        label_index = name_to_index[str(row["name"])]
        start_frame = max(int(np.floor(float(row["start_seconds"]) * frame_rate_hz)), 0)
        stop_frame = min(int(np.ceil(float(row["stop_seconds"]) * frame_rate_hz)), probabilities.shape[0])
        if stop_frame > start_frame:
            probabilities[start_frame:stop_frame, :] = 0.0
            probabilities[start_frame:stop_frame, label_index] = 1.0
    return probabilities


def _print_whisperseg_evaluation_report(config, *, segmenter, datamodule, predictions, intervals):
    if config.split is None:
        paths, tables = datamodule.annotated_audio_files, datamodule.annotations
    else:
        subset = datamodule.subsets[config.split]
        paths, tables = subset["audio"], subset["annotation_tables"]
    references = {
        path.resolve(): _whisperseg_report_annotation_table(table, ignore_class_names=config.ignore_class_names)
        for path, table in zip(paths, tables, strict=True) if path.resolve() in predictions
    }
    classes = _whisperseg_report_class_names(segmenter, list(references.values()), [predictions[p] for p in references])
    rate = _whisperseg_report_frame_rate_hz(config, segmenter)
    entries = []
    for path, reference in references.items():
        frame = predictions[path]
        info = datamodule.audio_file_info_by_path[path]
        probabilities = _annotation_table_to_probabilities(
            frame, class_names=classes, frame_count=int(np.ceil(info["frames"] * rate / info["samplerate"])),
            frame_rate_hz=rate,
        )
        entries.append((path, reference, probabilities, frame))
    report = prediction_results.evaluate_tables(
        entries, classes, rate, config.syllable_tolerance_ms / 1000, intervals=intervals, file_count=len(predictions)
    )
    prediction_results.print_evaluation_report(report)
    return report.summary


def _train_whisperseg(
    config: Config,
    *,
    verbose: bool,
    stop_event: threading.Event | None,
    emit_epoch_logs: bool,
) -> str:
    from .whisperseg.train import train as train_whisperseg

    _seed_if_requested(config, verbose=verbose)
    data_dir = resolve_training_data_dir(config.data_dir)
    training_started_at = _training_start_timestamp()
    if verbose:
        print("Training starts.")
    metadata = _whisperseg_checkpoint_metadata(config=config, timestamp=training_started_at)
    checkpoint_path = train_whisperseg(
        model_folder=config.output_dir,
        train_dataset_folder=data_dir,
        initial_model_path=resolve_model_checkpoint(config.initial_model),
        device="auto" if config.accelerator == "tpu" else str(config.accelerator),
        n_device=int(config.num_devices or 1),
        num_epochs=int(config.num_epochs),
        validation_fraction=float(config.validation_fraction),
        test_fraction=float(config.test_fraction),
        max_length=int(config.max_length),
        total_spec_columns=int(config.total_spec_columns),
        batch_size=int(config.batch_size),
        learning_rate=float(config.learning_rate),
        training_method=config.whisperseg_training_method,
        save_resumable_checkpoint=bool(config.save_resumable_checkpoint),
        accumulate_grad_batches=int(config.accumulate_grad_batches),
        linear_lr_schedule=bool(config.linear_lr_schedule),
        reduce_lr=bool(config.reduce_lr),
        reduce_lr_patience=int(config.reduce_lr_patience),
        reduce_lr_factor=float(config.reduce_lr_factor),
        reduce_lr_min=float(config.reduce_lr_min),
        early_stopping=bool(config.early_stopping),
        early_stopping_patience=int(config.early_stopping_patience),
        seed=config.seed,
        weight_decay=float(config.weight_decay),
        warmup_steps=int(config.warmup_steps),
        freeze_encoder=bool(config.freeze_encoder),
        unfreeze_encoder_after=int(config.unfreeze_encoder_after),
        encoder_dropout=float(config.encoder_dropout),
        decoder_dropout=float(config.decoder_dropout),
        num_workers=int(config.num_workers),
        ignore_class_names=bool(config.ignore_class_names),
        include_labels=config.include_labels,
        audio_dataset=config.audio_dataset,
        data_samplerate_hz=config.data_samplerate_hz,
        max_num_steps_per_epoch=config.max_num_steps_per_epoch,
        min_frequency=config.min_frequency,
        frequency_scale=1.0 if config.frequency_scale is None else float(config.frequency_scale),
        spec_time_step=config.spec_time_step,
        stop_event=stop_event,
        emit_epoch_logs=emit_epoch_logs and verbose,
        verbose=verbose,
        checkpoint_filename=_checkpoint_filename(config.checkpoint_prefix, training_started_at),
        checkpoint_metadata=metadata,
    )
    if verbose:
        print(f"Training ended: checkpoint={checkpoint_path}")
    if verbose and metadata["splits"]["test"] and not (stop_event and stop_event.is_set()):
        _predict_whisperseg(
            config.copy(mode="predict", checkpoint=str(checkpoint_path), output_dir="", evaluate=True, split="test"),
            audio=None, samplerate=None, verbose=True, stop_event=stop_event, splits=metadata["splits"],
        )
    return str(checkpoint_path)


def _predict_whisperseg(
    config: Config,
    *,
    audio: RawAudioLike | None,
    samplerate: int | None,
    verbose: bool,
    stop_event: threading.Event | None = None,
    splits=None,
) -> list[str] | pd.DataFrame:
    """Run WhisperSeg on recordings or in-memory audio and return DAS annotations."""
    if not config.checkpoint:
        raise ValueError("Provide checkpoint for prediction.")

    _seed_if_requested(config, verbose=verbose)
    segmenter = _whisper_segmenter(config, verbose=verbose)
    model_samplerate = _whisper_model_samplerate(segmenter)
    if audio is not None:
        if config.evaluate:
            raise ValueError("Evaluation is only supported for data_dir prediction.")
        if samplerate is None:
            raise ValueError("samplerate is required when predicting from raw audio.")
        if verbose:
            _log_prediction_samplerates([int(samplerate)], model_samplerate or int(samplerate))
            print("Predicting audio.", flush=True)
        frame = _whisper_segment_audio(segmenter, config, audio, int(samplerate), verbose=verbose)
        if verbose:
            _print_prediction_summary(frame)
        return frame

    if not config.data_dir:
        raise ValueError("Provide data_dir for prediction.")
    write_outputs = config.output_dir != ""
    output_dir = Path(config.output_dir).expanduser() if config.output_dir else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    written_files: list[str] = []
    source_samplerates = []
    if verbose:
        print(f"Finding audio in {config.data_dir}.", flush=True)
    intervals = {}
    if config.evaluate:
        if config.split and splits is None and Path(config.checkpoint).is_file():
            splits = _load_checkpoint_metadata(config.checkpoint).get("splits")
        report_datamodule = _build_whisperseg_report_datamodule(
            config, resolve_training_data_dir(config.data_dir), splits=splits
        )
        intervals = report_datamodule.reviewed_intervals(config.split)
        paths = report_datamodule.subsets[config.split]["audio"] if config.split else report_datamodule.all_audio_files
        audio_paths = _pending_prediction_audio_paths(config, paths, report_datamodule.reference_paths)
        if not intervals or (audio_paths and not any(path.resolve() in intervals for path in audio_paths)):
            raise ValueError("Evaluation requires at least one annotated audio file.")
    else:
        audio_paths = _pending_prediction_audio_paths(config, _whisper_audio_paths_for_config(config))
    if verbose:
        if not audio_paths:
            print("Skipping audio with existing annotations.", flush=True)
        elif len(audio_paths) > 1:
            action = "Predicting and writing annotations for" if write_outputs else "Predicting"
            print(f"{action} {len(audio_paths)} audio files.", flush=True)
    for audio_path in tqdm(
        audio_paths,
        desc="Predicting files",
        unit="file",
        disable=not verbose or len(audio_paths) < 2,
    ):
        if stop_event is not None and stop_event.is_set():
            break
        if verbose and len(audio_paths) == 1:
            print(f"Reading audio from {audio_path}.", flush=True)
        audio_data, sr = load_audio_array(
            audio_path,
            audio_dataset=config.audio_dataset,
            data_samplerate_hz=config.data_samplerate_hz,
        )
        audio_data = _whisper_normalize_audio_array(audio_data)
        source_samplerates.append(int(sr))
        if verbose and len(audio_paths) == 1:
            print(f"Predicting {audio_path.name}.", flush=True)
        if config.evaluate and config.split:
            # Never give the model the adjacent training audio when testing a held-out interval.
            parts = []
            for start, stop in intervals[audio_path.resolve()]:
                clip = audio_data[round(start * sr):round(stop * sr)]
                part = _whisper_segment_audio(segmenter, config, clip, int(sr), filename=audio_path.name, verbose=verbose)
                part[["start_seconds", "stop_seconds"]] += start
                parts.append(_annotations_clipped_to_intervals(part, [(start, stop)]))
            frame = pd.concat(parts, ignore_index=True)
        else:
            frame = _whisper_segment_audio(segmenter, config, audio_data, int(sr), filename=audio_path.name, verbose=verbose)
        frames.append(frame)
        if write_outputs:
            output_path = prediction_results.prediction_output_path(
                audio_path,
                output_dir=output_dir,
                output_suffix=str(config.output_suffix),
            )
            if config.existing_annotations == "skip" and output_path.exists():
                continue
            if verbose and len(audio_paths) == 1:
                print(f"Writing annotations to {output_path}.", flush=True)
            prediction_results.write_annotation_file(
                output_path,
                frame.drop(columns=["filename"], errors="ignore"),
                merge=config.existing_annotations == "merge",
            )
            written_files.append(str(output_path))

    result: list[str] | pd.DataFrame
    if write_outputs:
        result = written_files
    else:
        result = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=["filename", "name", "start_seconds", "stop_seconds"])
        )
    if verbose:
        log_model_samplerate = model_samplerate or (source_samplerates[0] if source_samplerates else 0)
        _log_prediction_samplerates(source_samplerates, log_model_samplerate)
        if config.evaluate and frames and not (stop_event and stop_event.is_set()):
            print("Evaluating.", flush=True)
            _print_whisperseg_evaluation_report(
                config, segmenter=segmenter, datamodule=report_datamodule, intervals=intervals,
                predictions={path.resolve(): frame for path, frame in zip(audio_paths, frames, strict=True)},
            )
        else:
            _print_prediction_summary(frames)
    return result


def _is_whisperseg_predict_checkpoint(source: str) -> bool:
    if not source:
        return False
    path = Path(source).expanduser()
    if not path.is_file() or path.suffix != ".ckpt":
        return False
    try:
        metadata = _load_checkpoint_metadata(str(path))
    except Exception:
        return False
    if metadata.get("backend") != "whisperseg":
        return False

    from .whisperseg.model import is_model_checkpoint_path

    return is_model_checkpoint_path(path)


def _is_whisperseg_predict_source(source: str) -> bool:
    return source in MODEL_OPTIONS or _is_whisperseg_predict_checkpoint(source)


def _predict_checkpoint_metadata(
    *,
    config: Config,
    num_time_steps: int,
    chunk_stride: int | None,
    timestamp: str,
) -> dict[str, object]:
    return {
        "version": 1,
        "predict": {
            "num_time_steps": int(num_time_steps),
            "chunk_stride": None if chunk_stride is None else int(chunk_stride),
            "batch_size": int(config.batch_size),
            "fill_gap_ms": float(config.fill_gap_ms),
            "min_syllable_ms": float(config.min_syllable_ms),
            "segment_threshold_low": float(config.segment_threshold_low),
            "segment_threshold_high": float(config.segment_threshold_high),
            "event_threshold": float(config.event_threshold),
            "event_dist_min_ms": float(config.event_dist_min_ms),
            "event_dist_max_ms": None if config.event_dist_max_ms is None else float(config.event_dist_max_ms),
            "syllable_postprocessor": str(config.syllable_postprocessor),
        },
        "train": {
            "started_at": timestamp,
            "checkpoint_prefix": config.checkpoint_prefix,
            "initial_model": None,
            "freeze_encoder": bool(config.freeze_encoder),
        },
    }


def _whisperseg_checkpoint_metadata(
    *,
    config: Config,
    timestamp: str,
) -> dict[str, object]:
    return {
        "version": 1,
        "backend": "whisperseg",
        "train": {
            "started_at": timestamp,
            "checkpoint_prefix": config.checkpoint_prefix,
            "initial_model": config.initial_model,
            "whisperseg_training_method": config.whisperseg_training_method,
            "accumulate_grad_batches": config.accumulate_grad_batches,
            "freeze_encoder": bool(config.freeze_encoder),
            "unfreeze_encoder_after": int(config.unfreeze_encoder_after),
            "linear_lr_schedule": bool(config.linear_lr_schedule),
            "reduce_lr": bool(config.reduce_lr),
            "reduce_lr_patience": int(config.reduce_lr_patience),
            "reduce_lr_factor": float(config.reduce_lr_factor),
            "reduce_lr_min": float(config.reduce_lr_min),
            "early_stopping": bool(config.early_stopping),
            "early_stopping_patience": int(config.early_stopping_patience),
            "weight_decay": float(config.weight_decay),
            "warmup_steps": int(config.warmup_steps),
        },
    }


def _load_checkpoint_metadata(source: str) -> dict[str, object]:
    checkpoint = torch.load(source, map_location="cpu", mmap=True)
    metadata = checkpoint.get("das")
    return metadata if isinstance(metadata, dict) else {}


def _build_train_datamodule(
    config: Config,
) -> tuple[AudioDirDataModule | TrainingStoreDataModule, float, bool]:
    num_workers = int(config.num_workers)
    frontend_config = config.frontend_mapping(include_raw_num_channels=True)
    data_dir = resolve_training_data_dir(config.data_dir)

    info = training_store_info(data_dir)
    if info is not None:
        samplerate = float(info.attrs["samplerate_x_Hz"])
        datamodule = TrainingStoreDataModule(
            path=data_dir,
            info=info,
            batch_size=int(config.batch_size),
            num_time_steps=int(config.num_time_steps),
            chunk_stride=config.chunk_stride,
            hop_s=frontend_hop_seconds(frontend_config, sr=samplerate),
            ignore_class_names=bool(config.ignore_class_names),
            include_labels=config.include_labels,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )
        return datamodule, samplerate, False

    index = scan_recordings(data_dir, audio_dataset=config.audio_dataset, data_samplerate_hz=config.data_samplerate_hz)
    samplerate = int(round(config.target_samplerate_hz)) if config.target_samplerate_hz else _infer_samplerate(index[0])
    datamodule = AudioDirDataModule(
        recording_index=index,
        data_dir=data_dir,
        batch_size=int(config.batch_size),
        num_time_steps=int(config.num_time_steps),
        chunk_stride=config.chunk_stride,
        hop_s=frontend_hop_seconds(frontend_config, sr=samplerate),
        val_ratio=float(config.validation_fraction),
        test_ratio=float(config.test_fraction),
        split_within_files=bool(config.split_within_files),
        min_annotation_duration_s=float(config.min_annotation_duration_ms) / 1000.0,
        ignore_class_names=bool(config.ignore_class_names),
        include_labels=config.include_labels,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        target_samplerate=samplerate,
        audio_dataset=config.audio_dataset,
        data_samplerate_hz=config.data_samplerate_hz,
        split_seed=config.seed,
    )
    if not datamodule.annotated_audio_files:
        raise ValueError("Training requires at least one annotated audio file.")
    return datamodule, samplerate, bool(getattr(datamodule, "has_test", False))


def _api_config(config: ConfigLike = None, *, mode: str, overrides: Mapping[str, object], validate: bool = True) -> Config:
    if config is None:
        resolved = Config()
    elif isinstance(config, Config):
        resolved = config.copy()
    elif isinstance(config, Mapping):
        resolved = Config.from_mapping(config)
    else:
        raise TypeError("config must be a Config, mapping, or None.")

    payload = dict(overrides)
    payload["mode"] = mode
    resolved = Config.from_mapping(payload, base=resolved)
    if validate:
        resolved.validate()
    return resolved


def _seed_if_requested(config: Config, *, verbose: bool) -> None:
    if config.seed is not None:
        L.seed_everything(config.seed, workers=True, verbose=verbose)


def _log_datamodule_split_stats(datamodule) -> None:
    split_stats = getattr(datamodule, "split_stats", None)
    if split_stats is None:
        return

    stats = split_stats()
    if not stats:
        return

    table = Table(title="Dataset split summary", box=box.ASCII, show_header=True)
    table.add_column("split", no_wrap=True)
    table.add_column("audio files", justify="right", no_wrap=True)
    table.add_column("audio min", justify="right", no_wrap=True)
    table.add_column("annotation files", justify="right", no_wrap=True)
    table.add_column("annotations", justify="right", no_wrap=True)
    table.add_column("annotation min", justify="right", no_wrap=True)
    for row in stats:
        table.add_row(
            str(row["split"]),
            str(row["audio_file_count"]),
            f"{float(row['audio_minutes']):.2f}",
            str(row["annotation_file_count"]),
            "" if row.get("annotation_count") is None else str(row["annotation_count"]),
            f"{float(row['annotation_minutes']):.2f}",
        )

    Console(force_terminal=False, color_system=None, width=512).print(table)


def train(
    config: ConfigLike = None,
    *,
    verbose: bool = False,
    stop_event: threading.Event | None = None,
    emit_epoch_logs: bool = False,
    **overrides,
) -> str:
    config = _api_config(config, mode="train", overrides=overrides)
    if config.encoder_type == "whisperseg":
        return _train_whisperseg(
            config,
            verbose=verbose,
            stop_event=stop_event,
            emit_epoch_logs=emit_epoch_logs,
        )
    return _train_supervised(
        config,
        verbose=verbose,
        stop_event=stop_event,
        emit_epoch_logs=emit_epoch_logs,
    )


def _training_runtime(config: Config, datamodule) -> TrainingRuntime:
    input_num_channels = int(getattr(datamodule, "input_num_channels", 1))
    if input_num_channels > 1 and config.frontend_type not in {"raw", "conv_resnet", "sinc"}:
        raise ValueError("Multi-channel waveform inputs require the raw, ConvResNet, or Sinc frontend.")

    raw_chunk_stride = getattr(datamodule, "chunk_stride", config.chunk_stride)
    return TrainingRuntime(
        input_num_channels=input_num_channels,
        num_time_steps=int(getattr(datamodule, "num_time_steps", config.num_time_steps)),
        chunk_stride=None if raw_chunk_stride is None else int(raw_chunk_stride),
    )


def _checkpoint_callback(
    config: Config,
    *,
    output_dir: Path,
    monitor: str,
    timestamp: str,
    verbose: bool,
) -> ModelCheckpoint:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    return ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        monitor=monitor,
        mode="min",
        save_top_k=1,
        save_last=False,
        save_weights_only=not config.save_resumable_checkpoint,
        filename=_checkpoint_filename(config.checkpoint_prefix, timestamp),
        enable_version_counter=False,
        verbose=verbose,
    )


def _training_callbacks(
    checkpoint_callback: ModelCheckpoint,
    *,
    extra_callbacks: list[object] | None = None,
    stop_event: threading.Event | None,
    verbose: bool,
    emit_epoch_logs: bool,
) -> list[object]:
    callbacks: list[object] = [checkpoint_callback, *(extra_callbacks or [])]
    if verbose and emit_epoch_logs:
        callbacks.extend((_EpochLogCallback(), TrainingLogProgress()))
    elif verbose:
        callbacks.append(TQDMProgressBar())
    if stop_event is not None:
        callbacks.append(_StopOnEventCallback(stop_event, verbose=verbose))
    return callbacks


def _training_trainer(
    config: Config,
    *,
    output_dir: Path,
    callbacks: list[object],
    train_loader,
    verbose: bool,
    emit_epoch_logs: bool,
):
    trainer_kwargs = dict(
        max_epochs=int(config.num_epochs),
        accelerator=str(config.accelerator),
        devices=_trainer_devices(config.num_devices),
        logger=CSVLogger(save_dir=str(output_dir), name="logs"),
        callbacks=callbacks,
        enable_progress_bar=verbose and not emit_epoch_logs,
        enable_model_summary=verbose,
    )
    if config.max_num_steps_per_epoch is not None:
        trainer_kwargs["limit_train_batches"] = min(int(config.max_num_steps_per_epoch), len(train_loader))
    return L.Trainer(**trainer_kwargs)


def _validation_loader_for_plateau(loader: DataLoader, max_batches: int | None) -> DataLoader:
    if max_batches is None or len(loader) <= int(max_batches):
        return loader
    count = min(len(loader.dataset), int(max_batches) * int(loader.batch_size))
    # ponytail: sampled validation detects plateau; use full validation when fit time permits.
    indices = np.linspace(0, len(loader.dataset) - 1, num=count, dtype=np.int64).tolist()
    return DataLoader(
        Subset(loader.dataset, indices),
        batch_size=loader.batch_size,
        num_workers=loader.num_workers,
        persistent_workers=loader.persistent_workers and loader.num_workers > 0,
        pin_memory=loader.pin_memory,
    )


def _train_supervised(
    config: Config,
    *,
    verbose: bool,
    stop_event: threading.Event | None,
    emit_epoch_logs: bool,
) -> str:
    _seed_if_requested(config, verbose=verbose)

    datamodule, samplerate, auto_evaluate = _build_train_datamodule(config)
    if verbose:
        source_samplerates = sorted(getattr(datamodule, "source_samplerates", ()))
        if any(rate != samplerate for rate in source_samplerates):
            rates = ", ".join(_format_samplerate(rate) for rate in source_samplerates)
            label = "Audio sample rate" if len(source_samplerates) == 1 else "Audio sample rates"
            target = "median" if config.target_samplerate_hz is None else "configured"
            print(f"{label}: {rates}; resampling on the fly to {target} {_format_samplerate(samplerate)}.")
        _log_datamodule_split_stats(datamodule)
        print("Data prepared.")
    training_started_at = _training_start_timestamp()
    runtime = _training_runtime(config, datamodule)

    metadata = _predict_checkpoint_metadata(
        config=config, num_time_steps=runtime.num_time_steps, chunk_stride=runtime.chunk_stride, timestamp=training_started_at
    )
    if not isinstance(datamodule, TrainingStoreDataModule):
        metadata["splits"] = datamodule.split_manifest()
    model = DASModel(
        **config.model_kwargs(
            num_classes=datamodule.num_classes,
            class_names=datamodule.class_names,
            class_types=getattr(datamodule, "class_types", None),
            sr=samplerate,
            frontend_num_channels=runtime.input_num_channels if config.frontend_type == "raw" else None,
            num_time_steps=runtime.num_time_steps,
            chunk_stride=runtime.chunk_stride,
        ),
        reduce_lr_monitor="val_loss" if datamodule.has_val else "train_loss",
        checkpoint_metadata=metadata,
    )

    output_dir = Path(config.output_dir)
    monitor = "val_loss" if datamodule.has_val else "train_loss"
    checkpoint_callback = _checkpoint_callback(
        config,
        output_dir=output_dir,
        monitor=monitor,
        timestamp=training_started_at,
        verbose=verbose,
    )
    extra_callbacks = []
    if config.early_stopping:
        extra_callbacks.append(
            EarlyStopping(
                monitor=monitor,
                mode="min",
                patience=int(config.early_stopping_patience),
                min_delta=float(config.early_stopping_min_delta),
                verbose=verbose,
            )
        )

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader() if datamodule.has_val else None
    if val_loader is not None:
        val_loader = _validation_loader_for_plateau(val_loader, config.max_num_steps_per_epoch)
    trainer = _training_trainer(
        config,
        output_dir=output_dir,
        callbacks=_training_callbacks(
            checkpoint_callback,
            extra_callbacks=extra_callbacks,
            stop_event=stop_event,
            verbose=verbose,
            emit_epoch_logs=emit_epoch_logs,
        ),
        train_loader=train_loader,
        verbose=verbose,
        emit_epoch_logs=emit_epoch_logs,
    )

    if verbose:
        print("Training starts.")
    trainer.fit(
        model,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
    )

    checkpoint_path = checkpoint_callback.best_model_path
    if verbose:
        print(f"Training ended: checkpoint={checkpoint_path}")
    if isinstance(datamodule, TrainingStoreDataModule) and datamodule.has_test:
        trainer.test(model, ckpt_path=checkpoint_path, dataloaders=datamodule.test_dataloader(), verbose=verbose)
    elif auto_evaluate and not (stop_event and stop_event.is_set()):
        if verbose:
            print("Evaluating.")
        evaluation = config.copy(mode="predict", checkpoint=checkpoint_path, evaluate=True, split="test")
        best_model, saved = _load_predict_model(checkpoint_path, config=evaluation)
        report = prediction_results.evaluate_supervised_predictions(
            model=best_model, dataloader=_load_stage_dataloader(datamodule, "test"),
            device=trainer.strategy.root_device, context=_prediction_result_context(evaluation, saved),
        )
        if verbose:
            prediction_results.print_evaluation_report(report)
    return checkpoint_path


def _build_inference_datamodule(*, data_dir: str, config: Config, runtime: PredictRuntime) -> AudioDirDataModule:
    num_workers = int(config.num_workers)
    data_dir = resolve_training_data_dir(data_dir)
    return AudioDirDataModule(
        data_dir=data_dir,
        batch_size=int(config.batch_size),
        num_time_steps=int(runtime.num_time_steps),
        chunk_stride=runtime.chunk_stride,
        hop_s=float(runtime.hop_seconds),
        class_names=list(runtime.class_names),
        val_ratio=float(config.validation_fraction),
        test_ratio=float(config.test_fraction),
        split_within_files=bool(config.split_within_files),
        ignore_class_names=bool(config.ignore_class_names),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        target_samplerate=int(round(runtime.sr)),
        audio_dataset=config.audio_dataset,
        data_samplerate_hz=config.data_samplerate_hz,
        split_seed=config.seed,
        saved_splits=_evaluation_splits(config, runtime.splits),
    )


def _build_inference_trainer(config: Config, *, verbose: bool = False):
    return L.Trainer(
        accelerator=str(config.accelerator),
        devices=_trainer_devices(config.num_devices),
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=verbose,
        enable_model_summary=verbose,
    )


def _prepare_inference(config: Config, *, verbose: bool = False) -> InferenceRuntime:
    if verbose:
        print(f"Loading model {config.checkpoint}.", flush=True)
    model, runtime = _load_predict_model(config.checkpoint, config=config)
    if verbose:
        print(f"Finding audio in {config.data_dir}.", flush=True)
    datamodule = _build_inference_datamodule(data_dir=config.data_dir, config=config, runtime=runtime)
    if verbose:
        _log_prediction_samplerates(getattr(datamodule, "source_samplerates", []), runtime.sr)
    trainer = _build_inference_trainer(config, verbose=verbose)
    device = getattr(getattr(trainer, "strategy", None), "root_device", torch.device("cpu"))
    return InferenceRuntime(
        model=model,
        runtime=runtime,
        datamodule=datamodule,
        trainer=trainer,
        device=device,
        context=_prediction_result_context(config, runtime),
    )


def _load_stage_dataloader(datamodule, stage: SplitName | str):
    if stage == "train":
        loader = datamodule._dataloader(stage, shuffle=False)
    else:
        loader = getattr(datamodule, f"{stage}_dataloader")()
    empty_messages = {
        "train": "No training chunks were created. Increase audio duration or use a checkpoint trained with a smaller chunk length.",
        "val": "No validation chunks were created. Increase audio duration or use a checkpoint trained with a smaller chunk length.",
        "test": "No test chunks were created. Increase audio duration or use a checkpoint trained with a smaller chunk length.",
        "predict": "No prediction chunks were created. Increase audio duration or use a checkpoint trained with a smaller chunk length.",
    }
    dataset = getattr(loader, "dataset", None)
    if dataset is not None and hasattr(dataset, "__len__") and len(dataset) == 0:
        raise ValueError(empty_messages[stage])
    return loader


def _add_prediction_file_progress(trainer, loader, *, verbose: bool) -> None:
    dataset = getattr(loader, "dataset", None)
    audio_files = getattr(dataset, "audio_files", [])
    if not verbose or len(audio_files) < 2 or not hasattr(dataset, "chunk_borders"):
        return
    progress_bar = getattr(trainer, "progress_bar_callback", None)
    if progress_bar is not None:
        progress_bar.disable()
    trainer.callbacks.append(_PredictionFileProgressCallback(dataset.chunk_borders, getattr(loader, "batch_size", 1)))


def evaluate(config: ConfigLike = None, *, verbose: bool = False, **overrides) -> dict[str, int]:
    config = _api_config(config, mode="predict", overrides=overrides)
    _seed_if_requested(config, verbose=verbose)
    if verbose:
        print("Evaluating.")

    inference = _prepare_inference(config, verbose=verbose)
    context = inference.context

    if config.split is None:
        loader = _load_stage_dataloader(inference.datamodule, "predict")
        predictions = inference.trainer.predict(inference.model, dataloaders=loader)
        report = prediction_results.evaluate_file_predictions(
            dataset=loader.dataset,
            predictions=predictions,
            context=context,
        )
    else:
        loader = _load_stage_dataloader(inference.datamodule, config.split)
        report = prediction_results.evaluate_supervised_predictions(
            model=inference.model,
            dataloader=loader,
            device=inference.device,
            context=context,
        )

    if verbose:
        prediction_results.print_evaluation_report(report)
    return report.summary


def predict(
    config: ConfigLike = None,
    *,
    audio: RawAudioLike | None = None,
    samplerate: int | None = None,
    verbose: bool = False,
    stop_event: threading.Event | None = None,
    **overrides,
) -> list[str] | pd.DataFrame | list[pd.DataFrame]:
    config = _api_config(config, mode="predict", overrides=overrides, validate=audio is None)
    if _is_whisperseg_predict_source(config.checkpoint):
        return _predict_whisperseg(
            config,
            audio=audio,
            samplerate=samplerate,
            verbose=verbose,
            stop_event=stop_event,
        )
    if audio is not None:
        return _predict_raw_audio(
            config=config,
            audio=audio,
            samplerate=samplerate,
            verbose=verbose,
        )

    _seed_if_requested(config, verbose=verbose)
    inference = _prepare_inference(config, verbose=verbose)
    stage = config.split if (config.evaluate and config.split is not None) else "predict"
    all_audio_files = getattr(inference.datamodule, "all_audio_files", None)
    if stage == "predict" and all_audio_files is not None:
        inference.datamodule.all_audio_files = _pending_prediction_audio_paths(
            config, all_audio_files, getattr(inference.datamodule, "reference_paths", ())
        )
        if not inference.datamodule.all_audio_files:
            if verbose and all_audio_files:
                print("Skipping audio with existing annotations.", flush=True)
            return []
        if config.evaluate:
            reviewed = inference.datamodule.reviewed_intervals(None)
            if not any(path.resolve() in reviewed for path in inference.datamodule.all_audio_files):
                raise ValueError("Evaluation requires at least one annotated audio file.")
    if verbose:
        print("Preparing audio chunks.", flush=True)
    loader = _load_stage_dataloader(inference.datamodule, stage)
    if stage != "predict":
        _pending_prediction_audio_paths(config, loader.dataset.audio_files, inference.datamodule.reference_paths)
    if stage == "predict" and not config.evaluate and stop_event is not None and len(loader.dataset.audio_files) > 1:
        return _predict_files_until_stopped(
            config,
            inference=inference,
            audio_files=loader.dataset.audio_files,
            stop_event=stop_event,
            verbose=verbose,
        )
    _add_prediction_file_progress(inference.trainer, loader, verbose=verbose)
    if verbose:
        print(f"Predicting on {inference.device}.", flush=True)

    predictions = inference.trainer.predict(inference.model, dataloaders=loader)
    if stop_event is not None and stop_event.is_set():
        return []
    if verbose:
        print("Writing annotations." if config.output_dir != "" else "Preparing annotations.", flush=True)
    context = inference.context
    prediction_result, prediction_annotations = _prediction_outputs(
        config,
        dataset=loader.dataset,
        predictions=predictions,
        context=context,
        verbose=verbose,
    )
    if verbose and not config.evaluate:
        _print_prediction_summary(prediction_annotations)
    return prediction_result


def _prediction_outputs(
    config: Config,
    *,
    dataset,
    predictions,
    context: PredictionResultContext,
    verbose: bool,
) -> tuple[list[str] | list[pd.DataFrame], list[pd.DataFrame] | None]:
    annotations = None
    if config.evaluate and verbose:
        print("Evaluating.")
        probabilities = prediction_results._stitch_chunk_probabilities_by_file(
            dataset, prediction_results._prediction_batches_to_chunk_probabilities(predictions),
            trim_chunk_frames=context.legacy_data_padding,
        )
        annotations = prediction_results.prediction_annotations(
            dataset=dataset, file_probabilities=probabilities, context=context
        )
        report = prediction_results.evaluate_file_predictions(
            dataset=dataset, file_probabilities=probabilities, annotations=annotations, context=context
        )
        prediction_results.print_evaluation_report(report)
    elif config.output_dir == "" or verbose:
        annotations = prediction_results.prediction_annotations(
            dataset=dataset,
            predictions=predictions,
            context=context,
        )
    if config.output_dir == "":
        return annotations or [], annotations
    return (
        prediction_results.write_prediction_outputs(
            output_dir=Path(config.output_dir).expanduser() if config.output_dir else None,
            dataset=dataset,
            predictions=predictions,
            context=context,
            output_suffix=str(config.output_suffix),
            existing_annotations=str(config.existing_annotations),
            annotations=annotations,
        ),
        annotations,
    )


def _pending_prediction_audio_paths(config: Config, audio_paths, reference_paths=()) -> list[Path]:
    paths = [Path(path) for path in audio_paths]
    if config.output_dir == "":
        return paths
    output_dir = Path(config.output_dir).expanduser() if config.output_dir else None
    protected = {path.resolve() for path in paths}
    if config.evaluate:
        protected.update(reference_paths)
    destinations = set()
    pending = []
    for path in paths:
        output = prediction_results.prediction_output_path(
            path, output_dir=output_dir, output_suffix=str(config.output_suffix)
        )
        key = output.resolve()
        if key in destinations:
            raise ValueError(f"Multiple recordings would write to {output}. Use unique recording names.")
        destinations.add(key)
        if config.existing_annotations == "skip" and output.exists():
            continue
        if key in protected:
            raise ValueError(f"Prediction would overwrite an input or reference file: {output}. Choose a separate output directory.")
        pending.append(path)
    return pending


def _predict_files_until_stopped(
    config: Config,
    *,
    inference: InferenceRuntime,
    audio_files,
    stop_event: threading.Event,
    verbose: bool,
) -> list[str] | list[pd.DataFrame]:
    progress_bar = getattr(inference.trainer, "progress_bar_callback", None)
    if progress_bar is not None:
        progress_bar.disable()
    outputs: list[str] | list[pd.DataFrame] = []
    summary_annotations: list[pd.DataFrame] = []
    if verbose:
        action = "Predicting and writing annotations for" if config.output_dir != "" else "Predicting"
        print(f"{action} {len(audio_files)} audio files on {inference.device}.", flush=True)
    for audio_file in tqdm(audio_files, desc="Predicting files", unit="file", disable=not verbose):
        if stop_event.is_set():
            break
        datamodule = _build_inference_datamodule(data_dir=str(audio_file), config=config, runtime=inference.runtime)
        loader = _load_stage_dataloader(datamodule, "predict")
        predictions = inference.trainer.predict(inference.model, dataloaders=loader)
        file_outputs, annotations = _prediction_outputs(
            config,
            dataset=loader.dataset,
            predictions=predictions,
            context=inference.context,
            verbose=verbose,
        )
        outputs.extend(file_outputs)
        summary_annotations.extend(annotations or [])
    if verbose and not config.evaluate:
        _print_prediction_summary(summary_annotations)
    return outputs


def _predict_raw_audio(
    *,
    config: Config,
    audio,
    samplerate: int | None,
    verbose: bool,
) -> pd.DataFrame | list[pd.DataFrame]:
    if not config.checkpoint:
        raise ValueError("Provide checkpoint for prediction.")
    if config.evaluate:
        raise ValueError("Evaluation is only supported for data_dir prediction.")
    if config.split is not None:
        raise ValueError("split is only supported for data_dir prediction.")

    _seed_if_requested(config, verbose=verbose)
    if verbose:
        print(f"Loading model {config.checkpoint}.", flush=True)
    model, runtime = _load_predict_model(config.checkpoint, config=config)
    model_samplerate = int(round(runtime.sr))
    input_samplerate = model_samplerate if samplerate is None else int(samplerate)
    if verbose:
        _log_prediction_samplerates([input_samplerate], model_samplerate)
        print("Preparing audio chunks.", flush=True)
    audio_arrays, single_input = _raw_audio_inputs(audio)
    audio_arrays = [_resample_raw_audio_array(item, input_samplerate, model_samplerate) for item in audio_arrays]
    dataset = _RawAudioDataset(
        audio_arrays=audio_arrays,
        samplerate=model_samplerate,
        num_time_steps=int(runtime.num_time_steps),
        chunk_stride=runtime.chunk_stride,
        hop_s=float(runtime.hop_seconds),
        class_names=list(runtime.class_names),
    )
    if len(dataset) == 0:
        raise ValueError(
            "No prediction chunks were created. Increase audio duration or use a checkpoint trained with a smaller chunk length."
        )

    loader = DataLoader(
        dataset,
        batch_size=int(config.batch_size),
        shuffle=False,
        num_workers=int(config.num_workers),
        persistent_workers=int(config.num_workers) > 0,
        pin_memory=torch.cuda.is_available(),
    )
    trainer = _build_inference_trainer(config, verbose=verbose)
    if verbose:
        print("Predicting audio.", flush=True)
    predictions = trainer.predict(model, dataloaders=loader)

    if verbose:
        print("Preparing annotations.", flush=True)
    annotations = prediction_results.prediction_annotations(
        dataset=dataset,
        predictions=predictions,
        context=_prediction_result_context(config, runtime),
    )
    if verbose:
        _print_prediction_summary(annotations)
    return annotations[0] if single_input else annotations


def _trainer_devices(num_devices: int | None) -> str | int:
    return "auto" if num_devices is None else int(num_devices)


def _resolve_postprocessing_config(config: Config, runtime: PredictRuntime) -> tuple[float, float, float, float | None, str]:
    return tuple(_prediction_setting(config, runtime, name) for name in (
        "fill_gap_ms", "min_syllable_ms", "event_dist_min_ms", "event_dist_max_ms", "syllable_postprocessor"
    ))


def _prediction_setting(config, runtime, name):
    saved = getattr(runtime, name)
    return saved if name in config._default_fields and saved is not None else getattr(config, name)


def _prediction_result_context(config: Config, runtime: PredictRuntime) -> PredictionResultContext:
    fill_gap_ms, min_syllable_ms, event_dist_min_ms, event_dist_max_ms, postprocessor = _resolve_postprocessing_config(
        config, runtime
    )

    def threshold(name: str) -> float:
        return float(_prediction_setting(config, runtime, name))

    return PredictionResultContext(
        class_names=list(runtime.class_names),
        class_types=runtime.class_types,
        frame_rate_hz=1.0 / float(runtime.hop_seconds),
        fill_gap_seconds=fill_gap_ms / 1000.0,
        min_syllable_seconds=min_syllable_ms / 1000.0,
        event_dist_min_seconds=event_dist_min_ms / 1000.0,
        event_dist_max_seconds=None if event_dist_max_ms is None else event_dist_max_ms / 1000.0,
        tolerance_seconds=float(config.syllable_tolerance_ms) / 1000.0,
        postprocessor=postprocessor,
        segment_threshold_low=threshold("segment_threshold_low"),
        segment_threshold_high=threshold("segment_threshold_high"),
        event_threshold=threshold("event_threshold"),
        legacy_data_padding=int(runtime.legacy_data_padding),
    )


def _load_predict_model(source: str, *, config: Config) -> tuple[object, PredictRuntime]:
    if is_legacy_model_source(source) or Path(source).suffix.lower() in {".keras", ".h5", ".hdf5", ".yaml"}:
        model, runtime = load_legacy_predictor(source)
        return model, PredictRuntime(
            sr=float(runtime["sr"]),
            hop_seconds=float(runtime["hop_seconds"]),
            num_time_steps=int(runtime["num_time_steps"]),
            chunk_stride=None if runtime["chunk_stride"] is None else int(runtime["chunk_stride"]),
            class_names=list(runtime["class_names"]),
            class_types=runtime.get("class_types"),
            syllable_postprocessor=runtime.get("syllable_postprocessor"),
            legacy_data_padding=int(runtime.get("data_padding", 0) or 0),
        )

    checkpoint_metadata = _load_checkpoint_metadata(source)
    predict_metadata = checkpoint_metadata.get("predict", {})
    if not isinstance(predict_metadata, dict):
        predict_metadata = {}
    model = DASModel.load_from_checkpoint(source)
    model_hparams = getattr(model, "hparams", {})
    frontend_config = normalize_frontend_config(model_hparams["frontend"])
    chunk_stride = predict_metadata.get("chunk_stride", model_hparams.get("chunk_stride", config.chunk_stride))
    if chunk_stride is not None:
        chunk_stride = int(chunk_stride)
    return model, PredictRuntime(
        sr=float(model_hparams["sr"]),
        hop_seconds=frontend_hop_seconds(frontend_config, sr=float(model_hparams["sr"])),
        num_time_steps=int(predict_metadata.get("num_time_steps", model_hparams.get("num_time_steps", config.num_time_steps))),
        chunk_stride=chunk_stride,
        class_names=_checkpoint_class_names(model),
        class_types=model_hparams.get("class_types"),
        batch_size=None if predict_metadata.get("batch_size") is None else int(predict_metadata["batch_size"]),
        fill_gap_ms=None if predict_metadata.get("fill_gap_ms") is None else float(predict_metadata["fill_gap_ms"]),
        min_syllable_ms=(
            None if predict_metadata.get("min_syllable_ms") is None else float(predict_metadata["min_syllable_ms"])
        ),
        segment_threshold_low=(
            None if predict_metadata.get("segment_threshold_low") is None else float(predict_metadata["segment_threshold_low"])
        ),
        segment_threshold_high=(
            None
            if predict_metadata.get("segment_threshold_high") is None
            else float(predict_metadata["segment_threshold_high"])
        ),
        event_threshold=(
            None if predict_metadata.get("event_threshold") is None else float(predict_metadata["event_threshold"])
        ),
        event_dist_min_ms=(
            None if predict_metadata.get("event_dist_min_ms") is None else float(predict_metadata["event_dist_min_ms"])
        ),
        event_dist_max_ms=(
            None if predict_metadata.get("event_dist_max_ms") is None else float(predict_metadata["event_dist_max_ms"])
        ),
        syllable_postprocessor=(
            None if predict_metadata.get("syllable_postprocessor") is None else str(predict_metadata["syllable_postprocessor"])
        ),
        legacy_data_padding=int(predict_metadata.get("legacy_data_padding", 0) or 0),
        splits=checkpoint_metadata.get("splits"),
    )


def _infer_samplerate(recordings) -> int:
    if not recordings:
        raise ValueError("No readable audio files found.")
    return int(round(float(np.median([info["samplerate"] for info in recordings.values()]))))
