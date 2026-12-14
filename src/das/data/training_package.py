"""Export annotated recordings as a portable HDF5 training dataset."""

from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from .audio_dir import AnnotationIndex, AudioDirDataModule, _read_resampled_audio_chunk, _split_lengths, dense_targets, open_audio_file


def _split_regions(intervals, fractions, file_split):
    """Split the annotated sample timeline without including gaps between regions."""
    if file_split is not None:
        return [(file_split, start, stop) for start, stop in intervals]
    lengths = _split_lengths(sum(stop - start for start, stop in intervals), fractions)
    boundaries = np.cumsum([0, *lengths])
    regions = []
    offset = 0
    for start, stop in intervals:
        for index, name in enumerate(("train", "val", "test")):
            first = start + max(0, boundaries[index] - offset)
            last = min(stop, start + boundaries[index + 1] - offset)
            if last > first:
                regions.append((name, first, last))
        offset += stop - start
    return regions


def export_training_package(
    data_folder: str | Path,
    destination: str | Path,
    *,
    split_by: str = "samples",
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int | None = None,
) -> Path:
    """Write a new HDF5 file with labeled audio, dense targets and fixed splits."""
    destination = Path(destination).expanduser()
    if destination.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError("Choose an HDF5 filename ending in .h5 or .hdf5.")
    if destination.exists():
        raise FileExistsError(f"Choose a new filename. {destination} already exists.")
    if split_by not in {"samples", "files"}:
        raise ValueError("Split by must be 'samples' or 'files'.")

    data = AudioDirDataModule(
        data_dir=str(data_folder),
        batch_size=1,
        num_time_steps=65536,
        chunk_stride=65536,
        val_ratio=validation_fraction,
        test_ratio=test_fraction,
        split_seed=seed,
    )
    if not data.annotated_audio_files or data.num_classes < 2:
        raise ValueError("The export needs audio with at least one annotated label.")
    infos = [data.source_audio_file_info_by_path[path.resolve()] for path in data.annotated_audio_files]
    channels = {info["channels"] for info in infos}
    if len(channels) != 1:
        raise ValueError("Recordings in a training package must have the same number of channels.")
    channel_count = channels.pop()
    rate = int(round(np.median([info["samplerate"] for info in infos])))
    fractions = (data.train_ratio, validation_fraction, test_fraction)
    file_splits = {path: name for name, split in data.subsets.items() for path in split["audio"]}
    region_ends = {name: [] for name in data.subsets}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".das-export-") as temp:
        stage = Path(temp) / "dataset.h5"
        with h5py.File(stage, "w") as store:
            store.attrs.update(
                class_names=data.class_names, class_types=data.class_types, samplerate_x_Hz=rate, samplerate_y_Hz=rate
            )
            for path, intervals, labels in zip(
                data.annotated_audio_files, data.annotation_intervals_samples, data.annotations, strict=True
            ):
                labels = AnnotationIndex(labels, data.min_annotation_duration_s)
                with closing(open_audio_file(path)) as audio:
                    intervals = [
                        (round(start * rate / audio.samplerate), round(stop * rate / audio.samplerate))
                        for start, stop in intervals
                        if stop > start
                    ]
                    file_split = file_splits[path] if split_by == "files" else None
                    for name, start, stop in _split_regions(intervals, fractions, file_split):
                        if stop <= start:
                            continue
                        group = store.require_group(name)
                        if "x" not in group:
                            for key, width, dtype in (("x", channel_count, "f4"), ("y", data.num_classes, "u1")):
                                group.create_dataset(
                                    key,
                                    shape=(0, width),
                                    maxshape=(None, width),
                                    dtype=dtype,
                                    compression="gzip",
                                    compression_opts=1,
                                    shuffle=True,
                                )
                        x, y = group["x"], group["y"]
                        offset = len(x)
                        end = offset + stop - start
                        x.resize(end, axis=0)
                        y.resize(end, axis=0)
                        for first in range(start, stop, 65536):
                            last = min(first + 65536, stop)
                            block = _read_resampled_audio_chunk(audio, first, last - first, rate)
                            selection = slice(offset + first - start, offset + last - start)
                            x[selection] = block.T.reshape(last - first, channel_count)
                            y[selection] = dense_targets(
                                labels, data.class_names, first, last, rate, 1, last - first, data.min_annotation_duration_s
                            )
                        region_ends[name].append(end)
            if not region_ends["train"]:
                raise ValueError("The training split is empty.")
            for name, ends in region_ends.items():
                if ends:
                    store[name].create_dataset("region_ends", data=ends)
        # Publish only a complete file, including when two exports choose the same name.
        os.link(stage, destination)
    return destination
