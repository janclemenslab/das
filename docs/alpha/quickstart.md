# Install DAS, train a model, and predict

DAS 1.0 includes the xarray-behave 1.0 annotation GUI. With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, open the annotation GUI on macOS, Linux, or Windows with this command. uv sets up the environment on first use.

```shell
uvx --refresh --python 3.14 "das>1.0"
```

This command uses Python 3.14 and asks uv to refresh its cache before selecting a DAS release newer than 1.0. DAS supports Python 3.12 and newer.

To open a recording directly, run `uvx --refresh --python 3.14 "das>1.0" recording.wav`. To check the version, run `uvx --refresh --python 3.14 "das>1.0" version`. See the [GUI guide](gui.md) for annotation and model training from the menus.

## Install the `das` command

The examples below use `das`. To make that command available in your terminal, run the following once. You can also use `uvx --refresh --python 3.14 "das>1.0"` wherever an example starts with `das`.

```shell
uv tool install "das>=1"
```

If uv reports that its tool directory is missing from your PATH, run `uv tool update-shell` and open a new terminal.

For the Python API, install DAS in your working environment. To create a named conda environment on Apple Silicon macOS, x86-64 Linux, or x86-64 Windows, run these commands.

```shell
conda create -n das -c conda-forge python=3.14 uv
conda activate das
uv pip install "das>=1"
das version
```

A minimal Linux desktop may also need [Qt's system display libraries](https://doc.qt.io/qt-6/linux-requirements.html).

## Prepare annotated recordings

Place each recording beside its annotation CSV. For example, pair `song01.wav` with `song01_annotations.csv` in a folder named `annotated`. Each row gives the label and its start and stop times in seconds. A point event has equal start and stop times.

```text
name,start_seconds,stop_seconds
pulse,0.120,0.120
sine,0.340,0.485
```

If you annotated only part of a recording, add `annotation_start` and `annotation_end` point events around each reviewed interval. Without these markers, DAS treats the entire recording as reviewed, including the silences between labels.

## Train a model

This example trains a TCN on annotated fly song and writes the model and logs to `run`.

```shell
das train --data-dir annotated --output-dir run --config fly
```

By default, DAS assigns whole recordings to separate training, validation, and test sets. The terminal shows how much labeled data reached each split. To train on a package exported with **DAS → Export training package...**, pass the HDF5 file in place of `annotated`. The package carries its own splits.

| Training preset | Use |
| --- | --- |
| `fly` | Raw-waveform TCN for fly song |
| `fly-pulse` | Pulse detection with a waveform convolutional frontend, restricted to the `pulse` label |
| `zebra-finch` | Spectrogram-based TCN for zebra finch syllables |
| `tweetynet` | Spectrogram-based TweetyNet for birdsong |

Use `das train --config fly --print-config` to inspect the effective settings. You can pass your own YAML with `--config` and override individual settings on the command line. For fine-tuning a pretrained model, see [WhisperSeg training and prediction](whisperseg.md).

## Predict and evaluate

Training prints `Training ended: checkpoint=...` with the path to the saved `.ckpt` file. In the example below, replace `MODEL.ckpt` with that path and `recordings` with a folder of new audio, or with a single audio file.

```shell
das predict --data-dir recordings --checkpoint MODEL.ckpt --output-dir predictions
```

DAS writes one CSV per recording, for example `predictions/song01_annotations.csv`. Without `--output-dir`, DAS writes beside each recording and overwrites matching CSVs by default. To keep existing output files, pass `--existing-annotations skip`.

To measure accuracy, use a folder of held-out recordings with manual annotation CSVs. Write predictions to a separate directory so the reference labels remain available. The terminal reports frame-level and syllable-level scores and confusion matrices.

```shell
das predict --data-dir held-out --checkpoint MODEL.ckpt --output-dir predictions --evaluate
```

Evaluation skips unlabeled recordings and scores only the portions marked for review with `annotation_start` and `annotation_end`. Without markers, it scores the entire labeled recording. DAS rejects paths that would overwrite a reference during evaluation or send two recordings to the same output file.

To repeat a test on the original training folder, add `--split test` to the evaluation command. New checkpoints trained from audio record the relative filenames and sample ranges in each split. Older checkpoints may lack this information. In that case DAS warns before creating a new split, which can overlap the original training set. Use a separate held-out folder for independent scores.

For TCN, Conformer, and TweetyNet models with one segment label plus background, `--segment-threshold-low` sets the minimum probability across a segment. At least one frame must also exceed `--segment-threshold-high`. With multiple segment labels, DAS takes the most probable class at each frame. `--event-threshold` sets the peak detection threshold for point events. Run `das predict --help` for duration, gap, and event-spacing controls.
