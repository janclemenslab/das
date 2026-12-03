# Install and train

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run this once to install the DAS 1.0 alpha and its matching annotation GUI from GitHub:

```shell
uv tool install --python 3.14 --with git+https://github.com/janclemenslab/xarray-behave.git@alpha git+https://github.com/janclemenslab/das.git@alpha
```

Run `das` to open the GUI or `das version` to check the installed version. If uv reports that its tool directory is missing from your PATH, run `uv tool update-shell` and open a new terminal.

## Optional conda environment

To use the Python API or keep DAS in a named environment, use the same commands on Apple Silicon macOS, x86-64 Linux, and x86-64 Windows. Run them from the folder containing the two alpha checkouts:

```shell
conda create -n das -c conda-forge python=3.14 uv
conda activate das
uv pip install ./das.alpha ./xarray-behave.alpha
das
```

DAS pulls in PySide6 and PyAV through uv. A minimal Linux desktop may also need [Qt's system display libraries](https://doc.qt.io/qt-6/linux-requirements.html).

## Train and predict

For annotated WAV recordings, put each audio file and its annotation CSV in one folder. The default annotation name is `<audio-stem>_annotations.csv`. A CSV has `name`, `start_seconds`, and `stop_seconds` columns. Train directly from that folder:

```shell
das train --data-dir /path/to/wavs --output-dir /path/to/run --config fly
```

Available built-in YAML presets are `fly`, `fly-pulse`, `zebra-finch`, and `tweetynet`. A YAML file can override any CLI config field. Inspect a starting configuration with `das train --print-config`.

Predict and optionally compare the result with annotation CSV files:

```shell
das predict --data-dir /path/to/wavs --checkpoint /path/to/run/checkpoints/model.ckpt --evaluate
```

Set `--segment-threshold-low` and `--segment-threshold-high` to control hysteresis for segments. Use `--event-threshold` for events. `--fill-gap-ms`, `--min-syllable-ms`, `--event-dist-min-ms`, `--event-dist-max-ms`, and `--syllable-postprocessor` provide manual postprocessing. These settings are also in the GUI dialogs.
