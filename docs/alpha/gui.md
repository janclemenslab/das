# GUI

Run `das` (or `uvx das` with uv) to open the annotation window. The older `das gui` command prints a deprecation notice and opens the same window after four seconds. Open one audio file and its annotation CSV at a time. The DAS GUI has no recording-folder or project navigation; training can still read a folder of WAV files.

Pass an audio file or ethodrome dataset folder directly with `das /path/to/source`. Add `--skip-dialog` to open it without the loading dialog. Run `das gui --help` to see the available options.

Use **File → Import annotations** to load a CSV or other delimited text table with a header row. The import wizard previews the first 10 rows and lets you select the name, start, and stop columns. Choose seconds or samples for both time columns; samples are zero-based and use the active audio's sample rate. Confirm the mapping, then choose whether to merge with or replace the current annotations.

Use **DAS → Train** to select a WAV folder or an existing DAS training dataset, choose the model, and set training options. The dialog includes the segment hysteresis thresholds, event threshold and spacing, and manual postprocessing controls. WhisperSeg accepts a local DAS `.ckpt` or a named AER starting model. Training checkpoints resume automatically through the same Initial model field.

Use **DAS → Predict** to select a DAS `.ckpt` or a legacy model with adjacent YAML parameters. Install `das[legacy]` to enable Keras compatibility for `.keras` checkpoints and older architectures. The dialog exposes detection, postprocessing, and evaluation controls. Predictions appear in the current annotation view for review and can be saved as CSV.

**DAS → Export training package...** collects the saved audio and annotations from a folder into one HDF5 file for native DAS training. Save any pending annotation edits first. Choose **files** to keep entire recordings in a single split, or **samples** to divide each recording chronologically. Copy the file to the cluster and run:

```shell
das train --data-dir training.h5 --output-dir run --config fly
```

The package contains waveforms, dense targets, sample rates, class names and the train, validation and test splits. Empty validation or test splits are omitted. WhisperSeg-AER takes audio files with paired CSV or JSON labels.

**File → Open etho folder** loads ethodrome recordings. **File → Save dataset** and **File → Load dataset** save and open GUI recordings in zipped Zarr format 3.
