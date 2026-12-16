# Annotate recordings in the GUI

Start the GUI with `uvx --refresh --python 3.14 "das>1.0"`, or run `das` if you have installed it. Choose **Open** and select a recording. For a WAV file such as `courtship.wav`, DAS looks for `courtship_annotations.csv` in the same folder. Select **Load data** to open the recording and its annotations. To open it directly with the default settings, run `uvx --refresh --python 3.14 "das>1.0" courtship.wav --skip-dialog`.

For an ethodrome recording, choose **File → Open**. Select the recording folder and click **Open**, or double-click the folder to browse inside and select a specific `*_daq.h5` or `daq.h5` file. DAS opens the folder with that recording selected. Other audio files open individually.

Run `das train` or `das predict` without arguments to open its setup window directly.

![The DAS startup window. Open in the toolbar opens a recording.](_static/media/workspace.png)

## Find a sound

![DAS annotation window showing annotation types and a table on the left, with the waveform, spectrogram, and event timeline on the right.](_static/media/fly-annotations.png)

Drag the **Playhead** slider to browse the recording. Use **Waveform**, **Spectrogram**, and **Events** in the toolbar to choose which views to display. The event timeline shows a lane for each visible annotation type. For multichannel audio, select a channel in the plot or turn on **Audio → Auto-select loudest channel** to follow the loudest channel as the window advances.

| Action | Key |
| --- | --- |
| Start or pause playback | `Space` |
| Listen to the visible window | `E` |
| Jump back or forward by half the visible window | `A` / `D` |
| Zoom in or out in time | `W` / `S` |
| Go to the previous or next annotation of the selected type | `K` / `L` |

To focus on a frequency range, open the spectrogram settings using the button in the plot. To filter the audio itself, choose **Audio → Band-pass Filter…** and set the cutoffs in hertz.

## Mark and edit sounds

Under **Annotation types**, click **New**, enter a name, and choose a color. Select the type in the sidebar, pause playback, and click in the waveform or spectrogram.

| What to mark | Type settings | Where to click |
| --- | --- | --- |
| A point, such as a pulse peak | Check **Fixed duration** and set **Duration** to `0` seconds | Once at the peak |
| An interval, such as a syllable | Clear **Fixed duration** | Once at onset and once at offset |
| A window of a set length | Check **Fixed duration** and enter its length in seconds | Once at the center |

Click **Table** to show the annotations in the sidebar. Click a row to center it in the plots. Double-click **Event**, **Start (s)**, or **Stop (s)** to edit that value. Enable **Follow visible time range** to restrict the rows to the current window. To adjust boundaries directly on the plot, enable **Annotations → Allow moving annotations** and drag the boundary. Right-click a mark to delete it. The lock beside each annotation type protects its marks from edits.

### Detect sounds by threshold

For repeated sounds such as a pulse train, select the annotation type and pause on a representative window. Click **Threshold** to display the amplitude envelope. Adjust **Envelope** (smoothing in seconds) and the threshold until the peaks of interest cross the line. Set **Min gap** to the minimum spacing between peak detections. Click **Generate** to add the detected peaks to the selected type in the visible window. For intervals, enable **Duration filter** and set the allowed durations before generating. Review the marks in the waveform or table.

The video shows a fly recording with the threshold set to `0.035` and **Min gap** set to `0.020` seconds. **Generate** marks 14 peaks in the selected `pulse_proposals` type.

<video controls playsinline preload="none" width="100%" poster="_static/media/threshold.png" aria-label="Detecting pulse peaks by thresholding the waveform">
  <source src="_static/media/threshold.mp4" type="video/mp4">
  <a href="_static/media/threshold.mp4">Watch the pulse detection example.</a>
</video>

## Save or import annotations

Click **Save** and keep the suggested `<recording-stem>_annotations.csv` filename to reload the labels automatically with the audio. The CSV records each annotation's `name`, `start_seconds`, and `stop_seconds`. A point has identical start and stop times. **Save channel information** includes the channel in the CSV.

To keep a recovery copy, open **File → Settings…**, check **Autosave annotations every**, and choose an interval in minutes. Autosave is off by default. When enabled, it checks for edits every minute unless you choose another interval.

Autosave starts only after you save an annotation CSV or open a recording with an existing annotation CSV. For example, if you save to `reviewed/song.csv`, DAS writes subsequent edits to `reviewed/song.autosave.csv`. Autosave pauses if you move or delete the original CSV. Click **Save** to update the original or choose a new location.

To recover edits, reopen the recording, click **Import**, select the autosave CSV, and choose **Replace** after reviewing the preview. Click **Save** to keep the restored annotations.

To bring in a label table, click **Import** and select the delimited text file. In the preview, map the name, start, and stop columns. Choose seconds or zero-based samples at the recording's sample rate, then click **Import**. Choose whether to merge the labels with the ones on screen or replace them. Click **Save** to keep the result.

To save and reopen the assembled recording as a zipped Zarr dataset, use **File → Save dataset** and **File → Load dataset**.

## Train a model

1. Save each annotated WAV recording and its matching `_annotations.csv` in the same folder. If you have labeled only part of a recording, mark each fully reviewed stretch with point annotations named `annotation_start` and `annotation_end`. Native DAS training uses the whole recording when these markers are absent.
2. Click **Train** in the toolbar to open **DAS Train**. For a native DAS model, open **Model**, set **Model class** to **DAS**, then choose the fly or zebra finch preset under **Apply Built-in Config...**. For WhisperSeg, see the [WhisperSeg training guide](whisperseg.md).
3. Return to **Setup**. Choose **Local file or folder** as the data source and select the folder, or choose **Current audio** to train on the recording in the viewer. Set the output directory and click **Start Training**. The training log appears at the bottom of the window. Select **Save Config** to reuse the settings.

### Train on a cluster

Choose **DAS → Export training package...** and select the folder containing the saved audio and annotation CSVs. Choose a new `.h5` filename. Under **Split by**, choose **files** to keep each recording in one split or **samples** to divide each recording's annotated time chronologically. Set the validation and test fractions, then click **Export**. Recordings in one package must have the same number of channels.

![Export training package dialog with a destination filename, split method, and validation and test fractions.](_static/media/export-training-package.png)

Copy the HDF5 file to the training machine. It contains the waveforms, labels, and splits for native DAS training. For example, to train with the fly preset, run

```shell
das train --data-dir training.h5 --output-dir run --config fly
```

## Predict and review

Open a recording and click **Predict** in the toolbar to open **DAS Predict**. Select **Current audio** and choose a trained `.ckpt` under **Checkpoint**. Set **Start** and **Stop** in seconds if you want to process an excerpt, then click **Start Prediction**.

For a native DAS checkpoint, **Model → Postprocessing** controls which detections to keep. Increase the event threshold to require stronger probability peaks. For a single segment label plus background with the `binary_mask` postprocessor, the low segment threshold sets the interval boundaries and the high threshold determines whether the interval is kept.

DAS adds the detections to types ending in `_proposals`. For example, select `pulse_proposals`, correct the marks in the visible window, then press `G` to move them into `pulse`. Press `H` to approve all proposal types in the visible window. Continue through the recording and click **Save** to write the reviewed annotations.

To process recordings on disk, choose **File or folder** in the prediction dialog. Set an output directory to keep predictions separate from the input annotations. For worked examples, see [Annotate fly song](quickstart_fly.md) and [Annotate birdsong](quickstart_bird.md).
