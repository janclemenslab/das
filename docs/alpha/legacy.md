# Legacy DAS users

If you have 0.x annotations or a trained model, you can usually keep using them in the current DAS. If your work depends on a 0.x training script, a NumPy training directory, or an older recording archive, install DAS 0.33.2 in a separate environment.

## Reuse your recordings and models

| What you have | How to use it |
| --- | --- |
| Audio and an annotation CSV | Keep `bird.wav` and `bird_annotations.csv` together and open the audio in DAS. The CSV uses `name`, `start_seconds`, and `stop_seconds`. Equal start and stop times identify a point event. Use **File → Import annotations** for a table with a different name or column layout. |
| A trained DAS model | Keep the weights and parameters together, for example `bird_model.h5` and `bird_params.yaml`. Open the audio, choose **DAS → Predict**, and select the model file. Compatible TCN models load directly. For a `.keras` archive or an H5 model that requires Keras, launch the GUI with `uvx --refresh --python 3.14 --from "das[legacy]>1.0" das`. Supply the matching YAML in both cases. |
| A prebuilt HDF5 or Zarr training dataset | Pass the HDF5 file or `.zarr` directory to `das train --data-dir`. DAS reads `train/x` (waveforms), `train/y` (targets) and the sample-rate metadata. It also reads the validation and test splits when present. |
| A training directory ending in `.npy` | Train from the original audio and annotation CSVs, or use 0.33.2 to train directly from the directory. To build a portable HDF5 dataset from the audio and CSVs, choose **DAS → Export training package** in the current GUI. |
| A GUI recording saved as a zipped Zarr format 2 archive | Open it in 0.33.2. To bring the audio and annotations into the current GUI, use **File → Export for DAS** in 0.33.2, select WAV and the full recording time range, and keep the exported CSV beside the WAV. The current GUI reads recording archives in Zarr format 3. |
| An etho recording with automatic annotations in a sidecar such as `*_song.h5` or `*_vibration.h5` | Open the recording with those annotations in 0.33.2 and save the annotations as CSV. Import that CSV alongside the audio in the current GUI. |

## Adapt a workflow

- **Launch and annotate.** Start DAS with `uvx --refresh --python 3.14 "das>1.0"`. Choose a type in the sidebar. Set its fixed duration to zero for a point, or clear **Fixed duration** to mark an interval with two clicks. The [GUI guide](gui.md) shows how to edit, approve and save the labels.
- **Train.** In 1.0 you can train directly from audio/CSV pairs or a prebuilt HDF5 or Zarr dataset. New runs produce a `.ckpt` for prediction. To repeat a 0.x training script with its original Keras architecture and arguments, use the 0.x environment.
- **Predict and evaluate.** To reuse a supported H5 model from a terminal, run `das predict --data-dir recordings --checkpoint bird_model.h5 --output-dir predictions` with its YAML alongside it. To score predictions against reviewed labels, add `--evaluate`. For scripts that call `das evaluate` or use the 0.x Python interfaces, see the [current command-line workflow](quickstart.md) and [Python examples](python.md), or run the scripts in 0.33.2.

## Install DAS 0.33.2

DAS 0.33.2 is the latest 0.x release. Create a separate Conda environment so you can switch between installations.

**Windows and Linux**

```shell
conda create -n das-legacy -c conda-forge --strict-channel-priority python=3.14 pyside6 ffmpeg "numcodecs<0.16" uv -y
```

**macOS**

```shell
conda create -n das-legacy -c conda-forge --strict-channel-priority python=3.14 pyside6 ffmpeg "numcodecs<0.16" "libopenblas=*=*pthreads*" uv -y
```

Then install the pinned release, check the version, and start its GUI on any of these systems.

```shell
conda activate das-legacy
uv pip install "das==0.33.2" --torch-backend=auto
das version
das gui
```

To return to your usual DAS installation, run `conda deactivate`. The [DAS 0.33.2 manual](https://github.com/janclemenslab/das/tree/v0.33.2/docs) describes the 0.x workflows. For a workflow that specifically requires TensorFlow, see the [installation guide for the TensorFlow release](https://github.com/janclemenslab/das/blob/v0.33.2/docs/install_tf.md).
