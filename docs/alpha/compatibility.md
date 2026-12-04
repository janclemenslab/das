# Models and data formats

## Choose a model

| Starting point | What it does |
| --- | --- |
| Conformer | Trains a segmentation model from annotated recordings. The default configuration uses a mel spectrogram. |
| Fly (classic) or Fly pulse | Trains a temporal convolutional network for pulse and sine song (`--config fly`) or for pulse alone (`--config fly-pulse`). |
| Zebra Finch or TweetyNet | Trains a syllable segmentation model with `--config zebra-finch` or `--config tweetynet`. |
| WhisperSeg-AER | Predicts with a pretrained multispecies model or adapts it to your interval labels. See [WhisperSeg training and prediction](whisperseg.md). |

For a native preset in **DAS → Train**, go to **Model**, set **Model class** to **DAS**, then choose the preset under **Apply Built-in Config...**. The CLI equivalent is `--config`. A preset supplies settings for a run. A checkpoint holds the trained weights. For prediction, choose the checkpoint path reported when training finishes.

In the **Model** tab, native architectures offer raw, STFT, mel, convolutional, ConvResNet and Sinc frontends, with linear, LSTM, convolutional and attention decoders. Compare configurations on the same held-out recordings.

## Audio and annotations

For a folder of recordings, place each annotation CSV beside its audio file. For example, `recording01.wav` pairs with `recording01_annotations.csv`. Times are in seconds from the start of the recording. A point has equal start and stop times. An interval has a later stop time.

```text
name,start_seconds,stop_seconds
pulse,0.763,0.763
sine,1.200,1.850
```

The GUI can also save a `channel` column. Numbered channels start at zero. Use **File → Import annotations** in the GUI to map columns from another delimited text table.

### Partially annotated recordings

For native DAS training, unlabeled time in a reviewed region counts as background. If you have checked only part of a recording, train on a fully reviewed clip or add point events named `annotation_start` and `annotation_end` around each reviewed stretch. Include the silence between sounds when reviewing that stretch. In the GUI, create each marker as a fixed-duration type with duration zero.

```text
name,start_seconds,stop_seconds
annotation_start,3,3
pulse,3.54,3.54
sine,4.2,4.75
annotation_end,7,7
```

## Supported inputs and outputs

| Use | Formats |
| --- | --- |
| Recorded audio | WAV, FLAC, AIFF, and other formats decodable by the installed SoundFile library. |
| Audio arrays | HDF5, HDF5-backed MATLAB, Zarr directory stores, NumPy `.npy` and `.npz` files, and raw `.mmap` files. Supply the sample rate and dataset key when the container lacks them. Raw memory maps also require a dtype and shape. |
| Training labels | DAS annotation CSV or WhisperSeg-style JSON interval files paired with the audio. Native DAS also accepts CSV manifests with a `filepath` column. |
| Native training datasets | HDF5 or Zarr stores containing `train/x` waveforms, `train/y` targets, sample rates and class names. Optional `val` and `test` groups hold separate splits. Use **DAS → Export training package...** to write a portable HDF5 file. |
| GUI recording archives | Zipped Zarr format 3 archives saved and opened from the File menu. |
| Predictions | Annotation CSVs on disk or pandas DataFrames via the [Python API](python.md). |
