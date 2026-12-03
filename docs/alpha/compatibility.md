# Models and data

## Models

| Model | Training and prediction support |
|---|---|
| Conformer | Train from scratch and predict from native DAS `.ckpt` files. |
| DAS-style TCN | Train from scratch and predict from native DAS `.ckpt` files. The Fly and Zebra Finch presets cover classic DAS configurations. |
| TweetyNet | Train from scratch and predict from native DAS `.ckpt` files. A separate preset selects this encoder. |
| WhisperSeg-AER | Fine-tune and predict with DAS WhisperSeg `.ckpt` files. The named Tiny, Small, and Large multispecies models download on first use. |
| Legacy DAS | Predict with H5 weights and adjacent YAML parameters. Convert compatible H5 TCN models to native `.ckpt` files with `das convert-legacy`. Install `das[legacy]` for the Keras fallback and `.keras` archives. |

Native DAS models offer raw, STFT, mel, convolutional, ConvResNet, and Sinc frontends and linear, LSTM, convolutional, and attention decoders. Converted DAS checkpoints can also use legacy STFT and upsampling layers.

Runtime WhisperSeg model loading accepts DAS checkpoints and the named AER models. Original WhisperSeg `.pt` bundles and raw Hugging Face model IDs are unsupported.

WhisperSeg LoRA training checkpoints retain the initialized base weights, added token embeddings, adapters, and tokenizer. Restoring a checkpoint uses this saved state rather than rebuilding the base from its original source. Prediction exports contain the complete merged model.

## Data formats

| Use | Formats |
|---|---|
| Recorded audio | WAV, FLAC, AIFF, and other files that the installed SoundFile library can decode. Single- and multi-channel recordings are supported. |
| Audio arrays | HDF5, HDF5-backed MATLAB files with a compatible audio dataset, Zarr directory stores, NumPy `.npy` and `.npz`, and raw `.mmap` files. Use container metadata, an `.audio.json` sidecar, or samplerate and dataset options as appropriate. Raw memory maps also need a dtype and shape. |
| Training labels | DAS CSV tables and WhisperSeg-style JSON interval files. WhisperSeg pairs a label file with each recording. Native DAS also accepts CSV manifests with a `filepath` column. |
| Prebuilt DAS training datasets | HDF5 and Zarr stores with `train/x` waveforms and `train/y` dense targets, optional `val` and `test` splits, sample rates and class names. Export portable HDF5 packages from the DAS menu for native models. |
| GUI recording archives | Zipped Zarr format 3 archives contain an xarray-behave recording. |
| Predictions | DAS annotation CSV files or Pandas DataFrames through the Python API. The API also accepts in-memory waveforms with their sampling rate. |

The legacy release tests run predictions with the seven DAS Menagerie models and a `.keras` checkpoint. To run them locally, install the `legacy` extra and pytest, then run `DAS_LEGACY_RELEASE_TESTS=1 python -m pytest -m legacy_release`. Set `DAS_LEGACY_MODEL_DIR` to a local DAS Menagerie directory to use its model files.
