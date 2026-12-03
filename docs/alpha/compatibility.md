# Models and data

## Model files

- Conformer, TCN, and TweetyNet use DAS `.ckpt` files.
- Legacy DAS H5 models with adjacent YAML parameters load directly when supported by the native loader. Install `das[legacy]` to enable the Keras fallback for older architectures and `.keras` models. `das convert-legacy` converts H5 TCN models supported by the native loader to `.ckpt`.
- WhisperSeg uses DAS `.ckpt` files for training and prediction. Select a named WhisperSeg AER model to download a compact FP16 checkpoint automatically, or pass a local checkpoint. Original WhisperSeg checkpoints and raw Hugging Face model IDs are not loaded at runtime.

WhisperSeg `.pt` bundles are unsupported. Use a DAS `.ckpt` checkpoint.

WhisperSeg LoRA training checkpoints retain the initialized base weights, added token embeddings, adapters, and tokenizer. Restoring a checkpoint uses this saved state rather than rebuilding the base from its original source. Prediction exports contain the complete merged model.

## Training data

DAS trains directly from annotated audio, including single- and multi-channel recordings, and accepts prebuilt H5 and Zarr DAS datasets. For projects that used a legacy `.npy` dataset folder, train from the original recordings and annotations.

Embeddings, generic transfer learning, self-supervised training, automatic threshold grid search, and binary app downloads are outside this pre-release.

The legacy release tests run predictions with the seven DAS Menagerie models and a `.keras` checkpoint. To run them locally, install the `legacy` extra and pytest, then run `DAS_LEGACY_RELEASE_TESTS=1 python -m pytest -m legacy_release`. Set `DAS_LEGACY_MODEL_DIR` to a local DAS Menagerie directory to use its model files.
