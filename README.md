# DAS
DAS 1.0a6 segments and annotates audio with Conformer, TCN, TweetyNet, and WhisperSeg models.

For AI agents using DAS, see the [DAS 1.0 agent guide](DAS_AGENT_GUIDE.md).


## Run DAS

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, the recommended launcher for the DAS 1.0 annotation GUI on macOS, Linux, and Windows is:

```shell
uvx das
```

uv manages the environment automatically. During the 1.0 alpha, a fresh `uvx das` can select the stable 0.33 series. Check with `uvx das version`. To launch **this alpha** now, run this from the directory containing both checkouts:

```shell
uvx --python 3.14 --from ./das.alpha --with ./xarray-behave.alpha das
```

Once 1.0a6 is published on PyPI, use `uvx das@1.0a6` to select it explicitly. For a persistent `das` command or a named conda environment, see the [quickstart](docs/alpha/quickstart.md).

## Development

From `das.alpha`, create a local environment and install both checkouts in editable mode:

```shell
uv venv --python 3.14
uv pip install --python .venv -e ../xarray-behave.alpha -e ".[dev,doc]"
```

Run `uv run --no-sync das` to open the GUI or `uv run --no-sync pytest` to run the tests in that environment. DAS also supports Python 3.12 and 3.13.

When upgrading PyTorch in an environment that also has torchvision installed, upgrade them together:

```shell
uv pip install --upgrade torch torchvision torchaudio
uv pip check
```

Mismatched PyTorch and torchvision binaries can cause an [MPS crash at shutdown](https://github.com/pytorch/pytorch/issues/188812).

## Usage
Python API:

```python
import das

checkpoint = das.train(
    data_dir="/path/to/audio",
    output_dir="/path/to/run",
)

written_files = das.predict(
    data_dir="/path/to/audio",
    checkpoint=checkpoint,
    existing_annotations="merge",
)

annotations = das.predict(
    audio=waveform,
    samplerate=16_000,
    checkpoint=checkpoint,
)
```

Prediction writes each annotation CSV next to its audio file by default. Set `output_dir="/path/to/predictions"` to collect them in one directory. Set `output_dir=""`, or pass raw `audio`, to return annotation DataFrames instead of writing prediction CSV files. Training still writes to `./` by default.
Prediction handles existing output CSV files with `existing_annotations="skip"`, `"overwrite"` (default), or `"merge"`. The CLI equivalent is `--existing-annotations`.

Native training reads annotated audio and prebuilt HDF5 or Zarr datasets. To train on a cluster, choose **DAS → Export training package...**, transfer the resulting file, and run `das train --data-dir training.h5 --output-dir run`.

Minimal CLI:

```shell
das train \
  --data-dir /path/to/audio \
  --output-dir /path/to/run \
  --config /path/to/train.yaml \
  --frontend mel \
  --batch-size 16
```

```shell
das predict \
  --data-dir /path/to/audio \
  --checkpoint /path/to/run/checkpoints/best-epoch=000.ckpt \
  --output-dir /path/to/predictions \
  --config /path/to/predict.yaml \
  --evaluate \
  --syllable-tolerance-ms 20
```

```shell
das predict \
  --data-dir /path/to/audio \
  --checkpoint /path/to/run/checkpoints/best-epoch=000.ckpt \
  --output-dir /path/to/predictions \
  --config /path/to/predict.yaml \
  --existing-annotations merge \
  --output-suffix _frames.csv
```

CLI flags and YAML use the same flat field names. Config files can be partial, and `--config` can be provided multiple times. The merge order is defaults, then config files in the order provided, then explicit CLI flags.

`--config` also accepts built-in config names: `fly-pulse`, `fly`, `zebra-finch`, and `tweetynet`. `fly-pulse` selects the 1 ms raw-waveform ConvResNet plus compact TCN. They load through the same merge path as YAML files:

```shell
das train \
  --config fly-pulse \
  --data-dir /path/to/audio \
  --output-dir /path/to/run
```

For compatibility with legacy model architectures and `.keras` exports, install `das[legacy]`. The extra uses Keras with the existing PyTorch runtime. Pass the `.h5` or `.keras` file or the shared trunk path to `--checkpoint` and keep the parameters YAML next to the model:

```shell
das predict \
  --data-dir /path/to/audio \
  --checkpoint /path/to/test \
  --output-dir /path/to/predictions
```

Legacy H5 TCN models supported by the native loader can also be converted once to a Torch checkpoint that loads through `DASModel.load_from_checkpoint()`:

```shell
das convert-legacy \
  --checkpoint /path/to/test \
  --output /path/to/test.ckpt
```

The converted checkpoint can then be passed to `das predict` like any native checkpoint.

WhisperSeg uses DAS `.ckpt` checkpoints for training and prediction. The GUI's **Initial model** and **Checkpoint** selectors include the Tiny, Small and Large multispecies [WhisperSeg-AER models](https://huggingface.co/DAS-DeepAudioSegmenter/whisperseg-aer). The CLI accepts the same model names with `--initial-model` and `--checkpoint`. DAS downloads the selected checkpoint on first use and keeps it in the Hugging Face cache:

```shell
das predict --data-dir /path/to/audio --checkpoint whisperseg-aer:small-ms
das train --data-dir /path/to/annotated-audio --encoder whisperseg \
  --initial-model whisperseg-aer:small-ms --output-dir /path/to/run
```

WhisperSeg training defaults to LoRA on a frozen FP16 backbone with the encoder adapters initially frozen. Use `--whisperseg-training-method full` for FP32 fine-tuning. Predictions use the FP16 AER weights. See the [training recipe](docs/alpha/whisperseg.md). Run `das predict --help` to see all model names. Local DAS `.ckpt` files remain supported; WhisperSeg `.pt` bundles and raw Hugging Face model IDs are unsupported.

For native checkpoints, `das predict` uses the saved chunk length, stride, and class names from the trained model. Legacy DAS models use the saved legacy window size, stride, and class labels from the model params. Evaluation works through `das predict --evaluate`, with optional `--split train|val|test` for split-backed datasets.

Print a starter config for a subcommand:

```shell
das train --print-config
```

Save the effective config for a run:

```shell
das train \
  --data-dir /path/to/audio \
  --output-dir /path/to/run \
  --encoder tcn \
  --save-config /path/to/run-config.yaml
```

Segment detection uses adjustable low and high hysteresis thresholds. The CLI, YAML config, and GUI Train and Predict dialogs expose these thresholds, event thresholds and spacing, and manual postprocessing settings.

Built-in TCN encoder example:

```shell
das train \
  --data-dir /path/to/audio \
  --output-dir /path/to/run \
  --encoder tcn \
  --encoder-hidden-size 32 \
  --encoder-num-layers 4 \
  --encoder-dilations [1,2,4,8,16]
```

Example flat config:

```yaml
mode: train
data_dir: /path/to/audio
output_dir: /path/to/run
batch_size: 16
num_time_steps: 2048
frontend_type: raw
encoder_type: tcn
encoder_hidden_size: 16
encoder_num_layers: 2
encoder_dilations: [1, 2, 4, 8]
decoder_type: linear
learning_rate: 0.01
num_epochs: 20
```
