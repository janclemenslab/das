# DAS
DAS 1.0 segments and annotates audio with Conformer, TCN, TweetyNet, and [WhisperSeg](https://github.com/nianlonggu/WhisperSeg) models.

Follow the [fly song tutorial](https://janclemenslab.org/das/quickstart_fly.html) or [zebra finch tutorial](https://janclemenslab.org/das/quickstart_bird.html) for a worked example with recordings and videos. The [GUI guide](https://janclemenslab.org/das/gui.html) covers annotation, training, and reviewing predictions. The [DAS manual](https://janclemenslab.org/das/) also covers the command line and Python API. For AI-assisted workflows, see the [DAS agent guide](https://github.com/janclemenslab/das/blob/alpha/DAS_AGENT_GUIDE.md).


## Run DAS

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, the recommended launcher for the DAS 1.0 annotation GUI on macOS, Linux, and Windows is:

```shell
uvx --refresh --python 3.14 "das>1.0"
```

uv manages the environment automatically. DAS 1.0 requires Python 3.12 or newer. Check the installed version with `uvx --refresh --python 3.14 "das>1.0" version`. For a persistent `das` command or a named conda environment, see the [quickstart](https://janclemenslab.org/das/quickstart.html).

## Development

From `das.alpha`, create a local environment and install both checkouts in editable mode:

```shell
uv venv --python 3.14
uv pip install --python .venv -e ../xarray-behave.alpha -e ".[dev,doc]"
```

Run `uv run --no-sync das` to open the GUI or `uv run --no-sync pytest` to run the tests in that environment. DAS also supports Python 3.12 and 3.13.

## Usage
See the [Python API guide](https://janclemenslab.org/das/python.html) for worked examples.

```python
import das

checkpoint = das.train(
    data_dir="/path/to/audio",
    output_dir="/path/to/run",
)

written_files = das.predict(
    data_dir="/path/to/new-recordings",
    checkpoint=checkpoint,
    output_dir="/path/to/predictions",
    existing_annotations="skip",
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

## Train and predict from the command line

Training reports the path of a saved checkpoint. Substitute that path for `MODEL.ckpt` in the prediction examples.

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
  --checkpoint MODEL.ckpt \
  --output-dir /path/to/predictions \
  --config /path/to/predict.yaml \
  --evaluate \
  --syllable-tolerance-ms 20
```

```shell
das predict \
  --data-dir /path/to/audio \
  --checkpoint MODEL.ckpt \
  --output-dir /path/to/predictions \
  --config /path/to/predict.yaml \
  --existing-annotations merge \
  --output-suffix _predictions.csv
```

CLI flags and YAML use the same flat field names. Config files can be partial, and `--config` can be provided multiple times. The merge order is defaults, then config files in the order provided, then explicit CLI flags.

`--config` also accepts built-in config names: `fly-pulse`, `fly`, `zebra-finch`, and `tweetynet`. `fly-pulse` selects the 1 ms raw-waveform ConvResNet plus compact TCN. They load through the same merge path as YAML files:

```shell
das train \
  --config fly-pulse \
  --data-dir /path/to/audio \
  --output-dir /path/to/run
```

WhisperSeg uses DAS `.ckpt` checkpoints for training and prediction. The GUI's **Initial model** and **Checkpoint** selectors include the Tiny, Small and Large multispecies [WhisperSeg-AER models](https://huggingface.co/DAS-DeepAudioSegmenter/whisperseg-aer). The CLI accepts the same model names with `--initial-model` and `--checkpoint`. DAS downloads the selected checkpoint on first use and keeps it in the Hugging Face cache:

```shell
das predict --data-dir /path/to/audio --checkpoint whisperseg-aer:small-ms
das train --data-dir /path/to/annotated-audio --encoder whisperseg \
  --initial-model whisperseg-aer:small-ms --output-dir /path/to/run
```

WhisperSeg training defaults to LoRA on a frozen FP16 backbone with the encoder adapters initially frozen. Use `--whisperseg-training-method full` for FP32 fine-tuning. Predictions use the FP16 AER weights. See the [training recipe](https://janclemenslab.org/das/whisperseg.html). Run `das predict --help` to see all model names. You can also select a local DAS WhisperSeg `.ckpt` file.

For native checkpoints, `das predict` uses the saved chunk length, stride, and class names from the trained model. Evaluation works through `das predict --evaluate`, with optional `--split train|val|test` for split-backed datasets.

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
  --encoder-dilations "[1,2,4,8,16]"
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
