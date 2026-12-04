# Use DAS in Python

Install DAS in your Python environment as described in the [quickstart](quickstart.md). The GUI, CLI and Python API use the same annotation files and trained checkpoints.

## Train and predict from files

This example trains on a folder of annotated recordings, then writes predictions for a separate folder. `das.train` returns the path of the selected checkpoint.

```python
import das
from das.config import Config

config = Config.from_config_sources(["fly"], mode="train")
checkpoint = das.train(config.copy(data_dir="./training", output_dir="./model"))

written_files = das.predict(
    data_dir="./new-recordings",
    checkpoint=checkpoint,
    output_dir="./predictions",
    existing_annotations="skip",
)
```

File-based prediction returns the paths of the annotation files it writes. If you omit `output_dir`, DAS writes beside each recording and overwrites matching output CSVs by default. Pass `output_dir=""` to return the annotation tables in memory.

## Predict a waveform

```python
import soundfile as sf

waveform, samplerate = sf.read("recording.wav", dtype="float32")
annotations = das.predict(audio=waveform, samplerate=samplerate, checkpoint=checkpoint)
```

For a single waveform, the result is a DataFrame with `name`, `start_seconds` and `stop_seconds` columns. Times are relative to the waveform you supplied. If you pass a crop, add its start time to place those detections on the original recording.
