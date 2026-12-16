# DAS 1.0

DAS (Deep Audio Segmenter) helps you annotate sounds in single- and multichannel recordings. Mark examples in the waveform or spectrogram, train a model on the reviewed audio, and use it to propose labels for another recording.

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, launch the annotation window with:

```shell
uvx --refresh --python 3.14 "das>1.0"
```

For a first session, follow the [fly song tutorial](quickstart_fly.md) to mark individual pulses and sine bouts, or the [zebra finch tutorial](quickstart_bird.md) to label syllables. Each includes recordings, example annotations, and short videos of the annotation, training, and prediction steps.

```{toctree}
:maxdepth: 1
:caption: Get started

quickstart
quickstart_fly
quickstart_bird
```

```{toctree}
:maxdepth: 1
:caption: Guides

gui
compatibility
python
whisperseg
legacy
```

## Cite DAS

Steinfath, Palacios-Muñoz, Rottschäfer, Yuezak and Clemens (2021). [Fast and accurate annotation of acoustic signals with deep neural networks](https://doi.org/10.7554/eLife.68837). [Source code on GitHub](https://github.com/janclemenslab/das).
