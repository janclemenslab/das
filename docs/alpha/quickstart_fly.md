# Fly song tutorial

Train a model to mark two sounds in a courtship recording of *Drosophila melanogaster*. A single time identifies a pulse. A start and stop time identify a sine bout.

## Open the example recording

Download the [18-second excerpt](_static/examples/Dmel_male_0-18.wav) and the [full recording](https://github.com/janclemenslab/DAS/releases/download/data/Dmel_male.wav). The excerpt starts at time zero in the full recording. David Stern recorded this male courting a female at HHMI Janelia. [Recording methods](https://doi.org/10.1186/1741-7007-12-38).

Run `uvx --refresh --python 3.14 "das>1.0"`, choose **File → Open**, and select `Dmel_male_0-18.wav`. Keep **Use audio rate**, set the spectrogram frequency range to **50–1000 Hz**, then select **Load data**. Play the displayed audio with **E**. Pulses appear as sharp peaks in the waveform. Sine song forms a sustained low-frequency band in the spectrogram.

## Mark pulses and sine bouts

1. Under **Annotation types**, choose **New**. Name the type `pulse`, enable **Fixed duration**, and set the duration to **0 seconds**. Select this type and click the peak of each pulse.
2. Create a second type named `sine` and clear **Fixed duration**. Click the beginning and then the end of each sine bout. Drag a boundary to correct it.
3. Review the full 18 seconds, including the gaps, and choose **Save**. Keep the suggested filename, `Dmel_male_0-18_annotations.csv`, next to the WAV.

<figure>
<video controls playsinline preload="none" poster="_static/media/fly-annotations.png" aria-label="Annotating pulses and sine bouts in the fly recording">
<source src="_static/media/fly-annotate.mp4" type="video/mp4">
</video>
<figcaption>Mark a sine bout by its boundaries and a pulse by its peak. <a href="_static/media/fly-annotate.mp4">Download annotation video</a>.</figcaption>
</figure>

To start with a labeled excerpt, place the [example annotation CSV](_static/examples/Dmel_male_0-18_annotations.csv) beside a copy of the training WAV and reopen it. Keeping the copy in a separate folder preserves your own labels.

## Train on the excerpt

1. Choose **DAS → Train**. On the **Model** tab, choose **DAS** under **Model class**. Under **Apply Built-in Config...**, select **Fly (classic)**. Under **Optimization**, set **learning rate** to `0.001`.
2. On **Setup**, select **Current audio**, choose an output directory, and include all labels. Set **num epochs** to `50`, **batch size** to `8`, **validation fraction** to `0.4`, **test fraction** to `0`, and **Predict after training** to **Do not predict**.
3. Choose **Start Training**. DAS splits the open excerpt into training and validation portions. When training finishes, copy the checkpoint path from the log.

<figure>
<video controls playsinline preload="none" poster="_static/media/fly-train.png" aria-label="Training a fly song model from the annotated excerpt">
<source src="_static/media/fly-train.mp4" type="video/mp4">
</video>
<figcaption>Train on the open recording and find the saved checkpoint. <a href="_static/media/fly-train.mp4">Download training video</a>.</figcaption>
</figure>

To use the same training settings from a terminal, put the training WAV and its CSV together in `fly-training`. The movie used CPU training with random seed 42.

```shell
das train --config fly --data-dir fly-training --output-dir fly-model --split-within-files --validation-fraction 0.4 --test-fraction 0 --batch-size 8 --learning-rate 0.001 --num-epochs 50 --seed 42 --accelerator cpu
```

## Predict the next minute

Open `Dmel_male.wav` and choose **DAS → Predict**. Select **Fly (classic)**, choose the checkpoint from training, and keep **Current audio**. Set **Start** to `18` seconds and **Stop** to `78` seconds. Under **Model → Postprocessing**, set the event threshold to `0.20` and the minimum event spacing to `15 ms`. Set the low and high segment thresholds to `0.25` and `0.40`. These settings pick up the relatively low probability peaks for pulses in this example. Choose **Start Prediction**.

<figure>
<video controls playsinline preload="none" poster="_static/media/fly-predict.png" aria-label="Predicting fly song in a selected time range">
<source src="_static/media/fly-predict.mp4" type="video/mp4">
</video>
<figcaption>Choose a checkpoint and restrict prediction to part of the full recording. <a href="_static/media/fly-predict.mp4">Download prediction video</a>.</figcaption>
</figure>

The filmed run proposed 260 pulses and 15 sine intervals in that minute. Go to about **18.3 seconds** to inspect the first pulse train, or **68.5 seconds** to see pulses alongside sine proposals as in the video. Compare `pulse_proposals` and `sine_proposals` against the waveform and spectrogram. Add missed sounds, remove false detections, and adjust boundaries. Press **H** to approve the corrected proposals in view and **Save** to write the annotations. These counts depend on the training labels and fit. To improve the model, add more reviewed examples of both types and reserve a separate recording to assess accuracy. If you reuse just the reviewed minute for training, mark its [annotation range](compatibility.md#partially-annotated-recordings).
