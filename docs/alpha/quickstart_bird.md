# Zebra finch song tutorial

Label the syllables in a repeated motif, train a segmentation model, and apply it to a second recording from the same zebra finch.

## Open the example recording

Download the [training WAV](_static/examples/birdname_130519_110831.1.wav) and the [prediction WAV](_static/examples/birdname_130519_113526.55.wav). These recordings come from the zebra finch song dataset of Jack Goffinet and colleagues. [Original recordings, CC0](https://doi.org/10.7924/r4gq6zn8w) · [DAS zebra finch annotations](https://doi.org/10.25625/ZXJJJY).

Run `uvx --refresh --python 3.14 "das>1.0"`. Choose **File → Open** and select `birdname_130519_110831.1.wav`. Keep **Use audio rate**, set the spectrogram frequency range to **300–8000 Hz**, and select **Load data**. Go to about **6.6 seconds** to see a motif. Use **W** and **S** to zoom and **E** to hear the visible audio.

## Label the repeated syllables

Under **Annotation types**, choose **New** and create a type named `syll1` with **Fixed duration** cleared. Repeat for `syll2` through `syll6`. Give the types distinct colors so you can recognize them across motifs.

Select a type, then click the onset and the offset of a syllable in the spectrogram. Use the same type when that syllable recurs. Drag either boundary to correct its time. Review all motifs in the recording and choose **Save** to write `birdname_130519_110831.1_annotations.csv` beside the WAV.

<figure>
<video controls playsinline preload="none" poster="_static/media/bird-annotations.png" aria-label="Marking zebra finch syllables on the spectrogram">
<source src="_static/media/bird-annotate.mp4" type="video/mp4">
</video>
<figcaption>Use two clicks to label a syllable and select the next type in the sidebar. <a href="_static/media/bird-annotate.mp4">Download annotation video</a>.</figcaption>
</figure>

To try training with complete labels, place the [example annotation CSV](_static/examples/birdname_130519_110831.1_annotations.csv) next to a copy of the training WAV and reopen it.

## Train on the labeled recording

1. Choose **DAS → Train**. On **Model**, set **Model class** to **DAS**, then choose **Zebra Finch** from **Apply Built-in Config...**. In the **Optimization** section, set **learning rate** to `0.001`.
2. On **Setup**, choose **Current audio**, select an output directory, and include all labels. Set **num epochs** to `50`, **batch size** to `8`, **validation fraction** to `0.4`, **test fraction** to `0`, and **Predict after training** to **Do not predict**. DAS splits the open recording into training and validation portions.
3. Select **Start Training** and copy the checkpoint path reported when the run finishes.

<figure>
<video controls playsinline preload="none" poster="_static/media/bird-train.png" aria-label="Training on the labeled zebra finch recording">
<source src="_static/media/bird-train.mp4" type="video/mp4">
</video>
<figcaption>Apply the Zebra Finch preset to the open training recording. <a href="_static/media/bird-train.mp4">Download training video</a>.</figcaption>
</figure>

To use the same training settings from a terminal, put the training WAV and its CSV together in `bird-training`. The movie used CPU training with random seed 42.

```shell
das train --config zebra-finch --data-dir bird-training --output-dir bird-model --split-within-files --validation-fraction 0.4 --test-fraction 0 --batch-size 8 --learning-rate 0.001 --num-epochs 50 --seed 42 --accelerator cpu
```

## Predict and check the second recording

Open `birdname_130519_113526.55.wav` and choose **DAS → Predict**. Apply the **Zebra Finch** preset and select your saved checkpoint. Keep **Current audio**, set **Start** to `0`, leave **Stop** empty, and choose **Start Prediction**. The preset joins syllable fragments separated by gaps up to 5 ms and sets a minimum syllable length of 20 ms.

<figure>
<video controls playsinline preload="none" poster="_static/media/bird-predict.png" aria-label="Predicting syllables in a second zebra finch recording">
<source src="_static/media/bird-predict.mp4" type="video/mp4">
</video>
<figcaption>Apply the saved model to the entire second recording. <a href="_static/media/bird-predict.mp4">Download prediction video</a>.</figcaption>
</figure>

In the filmed run, training stopped after 25 epochs and the model proposed 16 syllables. Inspect the motif around **4 seconds** to see all six types in succession. The proposed labels have names such as `syll1_proposals`. Check their identities and boundaries motif by motif. Add missing syllables and remove false detections. Press **H** to approve all corrected types in view or **G** to approve just the selected proposal type. Choose **Save** to write `birdname_130519_113526.55_annotations.csv`. If a short fit misses syllables, train longer or supply more annotated motifs. Once you train on the second recording, use a different recording for evaluation.
