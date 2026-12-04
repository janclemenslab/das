# WhisperSeg training and prediction

DAS uses [WhisperSeg](https://github.com/nianlonggu/WhisperSeg) to detect the start and end of vocalizations. The pretrained [WhisperSeg-AER checkpoints for DAS](https://huggingface.co/DAS-DeepAudioSegmenter/whisperseg-aer) are available on Hugging Face.

## Predict with a pretrained model

Choose **DAS → Predict** and select a pretrained model in **Checkpoint**, or pass its name to `das predict`. DAS downloads the model from Hugging Face on first use and reuses the cached copy. The three multispecies checkpoints are `whisperseg-aer:tiny-ms`, `whisperseg-aer:small-ms`, and `whisperseg-aer:large-ms`.

```shell
das predict --data-dir recordings --checkpoint whisperseg-aer:small-ms --output-dir predictions
```

This writes a CSV for each recording in `predictions`. Review the detected syllables in the [annotation GUI](gui.md). To score them against manual annotations in the input folder, add `--evaluate`.

## Fine-tune on your labels

Pair each recording with its annotation file, for example `song01.wav` and `song01_annotations.csv`. Use start and stop times to mark each syllable. In **DAS → Train**, open the **Model** tab, set **Model class** to **whisperseg-aer**, and select a checkpoint under **Initial model**. The equivalent terminal command is below.

```shell
das train --data-dir annotated --encoder whisperseg --initial-model whisperseg-aer:small-ms --output-dir run
```

WhisperSeg uses low-rank adaptation (LoRA) by default. The FP16 backbone stays frozen while FP32 adapters learn from the annotations. Decoder adapters train from the first epoch. Encoder adapters start after three completed epochs. The following settings control the fit.

| Setting | LoRA default |
| --- | --- |
| Adapter placement | Encoder and decoder attention projections and both feed-forward layers, rank 16, alpha 32, dropout 0 |
| Optimizer | AdamW, learning rate `1e-4`, epsilon `1e-4`, weight decay `0.01`, gradient norm clip 1 |
| Batch and targets | One clip per microbatch, gradients accumulated over four microbatches, training target length 128 tokens |
| Validation | Fraction 0.125, seed 0, learning rate reduced by half after a plateau (patience 2) |
| Stopping | Early stopping patience 5, maximum 24 epochs |

Use `--unfreeze-encoder-after 0` with the default frozen encoder to train only the decoder adapters. Use `--no-freeze-encoder` to train both sets of adapters from the first epoch. For full FP32 fine-tuning, select `full` as the training method or pass `--whisperseg-training-method full`. That method trains the encoder from the start by default. Enable **Freeze encoder** to delay it.

DAS exports the best LoRA fit as a merged FP16 `.ckpt` in `run`. Copy the checkpoint path printed at the end of training and use it in place of `whisperseg-aer:small-ms` for prediction. To resume an interrupted fit, enable **Save resumable checkpoint** or pass `--save-resumable-checkpoint` when training. Use the resulting checkpoint from `run/checkpoints` as **Initial model** when continuing the fit on the same data.

## Syllables at window boundaries

WhisperSeg processes each recording in windows. Window duration is the number of spectrogram columns times the time step. For example, 1,000 columns at 2.5 ms give 2.5 seconds of audio. The time step can vary with the model and recording settings.

Training clips a syllable that crosses a window edge to its visible portion. During prediction, WhisperSeg rejoins two fragments across adjacent windows if their class matches and the offset of the first equals the onset of the second. A gap or a class mismatch can leave separate detections.

By default, WhisperSeg makes three passes with shifted window boundaries and consolidates matching predictions across passes. A syllable that falls on an edge in one pass can lie inside a window in another. Set `--num-trials 1` for faster single-pass prediction. Each recording is processed independently.

## Dense sequences and the decoder token limit

WhisperSeg writes each detected syllable as an onset timestamp, a numeric class ID, and an offset timestamp. `--generation-max-length` caps the decoder tokens in **one window of one pass**. With the default limit of 128, a three-token decoder prefix, one species token, one end token, and a one-token ID per syllable, about 41 complete syllables fit. Multi-token class IDs reduce that capacity.

If detections disappear toward the ends of densely packed windows, try a larger token limit, then compare the results against manually labeled examples. For example, a limit of 448 allows about 147 syllables under the same assumptions.

```shell
das predict --data-dir recordings --checkpoint whisperseg-aer:small-ms --output-dir predictions-448 --generation-max-length 448
```

The decoder can finish early. Longer outputs can increase runtime and memory use. For training, `--max-length` independently sets the target sequence length.
