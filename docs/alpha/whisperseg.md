# WhisperSeg training and prediction

## Starting models and fine-tuning

The model selectors offer the multispecies WhisperSeg-AER checkpoints in Tiny
(`whisperseg-aer:tiny-ms`), Small (`whisperseg-aer:small-ms`) and Large
(`whisperseg-aer:large-ms`) sizes. VAD variants are not included.
Models download on first use.

## WhisperSeg fine-tuning

WhisperSeg fine-tuning defaults to **LoRA** with the encoder frozen for the first
three epochs. The decoder trains throughout; encoder adapters start in epoch 4.

- Frozen FP16 backbone; FP32 adapters and AdamW state.
- Rank 16, alpha 32, no adapter dropout or bias adaptation. Adapters cover encoder
  self-attention, decoder self- and cross-attention q/k/v/out projections, and
  both feed-forward layers in each encoder and decoder block.
- Learning rate `1e-4`, AdamW epsilon `1e-4`, weight decay `0.01`, gradient norm clip 1.
- Microbatch 1, accumulation 4, target length 128, seed 0, validation fraction 0.125.
- Non-reentrant decoder gradient checkpointing and no generation cache during fitting.
- Validation-loss plateau reduction (patience 2, factor 0.5), early stopping
  (patience 5), at most 24 epochs; no linear warmup schedule.

```shell
das train --data-dir /path/to/annotated-audio --encoder whisperseg \
  --initial-model whisperseg-aer:small-ms --output-dir /path/to/run
```

Choose `full` in the GUI or add `--whisperseg-training-method full` to use ordinary
FP32 fine-tuning. **Freeze encoder** is independent of the training method.
When checked, **Unfreeze encoder after N epochs** defaults to 3: it activates
encoder adapters in LoRA mode or encoder weights in full mode after three
completed epochs. Set it to 0 to keep the encoder frozen, or uncheck
**Freeze encoder** to train it from the start. The CLI equivalents are
`--freeze-encoder`, `--unfreeze-encoder-after 3`, and `--no-freeze-encoder`.
`--accumulate-grad-batches` sets accumulation. Explicit settings override defaults.

By default, only the prediction model is kept. Enable **Save resumable checkpoint**
in the GUI or pass `--save-resumable-checkpoint` to retain the training checkpoint
under `checkpoints/`, including the base, adapter and optimizer state for LoRA.
The best LoRA model is always exported into the run folder as a
merged FP16 DAS `.ckpt`, usable for prediction or another fine-tuning run without
an adapter loader. Merging retains the original inference architecture and size.
The selected recipe was developed on Large; quality on other sizes and new
recordings should be checked against representative held-out annotations.

## Audio windows and syllable boundaries

WhisperSeg splits each input recording into model windows. Their duration is
`total_spec_columns * spec_time_step`: normally 1,000 spectrogram columns at
0.0025 seconds per column, giving a 2.5-second window before any frequency/time
scaling. This windowing is handled inside WhisperSeg.

A syllable can cross a window boundary. Training targets clip such syllables to
the visible part of each window. During prediction, WhisperSeg joins the last
event of one window to the first event of the next when their class matches and
the preceding offset exactly equals the following onset. A predicted gap or
class mismatch can still leave fragments.

DAS defaults to **three shifted passes** (`num_trials=3`). Each pass places the
window boundaries at different times, so a syllable cut in one pass can lie
inside a window in another. Matching predictions are then consolidated across
passes. This follows the boundary-handling approach in the
[original WhisperSeg implementation](https://github.com/nianlonggu/WhisperSeg/blob/master/model.py).
It reduces boundary artifacts but does not guarantee their removal. The passes
repeat inference, so three passes require more processing than one. Set
`--num-trials 1` for a single pass. Separate input files or prediction calls are
processed independently; events are not joined across them.

## Decoder token budget

`generation_max_length` limits the **decoder sequence length for each model
window in each pass**, including the decoder prefix. It is not an event count,
an audio-duration limit, or a shared budget for the recording or batch.

An event is encoded as an onset timestamp, a numeric class ID and an offset
timestamp. Each timestamp occupies one token; the class ID can occupy one or
more tokens. Prefix, species and end-of-sequence tokens also consume space.
With the usual three-token decoder prefix, one species token, an end token and
a one-token class ID for every event, the budget is approximately:

| Setting | Decoder tokens per window | Complete events per window |
| --- | ---: | ---: |
| DAS default | 128 | 41 |
| Original WhisperSeg default | 448 | 147 |

Multi-token class IDs or other generated tokens reduce the event capacity. At
2.5 seconds per window, 41 events correspond to roughly 16 events per second
within that window. Dense bursts can exhaust the budget even when the average
event rate over the recording is low.

Generation can stop earlier when the model emits an end token. If it reaches
the cap instead, later events may be omitted, and an incomplete final event is
discarded by the event parser. DAS does not automatically retry that window
with a larger budget. More beams or passes do not increase the token budget of
an individual window.

For dense recordings, inspect predictions for truncation and increase the cap
when needed, for example:

```shell
das predict --data-dir /path/to/wavs --checkpoint /path/to/model.ckpt --generation-max-length 448
```

The larger cap permits longer output; it does not force every window to use all
448 tokens. Longer decoding can increase runtime and decoder-cache memory.
The separate `max_length` setting controls training target length; changing
`generation_max_length` does not change that training limit.
