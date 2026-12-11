"""Published WhisperSeg-AER checkpoints available in DAS."""

MODEL_REPO = "DAS-DeepAudioSegmenter/whisperseg-aer"

MODEL_OPTIONS = {
    "whisperseg-aer:tiny-ms": ("WhisperSeg-AER · Tiny", "whisperseg-tiny-ms-cmp-fp16.ckpt"),
    "whisperseg-aer:small-ms": ("WhisperSeg-AER · Small", "whisperseg-small-ms-cmp-fp16.ckpt"),
    "whisperseg-aer:large-ms": ("WhisperSeg-AER · Large", "whisperseg-large-ms-cmp-fp16.ckpt"),
}


def resolve_model_checkpoint(source: str, *, verbose: bool = False) -> str:
    """Download a named release checkpoint on first use, using the Hub cache."""
    if source not in MODEL_OPTIONS:
        return source
    from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache

    filename = MODEL_OPTIONS[source][1]
    if verbose:
        cached_path = try_to_load_from_cache(MODEL_REPO, filename)
        if isinstance(cached_path, str):
            print(f"Model found in cache {constants.HF_HUB_CACHE}.", flush=True)
        else:
            print(
                f"Model not found in cache {constants.HF_HUB_CACHE}. Downloading from {constants.ENDPOINT}/{MODEL_REPO}.",
                flush=True,
            )
    return hf_hub_download(repo_id=MODEL_REPO, filename=filename, token=False)
