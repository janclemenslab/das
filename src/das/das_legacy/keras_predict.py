"""Run legacy Keras models through the native DAS prediction pipeline."""

import os
from pathlib import Path

import torch
from torch import nn

from .predict import _normalize_class_types


class _KerasProbabilityModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        import keras

        # Keras otherwise uses its default device, even for CPU inputs.
        with keras.device(str(inputs.device)):
            probabilities = self.model(inputs, training=False)
        if probabilities.ndim != 3 or probabilities.shape[1] != inputs.shape[1]:
            raise ValueError("Legacy DAS inference requires one prediction per audio sample.")
        # DAS postprocessing applies softmax to model outputs.
        return probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny).log()


def load_keras_model(model_path: Path, params: dict) -> tuple[nn.Module, dict, int]:
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras

    if keras.backend.backend() != "torch":
        raise ValueError("DAS legacy inference requires Keras with KERAS_BACKEND=torch set before import.")

    from .keras_models.loading import load_model

    # Match the native Torch loader; Lightning moves the model to the requested device.
    with keras.device("cpu"):
        model = load_model(model_path, params)
    input_shape, output_shape = model.input_shape, model.output_shape
    if len(input_shape) != 3 or len(output_shape) != 3:
        raise ValueError("Legacy DAS inference requires a waveform input and one prediction per audio sample.")
    nb_hist = int(params.get("nb_hist", input_shape[1]))
    if output_shape[1] not in {None, nb_hist}:
        raise ValueError("Legacy DAS inference requires one prediction per audio sample.")
    class_names = [str(name) for name in params["class_names"]]
    if len(class_names) != output_shape[-1]:
        raise ValueError("The legacy parameters and model disagree on the number of classes.")
    runtime_params = {
        "nb_hist": nb_hist,
        "nb_classes": len(class_names),
        "samplerate_x_Hz": float(params.get("samplerate_x_Hz", params.get("sample_rate_hz"))),
        "stride": int(params.get("stride", nb_hist)),
        "data_padding": int(params.get("data_padding", 0) or 0),
        "class_names": class_names,
        "class_types": _normalize_class_types(class_names, params.get("class_types")),
    }
    return _KerasProbabilityModel(model), runtime_params, int(input_shape[-1])
