"""Inference-only Keras checkpoint loading adapted from DAS 0.33."""

import json
import logging
from pathlib import Path

import h5py
import keras
import numpy as np

from .architectures import model_dict
from .kapre import backend as kapre_backend
from .kapre.time_frequency import Spectrogram
from .tcn.tcn_new import TCN as TCNNew


class _LegacySlicingOpLambda(keras.layers.Layer):
    """Keras 3 replacement for TensorFlow's serialized ``x[..., None]`` op."""

    def call(self, inputs):
        return keras.ops.expand_dims(inputs, axis=-1)


DEFAULT_CUSTOM_OBJECTS = {
    "Spectrogram": Spectrogram,
    "SlicingOpLambda": _LegacySlicingOpLambda,
    "TCN": TCNNew,
}


def _load_legacy_h5_weights(model: keras.Model, filename: Path) -> None:
    """Strictly load legacy Keras HDF5 weights in saved layer order."""
    with h5py.File(filename, "r") as file:
        group = file["model_weights"] if "model_weights" in file else file
        saved_layers = []
        for raw_layer_name in group.attrs.get("layer_names", []):
            layer_name = raw_layer_name.decode() if isinstance(raw_layer_name, bytes) else raw_layer_name
            layer_group = group[layer_name]
            weight_names = []
            values = []
            for raw_weight_name in layer_group.attrs.get("weight_names", []):
                weight_name = raw_weight_name.decode() if isinstance(raw_weight_name, bytes) else raw_weight_name
                weight_names.append(weight_name.removesuffix(":0"))
                values.append(np.asarray(layer_group[weight_name]))
            if values:
                saved_layers.append((layer_name, weight_names, values))

    model_layers = [layer for layer in model.layers if layer.weights]
    if len(saved_layers) != len(model_layers):
        raise ValueError(f"Legacy model has {len(saved_layers)} weighted layers; expected {len(model_layers)}.")

    for (saved_name, weight_names, values), layer in zip(saved_layers, model_layers):
        model_weight_names = [getattr(weight, "path", weight.name).removesuffix(":0") for weight in layer.weights]
        if len(set(weight_names)) == len(weight_names) and set(weight_names) == set(model_weight_names):
            values_by_name = dict(zip(weight_names, values))
            values = [values_by_name[name] for name in model_weight_names]
        saved_shapes = [value.shape for value in values]
        model_shapes = [tuple(weight.shape) for weight in layer.weights]
        if saved_shapes != model_shapes:
            raise ValueError(
                f"Legacy layer {saved_name!r} has weight shapes {saved_shapes}; " f"{layer.name!r} expects {model_shapes}."
            )
        layer.set_weights(values)


def _migrate_legacy_h5_config(value):
    """Translate the small set of TensorFlow-Keras 2 config differences seen in legacy models."""
    if isinstance(value, str):
        return value.replace("/", "_")
    if isinstance(value, list):
        return [_migrate_legacy_h5_config(item) for item in value]
    if not isinstance(value, dict):
        return value

    migrated = {key: _migrate_legacy_h5_config(item) for key, item in value.items()}
    if migrated.get("class_name") == "DepthwiseConv2D":
        migrated["config"].pop("groups", None)
    elif migrated.get("class_name") == "TimeDistributed":
        migrated["config"]["layer"] |= {"module": "keras.layers", "registered_name": None}
    elif migrated.get("class_name") == "SlicingOpLambda":
        migrated["config"].pop("function", None)
        migrated["inbound_nodes"] = [[[node[0], node[1], node[2], {}]] for node in migrated["inbound_nodes"]]

    layers = migrated.get("config", {}).get("layers", [])
    nested_models = {layer.get("name") for layer in layers if layer.get("class_name") == "Functional"}

    def shift_nested_model_nodes(item):
        if isinstance(item, list):
            if len(item) >= 4 and isinstance(item[0], str) and item[0] in nested_models and isinstance(item[1], int):
                item[1] = max(0, item[1] - 1)
            else:
                for child in item:
                    shift_nested_model_nodes(child)
        elif isinstance(item, dict):
            for child in item.values():
                shift_nested_model_nodes(child)

    for layer in layers:
        shift_nested_model_nodes(layer.get("inbound_nodes", []))
    return migrated


def _load_migrated_legacy_h5_model(filename: Path, custom_objects: dict) -> keras.Model:
    from keras.src.legacy.saving import saving_utils

    with h5py.File(filename, "r") as file:
        config = _migrate_legacy_h5_config(json.loads(file.attrs["model_config"]))
    model = saving_utils.model_from_config(config, custom_objects=custom_objects)
    _load_legacy_h5_weights(model, filename)
    return model


def _repair_nonfinite_spectrogram_kernels(model: keras.Model) -> None:
    for layer in model.layers:
        if isinstance(layer, Spectrogram) and not all(np.isfinite(np.asarray(weight)).all() for weight in layer.weights):
            logging.warning("Resetting non-finite STFT kernels in legacy layer %s.", layer.name)
            real, imag = kapre_backend.get_stft_kernels(layer.n_dft)
            layer.dft_real_kernels.assign(real)
            layer.dft_imag_kernels.assign(imag)
        elif isinstance(layer, keras.Model):
            _repair_nonfinite_spectrogram_kernels(layer)


def load_model(filename: Path, params: dict) -> keras.Model:
    custom_objects = DEFAULT_CUSTOM_OBJECTS
    try:
        model = keras.models.load_model(filename, custom_objects=custom_objects, compile=False)
    except (SystemError, ValueError, AttributeError, EOFError, TypeError):
        if filename.suffix.lower() not in {".h5", ".hdf5"}:
            raise

        model_name = params.get("model_name")
        if model_name is None:
            model = _load_migrated_legacy_h5_model(filename, custom_objects)
        else:
            model = model_dict[model_name](**(params | {"compile": False}))
            try:
                model.load_weights(filename)
            except (ValueError, TypeError):
                _load_legacy_h5_weights(model, filename)

    _repair_nonfinite_spectrogram_kernels(model)
    return model
