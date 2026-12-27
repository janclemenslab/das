"""General utilities"""

import keras as keras
import time
import numpy as np
import yaml
import h5py
import scipy.signal
from typing import Callable, Dict, Any, List, Optional, Tuple

from ._params_yaml import load_params_yaml


def save_h5(filename: str, data: Dict[str, Any]) -> None:
    """Save nested data with flammkuchen on current NumPy versions."""
    for old_name, replacement in {"unicode_": np.str_, "string_": np.bytes_}.items():
        if not hasattr(np, old_name):
            setattr(np, old_name, replacement)  # ponytail: remove when flammkuchen supports NumPy 2.
    import flammkuchen

    flammkuchen.save(filename, data)


def load_model(
    file_trunk: str,
    model_dict: Dict[str, Callable],
    model_ext: str = "_model.h5",
    params_ext: str = "_params.yaml",
    compile: bool = True,
    custom_objects: Optional[Dict[str, Callable]] = None,
):
    """Backward-compatible alias for :func:`das.models.load_model`."""
    from .models.loading import load_model as _load_model

    return _load_model(file_trunk, model_dict, model_ext, params_ext, compile, custom_objects)


def load_model_from_params(
    file_trunk: str,
    model_dict: Dict[str, Callable],
    weights_ext: str = "_model.h5",
    params_ext: str = "_params.yaml",
    compile: bool = True,
):
    """Backward-compatible alias for :func:`das.models.load_model_from_params`."""
    from .models.loading import load_model_from_params as _load_model_from_params

    return _load_model_from_params(file_trunk, model_dict, weights_ext, params_ext, compile)


def load_model_and_params(model_save_name, model_dict=None, custom_objects=None) -> Tuple[keras.Model, Dict[str, Any]]:
    """Backward-compatible alias for :func:`das.models.load_model_and_params`."""
    from .models import model_dict as default_model_dict
    from .models.loading import load_model_and_params as _load_model_and_params

    return _load_model_and_params(
        model_save_name,
        model_dict=default_model_dict if model_dict is None else model_dict,
        custom_objects=custom_objects,
    )


def _plain_params(value):
    """Convert NumPy metadata to ordinary data before writing YAML."""
    if isinstance(value, np.ndarray):
        return _plain_params(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {_plain_params(key): _plain_params(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_params(item) for item in value]
    return value


def save_params(params: Dict[str, Any], file_trunk: str, params_ext: str = "_params.yaml"):
    """Save model/training parameters to yaml.

    Args:
        params (Dict[str]): [description]
        file_trunk (str): [description]
        params_ext (str, optional): [description]. Defaults to '_params.yaml'.
    """
    with open(file_trunk + params_ext, "w") as f:
        yaml.safe_dump(_plain_params(params), f)


def load_params(file_trunk: str, params_ext: str = "_params.yaml") -> Dict[str, Any]:
    """Load model/training parameters from yaml

    Args:
        file_trunk (str): [description]
        params_ext (strs, optional): [description]. Defaults to '_params.yaml'.

    Returns:
        Dict[str, Any]: Parameter dictionary
    """
    filename = _download_if_url(file_trunk + params_ext)
    with open(filename, "r") as f:
        params = load_params_yaml(f)
    return params


def _download_if_url(url: str):
    if not url.startswith("http"):
        return url
    else:
        import urllib.request
        import tempfile
        from pathlib import Path

        filename = url.split("/")[-1]  # get filename
        tmpdir = tempfile.mkdtemp()
        local_path = Path(tmpdir) / filename
        urllib.request.urlretrieve(url, local_path)
        return local_path


def load_from(filename: str, datasets: List[str]):
    """Load datasets from h5 file.

    Args:
        filename (str)
        datasets (List[str]): Names of the datasets (=keys) to load

    Returns:
        [type]: [description]
    """
    data = dict()
    with h5py.File(filename, "r") as f:
        data = {dataset: f[dataset][:] for dataset in datasets}
    return data


class Timer:
    def __init__(self, verbose=False):
        self.verbose = verbose
        self.start = None
        self.end = None
        self.elapsed = None

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start
        if self.verbose:
            print(self)

    def __str__(self):
        if self.start is None:
            s = "Timer not started yet."
        elif self.end is None:
            s = "Timer still running."
        elif self.elapsed is not None:
            s = f"Time elapsed {self.elapsed:1.2f} seconds."
        else:
            s = "Timer in unexpected state."
        return s


class QtProgressCallback(keras.callbacks.Callback):
    def __init__(self, nb_epochs, comms):
        """Init the callback.

        Args:
            nb_epochs ([type]): number of training epochs
            comms (tuple): tuple of (multiprocessing.Queue, threading.Event)
                The queue is used to transmit progress updates to the GUI,
                the event is set in the GUI to stop training.
        """
        super().__init__()
        self.nb_epochs = nb_epochs
        self.queue = comms[0]
        self.stop_event = comms[1]

    def _check_if_stopped(self):
        try:
            if self.stop_event.is_set():
                self.model.stop_training = True
        except Exception as e:
            print(e)

    def on_train_begin(self, logs=None):
        self.queue.put((0, "Starting training."))

    def on_train_end(self, logs=None):
        self.queue.put((-1, "Finishing training."))

    def on_epoch_end(self, epoch, logs=None):
        self.queue.put((epoch, f"Epoch {epoch}/{self.nb_epochs}"))

    def on_train_batch_end(self, batch, logs=None):
        self._check_if_stopped()

    def on_test_batch_end(self, batch, logs=None):
        self._check_if_stopped()

    def on_predict_batch_end(self, batch, logs=None):
        self._check_if_stopped()


def resample(x: np.ndarray, fs_audio: float, fs_target: float) -> np.ndarray:
    """Resample source to target rate along axis 0.

    Rounds rates to next even number for efficiency.

    Args:
        x (np.ndarray): [time x channels] array.
        fs_audio (float): Hz.
        fs_target (float): Hz.

    Returns:
        np.ndarray: Resampled audio.
    """
    fs_audio_even = int(fs_audio // 2) * 2
    fs_target_even = int(fs_target // 2) * 2
    gcd = np.gcd(fs_audio_even, fs_target_even)
    x = scipy.signal.resample_poly(x, fs_target_even // gcd, fs_audio_even // gcd, axis=0)
    return x


def bandpass_filter_song(
    x: np.ndarray, sampling_rate_hz: float, f_low: Optional[float] = None, f_high: Optional[float] = None
) -> np.ndarray:
    """Band-pass filter channel data

    Args:
        x (np.ndarray): Audio data[T,] or [T, nb_channels]
        sampling_rate_hz (float): Sampling rate in Hz
        f_low (Optional[float], optional): Lower cutoff in Hz. Defaults to 1.0 (None).
        f_high (Optional[float], optional): Upper cutoff in Hz. Defaults to sampling_rate_hz/2 (None).

    Returns:
        np.ndarray: Sampled data
    """
    if f_low is None:
        f_low = 1.0

    if f_high is None:
        f_high = sampling_rate_hz / 2 - 1

    f_high = min(f_high, sampling_rate_hz / 2 - 1)

    sos_bp = scipy.signal.butter(5, [f_low, f_high], "bandpass", output="sos", fs=sampling_rate_hz)
    x = scipy.signal.sosfiltfilt(sos_bp, x, axis=0)
    return x
