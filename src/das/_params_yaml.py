"""Read legacy DAS YAML metadata without constructing arbitrary Python objects."""

import re

import numpy as np
import yaml
from yaml.constructor import ConstructorError


class ParamsLoader(yaml.SafeLoader):
    """Safe YAML plus the specific data-only tags emitted by older DAS versions."""


def _invalid(node, message):
    return ConstructorError(None, None, message, node.start_mark)


def _tuple(loader, node):
    return tuple(loader.construct_sequence(node, deep=True))


def _dtype(loader, node):
    # Old yaml.dump files store NumPy scalar dtypes as constructor args and state.
    # Interpret only simple dtype codes and byte order; never apply object state.
    value = loader.construct_mapping(node, deep=True)
    args = value.get("args")
    state = value.get("state")
    if (
        set(value) != {"args", "state"}
        or not isinstance(args, list)
        or len(args) != 3
        or not isinstance(args[0], str)
        or not re.fullmatch(r"(?:b1|[iu][1248]|f[248]|[SU][0-9]{1,6})", args[0])
        or args[1:] != [False, True]
        or not isinstance(state, tuple)
        or len(state) != 8
        or state[0] != 3
        or state[1] not in ("<", ">", "=", "|")
        or state[2:5] != (None, None, None)
    ):
        raise _invalid(node, "Unsupported legacy NumPy dtype in DAS parameters")
    return np.dtype(args[0]).newbyteorder(state[1])


def _scalar(loader, node):
    values = loader.construct_sequence(node, deep=True)
    if (
        len(values) != 2
        or not isinstance(values[0], np.dtype)
        or not isinstance(values[1], bytes)
        or len(values[1]) != values[0].itemsize
    ):
        raise _invalid(node, "Invalid legacy NumPy scalar in DAS parameters")
    dtype, data = values
    if dtype.itemsize == 0:  # NumPy represents empty string/bytes scalars as U0/S0.
        return "" if dtype.kind == "U" else b""
    return np.frombuffer(data, dtype=dtype, count=1)[0].item()


# Exact tags only: do not register Python object/name/apply multi-constructors.
ParamsLoader.add_constructor("tag:yaml.org,2002:python/tuple", _tuple)
ParamsLoader.add_constructor("tag:yaml.org,2002:python/object/apply:numpy.dtype", _dtype)
for module in ("numpy.core.multiarray", "numpy._core.multiarray"):
    ParamsLoader.add_constructor(f"tag:yaml.org,2002:python/object/apply:{module}.scalar", _scalar)


def load_params_yaml(stream):
    return yaml.load(stream, Loader=ParamsLoader)
