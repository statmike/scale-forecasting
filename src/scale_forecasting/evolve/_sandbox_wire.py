"""Zero-RCE primitive wire codec for sandbox child-to-parent IPC.

Replaces raw ``pickle.loads()`` / ``multiprocessing.Connection.recv()`` on
untrusted child return values with a two-stage barrier:

1. **Strict Type Encoder (:func:`encode_sandbox_value`):** Runs inside the
   sandboxed child and converts only exact built-in primitives, NumPy arrays /
   scalars, Pandas DataFrames / Series / Indexes / Timestamps / Timedeltas,
   datetime values, and :class:`AutoPolicyWeights` into a pure passive
   primitive tree (``None``, ``bool``, ``int``, ``float``, ``str``, ``bytes``,
   ``list``, ``tuple``, ``dict``). Any custom class instance (including objects
   defining ``__reduce__``), callable, or module is rejected with ``TypeError``.
2. **No-Import Passive Unpickler (:func:`loads_safe_wire`):** Runs in the
   unsandboxed parent process. Before deserializing a single byte, scans every
   opcode via :func:`pickletools.genops` against a minimal allowlist of passive
   data opcodes (zero ``GLOBAL``/``STACK_GLOBAL``/``REDUCE``/``NEWOBJ``/
   ``BUILD``/``INST``/``OBJ``/``EXT*``) and pairs it with a
   :class:`pickle.Unpickler` whose ``find_class`` unconditionally raises
   ``PermissionError``.
"""

from __future__ import annotations

import datetime
import io
import pickle
import pickletools
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from .policy_weights import AutoPolicyWeights

__all__ = [
    "SAFE_WIRE_OPCODES",
    "decode_sandbox_value",
    "dumps_safe_wire",
    "encode_sandbox_value",
    "loads_safe_wire",
]

_WIRE_TAG: str = "__sf_wire_type__"
_MAX_WIRE_DEPTH: int = 64

_ALLOWED_NUMPY_KINDS: frozenset[str] = frozenset({"b", "i", "u", "f", "c", "m", "M", "S", "U"})

SAFE_WIRE_OPCODES: frozenset[str] = frozenset(
    {
        "PROTO",
        "FRAME",
        "STOP",
        "MARK",
        "EMPTY_TUPLE",
        "TUPLE",
        "TUPLE1",
        "TUPLE2",
        "TUPLE3",
        "EMPTY_LIST",
        "LIST",
        "APPEND",
        "APPENDS",
        "EMPTY_DICT",
        "DICT",
        "SETITEM",
        "SETITEMS",
        "NONE",
        "NEWTRUE",
        "NEWFALSE",
        "BININT",
        "BININT1",
        "BININT2",
        "LONG1",
        "LONG4",
        "BINFLOAT",
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "BINUNICODE8",
        "SHORT_BINBYTES",
        "BINBYTES",
        "BINBYTES8",
        "MEMOIZE",
        "BINGET",
        "LONG_BINGET",
        "BINPUT",
        "LONG_BINPUT",
        "POP",
        "POP_MARK",
        "DUP",
    }
)


class _NoImportUnpickler(pickle.Unpickler):
    """Restricted unpickler that unconditionally forbids all class/callable imports."""

    def find_class(self, module: str, name: str) -> Any:
        raise PermissionError(
            f"Sandbox parent wire unpickler blocked class import '{module}.{name}'."
        )


def _validate_safe_dtype(dtype_str: str) -> np.dtype[Any]:
    """Validate that a wire NumPy dtype string is a pure passive non-object dtype."""
    if not isinstance(dtype_str, str) or not dtype_str:
        raise PermissionError("Sandbox wire rejected empty or non-string NumPy dtype.")
    dt = np.dtype(dtype_str)
    if dt.hasobject or dt.kind not in _ALLOWED_NUMPY_KINDS:
        raise PermissionError(f"Sandbox wire rejected unsafe NumPy dtype '{dtype_str}'.")
    return dt


_ALLOWED_DT_UNITS: frozenset[str] = frozenset({"D", "s", "ms", "us", "ns"})
_DtUnit = Literal["D", "s", "ms", "us", "ns"]


def _as_dt_unit(raw: Any) -> _DtUnit:
    s = str(raw or "ns")
    if s not in _ALLOWED_DT_UNITS:
        raise PermissionError(f"Sandbox wire rejected unsafe datetime unit '{s}'.")
    return cast(_DtUnit, s)


def _encode_index(idx: pd.Index, *, depth: int) -> dict[str, Any]:
    """Encode an exact Pandas Index into passive wire primitives."""
    idx_type = type(idx)
    if idx_type is pd.RangeIndex and isinstance(idx, pd.RangeIndex):
        return {
            _WIRE_TAG: "range_index",
            "start": int(idx.start),
            "stop": int(idx.stop),
            "step": int(idx.step),
            "name": encode_sandbox_value(idx.name, _depth=depth + 1),
        }
    if idx_type is pd.DatetimeIndex and isinstance(idx, pd.DatetimeIndex):
        unit = str(getattr(idx, "unit", "ns"))
        asi8 = np.asarray(idx.view("i8"), dtype=np.int64)
        return {
            _WIRE_TAG: "datetime_index",
            "values": encode_sandbox_value(asi8, _depth=depth + 1),
            "tz": str(idx.tz) if idx.tz is not None else None,
            "unit": unit,
            "name": encode_sandbox_value(idx.name, _depth=depth + 1),
        }
    if idx_type is pd.MultiIndex and isinstance(idx, pd.MultiIndex):
        return {
            _WIRE_TAG: "multi_index",
            "tuples": [encode_sandbox_value(tuple(t), _depth=depth + 1) for t in idx.tolist()],
            "names": [encode_sandbox_value(n, _depth=depth + 1) for n in idx.names],
        }
    if not idx_type.__module__.startswith("pandas."):
        raise TypeError(
            f"Sandbox return value of custom Index type '{idx_type.__name__}' is not allowed."
        )
    if isinstance(idx.dtype, np.dtype) and idx.dtype.kind in _ALLOWED_NUMPY_KINDS:
        return {
            _WIRE_TAG: "index_np",
            "values": encode_sandbox_value(idx.to_numpy(), _depth=depth + 1),
            "name": encode_sandbox_value(idx.name, _depth=depth + 1),
        }
    return {
        _WIRE_TAG: "index_items",
        "items": [encode_sandbox_value(v, _depth=depth + 1) for v in idx.tolist()],
        "dtype": str(idx.dtype),
        "name": encode_sandbox_value(idx.name, _depth=depth + 1),
    }


def _encode_series(ser: pd.Series, *, depth: int) -> dict[str, Any]:
    """Encode an exact ``pd.Series`` into passive wire primitives."""
    encoded_idx = _encode_index(ser.index, depth=depth + 1)
    encoded_name = encode_sandbox_value(ser.name, _depth=depth + 1)
    dtype = ser.dtype
    if isinstance(dtype, pd.DatetimeTZDtype):
        dt_vals = pd.DatetimeIndex(ser)
        asi8 = np.asarray(dt_vals.view("i8"), dtype=np.int64)
        return {
            _WIRE_TAG: "series_tz_dt",
            "values": encode_sandbox_value(asi8, _depth=depth + 1),
            "tz": str(dtype.tz),
            "unit": str(dtype.unit),
            "index": encoded_idx,
            "name": encoded_name,
        }
    if isinstance(dtype, np.dtype) and dtype.kind in _ALLOWED_NUMPY_KINDS:
        return {
            _WIRE_TAG: "series_np",
            "values": encode_sandbox_value(ser.to_numpy(), _depth=depth + 1),
            "index": encoded_idx,
            "name": encoded_name,
        }
    return {
        _WIRE_TAG: "series_items",
        "items": [encode_sandbox_value(v, _depth=depth + 1) for v in ser.tolist()],
        "dtype": str(dtype),
        "index": encoded_idx,
        "name": encoded_name,
    }


def encode_sandbox_value(obj: Any, *, _depth: int = 0) -> Any:
    """Convert an allowed sandbox return value into pure passive Python primitives."""
    if _depth > _MAX_WIRE_DEPTH:
        raise ValueError(f"Sandbox return value exceeds maximum nesting depth ({_MAX_WIRE_DEPTH}).")
    if obj is None or type(obj) in (bool, int, float, str, bytes):
        return obj
    obj_type = type(obj)
    if obj_type is list:
        return [encode_sandbox_value(v, _depth=_depth + 1) for v in obj]
    if obj_type is tuple:
        return tuple(encode_sandbox_value(v, _depth=_depth + 1) for v in obj)
    if obj_type is dict:
        if _WIRE_TAG in obj:
            return {
                _WIRE_TAG: "dict",
                "items": [
                    (
                        encode_sandbox_value(k, _depth=_depth + 1),
                        encode_sandbox_value(v, _depth=_depth + 1),
                    )
                    for k, v in obj.items()
                ],
            }
        return {
            encode_sandbox_value(k, _depth=_depth + 1): encode_sandbox_value(v, _depth=_depth + 1)
            for k, v in obj.items()
        }
    if obj_type is set:
        return {
            _WIRE_TAG: "set",
            "items": [encode_sandbox_value(v, _depth=_depth + 1) for v in obj],
        }
    if obj_type is frozenset:
        return {
            _WIRE_TAG: "frozenset",
            "items": [encode_sandbox_value(v, _depth=_depth + 1) for v in obj],
        }
    if obj_type is complex:
        return {_WIRE_TAG: "complex", "real": float(obj.real), "imag": float(obj.imag)}
    if obj is pd.NaT:
        return {_WIRE_TAG: "nat"}
    if obj is pd.NA:
        return {_WIRE_TAG: "pd_na"}
    if obj_type is pd.Timestamp:
        return {
            _WIRE_TAG: "timestamp",
            "value": int(obj.value),
            "tz": str(obj.tz) if obj.tz is not None else None,
        }
    if obj_type is pd.Timedelta:
        return {_WIRE_TAG: "timedelta", "value": int(obj.value)}
    if obj_type is datetime.datetime:
        return {_WIRE_TAG: "datetime", "iso": obj.isoformat()}
    if obj_type is datetime.date:
        return {_WIRE_TAG: "date", "iso": obj.isoformat()}
    if obj_type is datetime.timedelta:
        return {
            _WIRE_TAG: "py_timedelta",
            "days": int(obj.days),
            "seconds": int(obj.seconds),
            "microseconds": int(obj.microseconds),
        }
    if isinstance(obj, np.generic) and obj_type.__module__ == "numpy":
        dt = obj.dtype
        if not dt.hasobject and dt.kind in _ALLOWED_NUMPY_KINDS:
            return {_WIRE_TAG: "np_scalar", "dtype": str(dt.str), "data": obj.tobytes()}
        raise TypeError(f"Sandbox return value with NumPy scalar dtype '{dt}' is not allowed.")
    if obj_type is np.ndarray:
        dt = obj.dtype
        if not dt.hasobject and dt.kind in _ALLOWED_NUMPY_KINDS:
            return {
                _WIRE_TAG: "ndarray",
                "dtype": str(dt.str),
                "shape": [int(d) for d in obj.shape],
                "data": np.ascontiguousarray(obj).tobytes(),
            }
        if dt.kind == "O":
            return {
                _WIRE_TAG: "ndarray_obj",
                "shape": [int(d) for d in obj.shape],
                "items": [encode_sandbox_value(v, _depth=_depth + 1) for v in obj.flat],
            }
        raise TypeError(f"Sandbox return value with ndarray dtype '{dt}' is not allowed.")
    if obj_type is AutoPolicyWeights:
        return {
            _WIRE_TAG: "auto_policy_weights",
            "data": encode_sandbox_value(obj.to_dict(), _depth=_depth + 1),
        }
    if obj_type is pd.DataFrame:
        return {
            _WIRE_TAG: "dataframe",
            "index": _encode_index(obj.index, depth=_depth + 1),
            "columns": _encode_index(obj.columns, depth=_depth + 1),
            "series": [
                _encode_series(obj.iloc[:, i], depth=_depth + 1) for i in range(obj.shape[1])
            ],
        }
    if obj_type is pd.Series:
        return _encode_series(obj, depth=_depth + 1)
    if isinstance(obj, pd.Index):
        return _encode_index(obj, depth=_depth + 1)
    raise TypeError(
        f"Sandbox return value of type '{obj_type.__name__}' is not an allowed wire data type."
    )


def _decode_tagged(tag: str, payload: dict[str, Any], *, depth: int) -> Any:
    """Reconstruct one tagged value using pure data constructors only."""
    if tag == "dict":
        return {
            decode_sandbox_value(k, _depth=depth + 1): decode_sandbox_value(v, _depth=depth + 1)
            for k, v in payload["items"]
        }
    if tag == "set":
        return {decode_sandbox_value(v, _depth=depth + 1) for v in payload["items"]}
    if tag == "frozenset":
        return frozenset(decode_sandbox_value(v, _depth=depth + 1) for v in payload["items"])
    if tag == "complex":
        return complex(float(payload["real"]), float(payload["imag"]))
    if tag == "nat":
        return pd.NaT
    if tag == "pd_na":
        return pd.NA
    if tag == "timestamp":
        tz = payload.get("tz")
        return pd.Timestamp(int(payload["value"]), tz=tz)
    if tag == "timedelta":
        return pd.Timedelta(int(payload["value"]))
    if tag == "datetime":
        return datetime.datetime.fromisoformat(str(payload["iso"]))
    if tag == "date":
        return datetime.date.fromisoformat(str(payload["iso"]))
    if tag == "py_timedelta":
        return datetime.timedelta(
            days=int(payload["days"]),
            seconds=int(payload["seconds"]),
            microseconds=int(payload["microseconds"]),
        )
    if tag == "np_scalar":
        dt = _validate_safe_dtype(payload["dtype"])
        return np.frombuffer(payload["data"], dtype=dt, count=1)[0]
    if tag == "ndarray":
        dt = _validate_safe_dtype(payload["dtype"])
        shape = tuple(int(d) for d in payload["shape"])
        return np.frombuffer(payload["data"], dtype=dt).reshape(shape).copy()
    if tag == "ndarray_obj":
        shape = tuple(int(d) for d in payload["shape"])
        arr = np.empty(len(payload["items"]), dtype=object)
        for i, item in enumerate(payload["items"]):
            arr[i] = decode_sandbox_value(item, _depth=depth + 1)
        return arr.reshape(shape)
    if tag == "auto_policy_weights":
        raw_dict = decode_sandbox_value(payload["data"], _depth=depth + 1)
        return AutoPolicyWeights.from_dict(raw_dict)
    if tag == "range_index":
        return pd.RangeIndex(
            start=int(payload["start"]),
            stop=int(payload["stop"]),
            step=int(payload["step"]),
            name=decode_sandbox_value(payload["name"], _depth=depth + 1),
        )
    if tag == "datetime_index":
        raw_vals = np.asarray(decode_sandbox_value(payload["values"], _depth=depth + 1), dtype="i8")
        unit = _as_dt_unit(payload.get("unit"))
        tz = payload.get("tz")
        dti = pd.DatetimeIndex(
            pd.to_datetime(raw_vals, unit=unit, utc=(tz is not None)),
            name=decode_sandbox_value(payload["name"], _depth=depth + 1),
        )
        if tz is not None:
            dti = dti.tz_convert(tz)
        return dti
    if tag == "multi_index":
        tuples = [decode_sandbox_value(t, _depth=depth + 1) for t in payload["tuples"]]
        names = [decode_sandbox_value(n, _depth=depth + 1) for n in payload["names"]]
        return pd.MultiIndex.from_tuples(tuples, names=names)
    if tag == "index_np":
        vals = decode_sandbox_value(payload["values"], _depth=depth + 1)
        return pd.Index(vals, name=decode_sandbox_value(payload["name"], _depth=depth + 1))
    if tag == "index_items":
        items = [decode_sandbox_value(v, _depth=depth + 1) for v in payload["items"]]
        name = decode_sandbox_value(payload["name"], _depth=depth + 1)
        dtype_str = str(payload.get("dtype") or "")
        if dtype_str in ("string", "boolean", "Int64", "Int32", "Float64", "Float32", "category"):
            return pd.Index(items, dtype=dtype_str, name=name)
        return pd.Index(items, name=name)
    if tag == "series_np":
        vals = decode_sandbox_value(payload["values"], _depth=depth + 1)
        idx = decode_sandbox_value(payload["index"], _depth=depth + 1)
        name = decode_sandbox_value(payload["name"], _depth=depth + 1)
        return pd.Series(vals, index=idx, name=name)
    if tag == "series_tz_dt":
        raw_vals = np.asarray(decode_sandbox_value(payload["values"], _depth=depth + 1), dtype="i8")
        tz = str(payload["tz"])
        unit = _as_dt_unit(payload.get("unit"))
        idx = decode_sandbox_value(payload["index"], _depth=depth + 1)
        name = decode_sandbox_value(payload["name"], _depth=depth + 1)
        dti = pd.to_datetime(raw_vals, unit=unit, utc=True).tz_convert(tz)
        return pd.Series(dti, index=idx, name=name)
    if tag == "series_items":
        items = [decode_sandbox_value(v, _depth=depth + 1) for v in payload["items"]]
        idx = decode_sandbox_value(payload["index"], _depth=depth + 1)
        name = decode_sandbox_value(payload["name"], _depth=depth + 1)
        dtype_str = str(payload.get("dtype") or "")
        if dtype_str in ("string", "boolean", "Int64", "Int32", "Float64", "Float32", "category"):
            return pd.Series(items, index=idx, name=name, dtype=dtype_str)
        return pd.Series(items, index=idx, name=name)
    if tag == "dataframe":
        idx = decode_sandbox_value(payload["index"], _depth=depth + 1)
        cols = decode_sandbox_value(payload["columns"], _depth=depth + 1)
        col_series = [decode_sandbox_value(s, _depth=depth + 1) for s in payload["series"]]
        if not col_series:
            return pd.DataFrame(index=idx, columns=cols)
        out = pd.concat(col_series, axis=1)
        out.index = idx
        out.columns = cols
        return out
    raise PermissionError(f"Sandbox wire rejected unknown value tag '{tag}'.")


def decode_sandbox_value(obj: Any, *, _depth: int = 0) -> Any:
    """Decode a pure passive wire tree back into allowed Python/NumPy/Pandas objects."""
    if _depth > _MAX_WIRE_DEPTH:
        raise ValueError(f"Sandbox wire payload exceeds maximum nesting depth ({_MAX_WIRE_DEPTH}).")
    if obj is None or type(obj) in (bool, int, float, str, bytes):
        return obj
    obj_type = type(obj)
    if obj_type is list:
        return [decode_sandbox_value(v, _depth=_depth + 1) for v in obj]
    if obj_type is tuple:
        return tuple(decode_sandbox_value(v, _depth=_depth + 1) for v in obj)
    if obj_type is dict:
        if _WIRE_TAG in obj:
            tag = obj[_WIRE_TAG]
            if not isinstance(tag, str):
                raise PermissionError("Sandbox wire tag must be a string.")
            return _decode_tagged(tag, obj, depth=_depth)
        return {
            decode_sandbox_value(k, _depth=_depth + 1): decode_sandbox_value(v, _depth=_depth + 1)
            for k, v in obj.items()
        }
    raise PermissionError(f"Sandbox wire rejected unexpected passive type '{obj_type.__name__}'.")


def dumps_safe_wire(obj: Any) -> bytes:
    """Encode ``obj`` into passive wire primitives and serialize with protocol-4 pickle."""
    tree = encode_sandbox_value(obj)
    return pickle.dumps(tree, protocol=4)


def loads_safe_wire(raw: bytes) -> Any:
    """Validate passive opcodes, unpickle with zero imports, and decode ``raw``."""
    if not isinstance(raw, (bytes, bytearray)):
        raise PermissionError("Sandbox wire payload must be bytes.")
    for op, _arg, _pos in pickletools.genops(raw):
        if op.name not in SAFE_WIRE_OPCODES:
            raise PermissionError(
                f"Sandbox parent wire rejected disallowed pickle opcode '{op.name}'."
            )
    tree = _NoImportUnpickler(io.BytesIO(raw)).load()
    return decode_sandbox_value(tree)
