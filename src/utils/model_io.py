from __future__ import annotations

import importlib
import json
import os
import pickle
from datetime import datetime, timezone
from typing import Any, Optional, Type, TypeVar

import numpy as np

FORMAT_VERSION = 1
# JSON hanya boleh merekonstruksi class dari package berikut (tanpa menjalankan kode)
_ALLOWED_MODULE_PREFIXES = ("src.", "sklearn.", "numpy.")
_ALLOWED_BUILTIN_TYPES = {"int", "float", "str", "bool", "object"}
T = TypeVar("T", bound="BaseModel")


# ---------------------------------------------------------------------------
# Encoder / decoder JSON rekursif
# ---------------------------------------------------------------------------
def _encode(obj: Any) -> Any:
    """Ubah objek Python/NumPy menjadi struktur yang bisa di-dump ke JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        if isinstance(obj, float) and not np.isfinite(obj):
            return {"__float__": repr(obj)}  # nan / inf
        return obj
    if isinstance(obj, np.generic):  # np.float64, np.int64, np.bool_, ...
        return _encode(obj.item())
    if isinstance(obj, np.dtype):
        return {"__dtype__": str(obj)}
    if isinstance(obj, type):
        return {"__type__": f"{obj.__module__}.{obj.__qualname__}"}
    if isinstance(obj, slice):
        return {"__slice__": [_encode(obj.start), _encode(obj.stop), _encode(obj.step)]}
    if isinstance(obj, np.random.RandomState):
        return {"__random_state__": _encode(obj.get_state())}
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            return {"__ndarray_obj__": [_encode(v) for v in obj.ravel().tolist()],
                    "shape": list(obj.shape)}
        data = obj.astype(float).tolist() if obj.dtype.kind == "f" else obj.tolist()
        # nan/inf di dalam array float
        if obj.dtype.kind == "f" and not np.all(np.isfinite(obj)):
            data = [_encode(float(v)) for v in obj.ravel()]
            return {"__ndarray__": data, "dtype": str(obj.dtype),
                    "shape": list(obj.shape), "flat": True}
        return {"__ndarray__": data, "dtype": str(obj.dtype), "shape": list(obj.shape)}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # namedtuple
        cls = type(obj)
        return {"__namedtuple__": f"{cls.__module__}.{cls.__qualname__}",
                "values": [_encode(v) for v in obj]}
    if isinstance(obj, tuple):
        return {"__tuple__": [_encode(v) for v in obj]}
    if isinstance(obj, list):
        return [_encode(v) for v in obj]
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            return {"__dict__": {k: _encode(v) for k, v in obj.items()}}
        # key non-string (mis. label kelas int) disimpan sebagai daftar pasangan
        return {"__dict_items__": [[_encode(k), _encode(v)] for k, v in obj.items()]}
    if hasattr(obj, "__dict__"):
        cls = type(obj)
        return {"__object__": f"{cls.__module__}.{cls.__qualname__}",
                "state": _encode(vars(obj))}
    raise TypeError(f"Tipe {type(obj).__name__} tidak dapat diserialisasi ke JSON")


def _import_class(path: str):
    module_name, _, cls_name = path.rpartition(".")
    allowed = (module_name.startswith(_ALLOWED_MODULE_PREFIXES) or module_name == "numpy"
               or (module_name == "builtins" and cls_name in _ALLOWED_BUILTIN_TYPES))
    if not allowed:
        raise ValueError(f"Class '{path}' di luar package yang diizinkan {_ALLOWED_MODULE_PREFIXES}")
    module = importlib.import_module(module_name)
    obj = module
    for part in cls_name.split("."):
        obj = getattr(obj, part)
    if not isinstance(obj, type):
        raise ValueError(f"'{path}' bukan class")
    return obj


def _decode(obj: Any) -> Any:
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    if "__float__" in obj:
        return float(obj["__float__"])
    if "__ndarray__" in obj:
        if obj.get("flat"):
            arr = np.array([_decode(v) for v in obj["__ndarray__"]], dtype=obj["dtype"])
        else:
            arr = np.array(obj["__ndarray__"], dtype=obj["dtype"])
        return arr.reshape(obj["shape"])
    if "__ndarray_obj__" in obj:
        arr = np.empty(len(obj["__ndarray_obj__"]), dtype=object)
        arr[:] = [_decode(v) for v in obj["__ndarray_obj__"]]
        return arr.reshape(obj["shape"])
    if "__dtype__" in obj:
        return np.dtype(obj["__dtype__"])
    if "__type__" in obj:
        return _import_class(obj["__type__"])
    if "__slice__" in obj:
        return slice(*_decode(obj["__slice__"]))
    if "__random_state__" in obj:
        state = np.random.RandomState()
        state.set_state(_decode(obj["__random_state__"]))
        return state
    if "__namedtuple__" in obj:
        return _import_class(obj["__namedtuple__"])(*_decode(obj["values"]))
    if "__tuple__" in obj:
        return tuple(_decode(v) for v in obj["__tuple__"])
    if "__dict__" in obj:
        return {k: _decode(v) for k, v in obj["__dict__"].items()}
    if "__dict_items__" in obj:
        return {_decode_key(k): _decode(v) for k, v in obj["__dict_items__"]}
    if "__object__" in obj:
        cls = _import_class(obj["__object__"])
        inst = cls.__new__(cls)
        inst.__dict__.update(_decode(obj["state"]))
        return inst
    return {k: _decode(v) for k, v in obj.items()}


def _decode_key(k: Any) -> Any:
    k = _decode(k)
    return k if not isinstance(k, list) else tuple(k)


# ---------------------------------------------------------------------------
# API publik
# ---------------------------------------------------------------------------
def _is_json(path: str) -> bool:
    return os.path.splitext(path)[1].lower() == ".json"


def save_model(model: Any, path: str) -> str:
    """Simpan model apa pun ke ``path``. Mengembalikan path yang ditulis."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    cls = type(model)
    meta = {
        "format_version": FORMAT_VERSION,
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if _is_json(path):
        payload = {"meta": meta, "model": _encode(model)}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
    else:
        with open(path, "wb") as f:
            pickle.dump({"meta": meta, "model": model}, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_model(path: str, expected_class: Optional[type] = None) -> Any:
    """Load model dari ``path``. Jika ``expected_class`` diberikan, tipe hasil diverifikasi."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    if _is_json(path):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        model = _decode(payload["model"])
    else:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        # kompatibel dengan file pickle "polos" (tanpa metadata)
        model = payload["model"] if isinstance(payload, dict) and "meta" in payload else payload
    if expected_class is not None and not isinstance(model, expected_class):
        raise TypeError(f"File berisi {type(model).__name__}, bukan {expected_class.__name__}")
    return model


class BaseModel:
    """Mixin yang memberi method ``save`` dan ``load`` ke setiap class model."""

    def save(self, path: str) -> str:
        return save_model(self, path)

    @classmethod
    def load(cls: Type[T], path: str) -> T:
        return load_model(path, expected_class=cls)
