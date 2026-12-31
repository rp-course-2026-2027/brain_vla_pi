"""Synchronous OpenPI protocol with one outstanding inference per connection."""
import math
import time
from threading import Lock

import msgpack
import numpy as np
from websockets.sync.client import connect

from .contracts import ActionRangeError, PolicyResponse, validate_observation, validate_response


def _encode(array):
    # OpenPI uses binary keys inside NumPy records and strings for observation keys.
    if not isinstance(array, np.ndarray) or array.dtype.kind not in "fiu":
        raise TypeError("Expected a numeric array")
    return {b"__ndarray__": True, b"data": array.tobytes(),
            b"dtype": array.dtype.str, b"shape": array.shape}


def _decode(obj):
    if b"__ndarray__" not in obj and b"__npgeneric__" not in obj:
        return obj
    dtype = np.dtype(obj[b"dtype"])
    if dtype.kind not in "fiub" or dtype.itemsize > 8:
        raise ValueError("Unsupported OpenPI dtype")
    if b"__ndarray__" not in obj:
        return dtype.type(obj[b"data"])
    shape = obj[b"shape"]
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        raise ValueError("Invalid OpenPI dimensions")
    return np.frombuffer(obj[b"data"], dtype=dtype).reshape(tuple(shape))


def _receive(ws, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("OpenPI deadline exceeded")
    frame = ws.recv(timeout=remaining)
    if isinstance(frame, str):
        raise RuntimeError(f"OpenPI error: {frame[:500]}")
    payload = msgpack.unpackb(frame, object_hook=_decode)
    if not isinstance(payload, dict):
        raise ValueError("Expected OpenPI map")
    if time.monotonic() > deadline:
        raise TimeoutError("Late OpenPI response")
    return payload


class OpenPIPolicy:
    def __init__(self, host="127.0.0.1", port=8000, connect_timeout=10, timeout=5):
        if not all(math.isfinite(t) and t > 0 for t in (timeout, connect_timeout)):
            raise ValueError("Timeouts must be finite and positive")
        self.timeout = timeout
        self._lock = Lock()
        deadline = time.monotonic() + connect_timeout
        self._ws = connect(f"ws://{host}:{port}", compression=None, proxy=None,
                           open_timeout=connect_timeout, close_timeout=1, max_size=2**20)
        try:
            self.metadata = _receive(self._ws, deadline)
        except Exception:
            self.close()
            raise

    def infer(self, observation: dict) -> PolicyResponse:
        validate_observation(observation)
        with self._lock:
            if self._ws is None:
                raise RuntimeError("OpenPI connection closed")
            deadline = time.monotonic() + self.timeout
            try:
                self._ws.send(msgpack.packb(observation, default=_encode))
                return validate_response(_receive(self._ws, deadline))
            except ActionRangeError:
                # The full response was consumed. A new inference is synchronized.
                raise
            except Exception:
                # A delayed reply must never be consumed by the next inference.
                self.close()
                raise

    def close(self):
        if self._ws is not None:
            self._ws.close()
            self._ws = None
