import ctypes
import os
from tvm.ffi import register_func

_dir = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(_dir, "kernel.so"))


def _ptr(arr):
    """Extract CUDA data pointer from TVM NDArray or torch Tensor."""
    if arr is None:
        return ctypes.c_void_p(0)
    if hasattr(arr, "data_ptr") and callable(arr.data_ptr):
        return ctypes.c_void_p(arr.data_ptr())
    h = arr.handle.contents
    return ctypes.c_void_p(int(h.data) + int(h.byte_offset))


_lib.launch_gdn_decode.restype = None
_lib.launch_gdn_decode.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,  # output, new_state
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # q k v state
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,  # A_log a dt_bias b
    ctypes.c_float, ctypes.c_int,  # scale, batch_size
]


@register_func("flashinfer.kernel")
def kernel(output, new_state, q, k, v, state, A_log, a, dt_bias, b, scale):
    batch_size = q.shape[0]
    _lib.launch_gdn_decode(
        _ptr(output), _ptr(new_state),
        _ptr(q), _ptr(k), _ptr(v), _ptr(state),
        _ptr(A_log), _ptr(a), _ptr(dt_bias), _ptr(b),
        ctypes.c_float(float(scale)),
        ctypes.c_int(int(batch_size)),
    )
