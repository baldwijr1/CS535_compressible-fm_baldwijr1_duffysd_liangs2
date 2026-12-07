import taichi as ti
import numpy as np


@ti.kernel
def _copy_1d(dst: ti.template(), src: ti.template(),
             start: ti.i32, count: ti.i32):
    for i in range(count):
        dst[i + start] = src[i]


@ti.kernel
def _copy_2d(dst: ti.template(), src: ti.template(),
             start: ti.i32, count: ti.i32):
    for i, j in ti.ndrange(count, dst.shape[1]):
        dst[i + start, j] = src[i, j]


@ti.kernel
def _copy_3d(dst: ti.template(), src: ti.template(),
             start: ti.i32, count: ti.i32):
    for i, j, k in ti.ndrange(
        count, dst.shape[1], dst.shape[2]
    ):
        dst[i + start, j, k] = src[i, j, k]


def transfer_numpy_to_taichi(
    arr: np.ndarray,
    field: ti.Field,
    chunk_size: int = 20
):
    """
    Transfer a NumPy array into an existing Taichi field
    using chunked transfers.

    Supports 1D, 2D and 3D fields.
    Compatible with Python 3.10 and Taichi 1.7.4.
    """

    arr = np.asarray(arr)

    if arr.ndim not in (1, 2, 3):
        raise ValueError("Only 1D, 2D and 3D arrays are supported.")

    if arr.shape != field.shape:
        raise ValueError(
            f"Shape mismatch: NumPy {arr.shape}, "
            f"Taichi {field.shape}"
        )

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    arr = np.ascontiguousarray(arr)

    chunk_size = min(chunk_size, arr.shape[0])

    temp_shape = (chunk_size,) + arr.shape[1:]

    temp = ti.field(dtype=field.dtype, shape=temp_shape)

    copy_functions = {
        1: _copy_1d,
        2: _copy_2d,
        3: _copy_3d
    }

    copy_kernel = copy_functions[arr.ndim]

    for start in range(0, arr.shape[0], chunk_size):
        end = min(start + chunk_size, arr.shape[0])
        count = end - start

        temp.from_numpy(arr[start:end])

        copy_kernel(field, temp, start, count)

    return field