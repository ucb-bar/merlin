import ctypes
import itertools
import shutil
import subprocess
from pathlib import Path

import pytest


class UnrankedMemRef(ctypes.Structure):
    _fields_ = [("rank", ctypes.c_int64), ("data", ctypes.c_void_p)]


@pytest.fixture(scope="module")
def memref_copy(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a native C compiler is required")
    source = Path(__file__).resolve().parents[3] / "src/merlin/runtime/memref_copy.c"
    output = tmp_path_factory.mktemp("memref_copy") / "memref_copy.so"
    subprocess.run([compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                    source, "-o", output], check=True, capture_output=True)
    library = ctypes.CDLL(str(output))
    copy = library.memrefCopy
    copy.argtypes = [ctypes.c_int64, ctypes.POINTER(UnrankedMemRef), ctypes.POINTER(UnrankedMemRef)]
    copy.restype = None
    return copy


def descriptor(array, offset, shape, strides):
    class RankedMemRef(ctypes.Structure):
        _fields_ = [("allocated", ctypes.c_void_p), ("aligned", ctypes.c_void_p), ("offset", ctypes.c_int64),
                    ("shape_and_strides", ctypes.c_int64 * (2 * len(shape)))]

    pointer = ctypes.addressof(array)
    ranked = RankedMemRef(pointer, pointer, offset, tuple(shape) + tuple(strides))
    return ranked, UnrankedMemRef(len(shape), ctypes.addressof(ranked))


@pytest.mark.parametrize(("shape", "source_strides", "target_strides", "source_offset", "target_offset", "alias"), [
    ((), (), (), 1, 3, False),
    ((2, 0, 5), (5, 5, 1), (5, 5, 1), 0, 0, False),
    ((2, 3, 4), (12, 4, 1), (12, 4, 1), 1, 3, False),
    ((2, 3, 4), (22, 6, 1), (30, 7, 1), 1, 3, False),
    ((2, 1, 3), (3, 60, 1), (3, -60, 1), 0, 0, False),
    ((3, 4), (1, 3), (7, 1), 1, 4, False),
    ((2, 4), (-5, 1), (6, -1), 10, 4, False),
    ((5,), (1,), (1,), 1, 2, True),
    ((5,), (1,), (1,), 2, 1, True),
    ((5,), (1,), (1,), 1, 1, True),
    ((3, 4), (4, 1), (4, 1), 1, 5, True),
    ((3, 4), (5, 1), (5, 1), 1, 6, True),
])
def test_memref_copy(memref_copy, shape, source_strides, target_strides, source_offset, target_offset, alias):
    initial = list(range(90))
    source = (ctypes.c_int32 * len(initial))(*initial)
    target = source if alias else (ctypes.c_int32 * len(initial))(*([-1] * len(initial)))
    _source_desc, source_view = descriptor(source, source_offset, shape, source_strides)
    _target_desc, target_view = descriptor(target, target_offset, shape, target_strides)
    expected = list(target)
    for index in itertools.product(*(range(extent) for extent in shape)):
        src = source_offset + sum(i * stride for i, stride in zip(index, source_strides, strict=True))
        dst = target_offset + sum(i * stride for i, stride in zip(index, target_strides, strict=True))
        expected[dst] = expected[src] if alias else initial[src]

    memref_copy(ctypes.sizeof(ctypes.c_int32), ctypes.byref(source_view), ctypes.byref(target_view))

    assert list(target) == expected
    if not alias:
        assert list(source) == initial
