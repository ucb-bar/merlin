"""Run the existing fixture host with a counted device projection at each callback."""

import ctypes as ct
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import ml_dtypes
from merlin.verification.design_reference import ordered_fp8
from capsule_io import unpack
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import encode_word_stream

work, base, reference, host_abi = [Path(arg).resolve() for arg in sys.argv[1:5]]
mode = sys.argv[5]
if mode not in ("single", "grouped"):
    raise ValueError("mode must be single or grouped")


def codes(values):
    bits = np.clip(values, -448, 448).astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    bits[(bits & 0x78) == 0] = 0
    return bits


sys.path.insert(0, str(work / "oot/tools"))
import _repo

_repo.install(work / "oot")
from atlas_mlir.conversion import tile_to_isa
from atlas_mlir.conversion.tile_to_isa.projection import compile_projection

build = base / "full-v3-optimized"
manifest = json.loads((build / "manifest.json").read_text())
assert all(
    hashlib.sha256((build / f).read_bytes()).hexdigest() == h for f, h in manifest["artifacts"].items()
)
dest = work / ("projection-" + mode)
dest.mkdir()
design = load_design(Path("examples/designs/atlas/spec"))
dram = 0x90000000


@lru_cache
def kernel(groups, columns, panels):
    inputs = dram + 64
    input_size = groups * (columns + 1) * panels * 1024
    outputs = inputs + input_size + 64
    path = dest / f"{groups}x{columns}x{panels}"
    path.mkdir()
    isa = compile_projection(groups, columns, panels, inputs, outputs)
    (path / "isa.mlir").write_text(isa)
    img = path / tile_to_isa.emit(isa, path)
    assert img.read_bytes() == encode_word_stream(design, isa)
    return img, inputs, outputs


def launch(task):
    a, b, code = task
    img, inputs, outputs = code
    batch, groups_m, k = a.shape
    assert groups_m == 32
    panels = k // 32
    columns = b.shape[-1] // 32
    image_bytes = []
    for az, bz in zip(a, b, strict=True):
        image_bytes.append(az.reshape(32, panels, 32).transpose(1, 0, 2).tobytes())
        image_bytes.append(bz.reshape(panels, 32, columns, 32).transpose(2, 0, 3, 1).tobytes())
    prefix = b"\xa5" * 64 + b"".join(image_bytes) + b"\x5a" * 64
    assert dram + len(prefix) == outputs
    size = batch * columns * 2048
    frame = prefix + b"\xff" * size + b"\xa5" * 64
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        (p / "dram").write_bytes(frame)
        ret = subprocess.run(
            [
                os.environ["MERLIN_PENGUIN_MODEL"],
                img,
                "--dram",
                "dram@0x90000000",
                "--dump-dram",
                f"actual@0x90000000:{len(frame)}",
                "--json",
                "sim.json",
                "--max-cycles",
                "100000000",
            ],
            cwd=p,
            capture_output=True,
            timeout=180,
        )
        report = json.loads((p / "sim.json").read_text())
        if ret.returncode or report["stop"] != "halt" or report["error"]:
            raise RuntimeError(f"{img.parent.name}: {report}")
        data = (p / "actual").read_bytes()
        assert data[: len(prefix)] == prefix and data[-64:] == frame[-64:]
        words = unpack(data[len(prefix) : -64], np.empty((batch, 32, columns * 32), np.uint16))
        value = (words.astype(np.uint32) << 16).view(np.float32)
        return value, report["cycles"], report["instructions"]


spec = importlib.util.spec_from_file_location("benchabi", host_abi)
abi = importlib.util.module_from_spec(spec)
sys.modules["benchabi"] = abi
spec.loader.exec_module(abi)


def view(ptr, shape):
    desc = ct.cast(ptr, ct.POINTER(abi.make_descriptor(len(shape)))).contents
    assert tuple(desc.sizes) == tuple(shape) and desc.offset == 0 and all(s > 0 for s in desc.strides)
    n = 1 + sum((i - 1) * s for i, s in zip(shape, desc.strides))
    return np.ndarray(
        shape,
        dtype=np.float32,
        buffer=(ct.c_float * n).from_address(desc.aligned),
        strides=tuple(s * 4 for s in desc.strides),
    )


errors = []
rows = []
pool = ThreadPoolExecutor(max_workers=4)
callback = ct.CFUNCTYPE(ct.c_int, ct.c_int64, ct.c_void_p, ct.c_void_p, ct.c_void_p)


@callback
def dispatch(i, ap, bp, cp):
    if errors:
        return 0
    try:
        call = manifest["calls"][i]
        a, b = [codes(view(ptr, shape)) for ptr, shape in zip((ap, bp), call["input_shapes"])]
        assert not any(((v & 127) >= 120).any() for v in (a, b))
        output = view(cp, call["output_shape"])
        a, b, out = [v.reshape(-1, *v.shape[-2:]) for v in (a, b, output)]
        assert a.shape[1] == 32 and a.shape[2] % 32 == 0 and b.shape[2] % 32 == 0
        expected = np.stack([ordered_fp8(x, y) for x, y in zip(a, b, strict=True)])
        tasks = []
        locations = []
        zstep, nstep = (1, 32) if mode == "single" else (len(a), b.shape[2])
        for z in range(0, len(a), zstep):
            for n in range(0, b.shape[-1], nstep):
                zslice = slice(z, z + zstep)
                nslice = slice(n, n + nstep)
                tasks.append((a[zslice], b[zslice, :, nslice], kernel(zstep, nstep // 32, a.shape[2] // 32)))
                locations.append((zslice, nslice))
        cycles = ins = 0
        for (z, n), (value, c, j) in zip(locations, pool.map(launch, tasks), strict=True):
            assert np.array_equal(value.view("u4"), expected[z, :, n].view("u4")), f"call {i} differs"
            out[z, :, n] = value
            cycles += c
            ins += j
        rows.append(
            dict(
                call=i,
                launches=len(tasks),
                output_tiles=len(a) * b.shape[-1] // 32,
                cycles=cycles,
                instructions=ins,
            )
        )
        print(rows[-1], flush=True)
    except Exception:
        import traceback

        errors.append(traceback.format_exc())
        print(errors[-1], flush=True)
        # Let the host unwind without abort(); the run is failed after return.
    return 0


with np.load(base / "capture-full/inputs.npz") as f:
    inputs = [f[f"arg{i}"].copy() for i in range(len(manifest["signature"]["inputs"]))]
inputs[7] *= 0.5
outs = [np.zeros(s, np.float32) for s in manifest["signature"]["outputs"]]
host = abi.HostModel.load(str(build / "model.so"), name=manifest["entry"])
host.lib.merlin_set_dispatch.argtypes = [callback]
host.lib.merlin_set_dispatch(dispatch)
host([(v.ctypes.data, v.shape) for v in inputs + outs])
pool.shutdown()
if errors or len(rows) != len(manifest["calls"]):
    raise RuntimeError(errors)
with np.load(reference) as previous:
    assert all(
        np.array_equal(out.view("u4"), previous[f"output{i}"].view("u4")) for i, out in enumerate(outs)
    )
(dest / "result.json").write_text(
    json.dumps(
        dict(
            rows=rows,
            exact=True,
            totals={
                k: sum(row[k] for row in rows) for k in ("launches", "output_tiles", "cycles", "instructions")
            },
        ),
        indent=2,
    )
)
