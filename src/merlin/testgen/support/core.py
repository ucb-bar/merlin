"""Write one program for each core ATen overload, with the result that PyTorch computes for it.

The roster is the installed overloads that PyTorch tags ``core``. The calls come from PyTorch's own OpInfo samples and
their gradients, and from the schema for the overloads that no sample gives a telling call.
"""

from __future__ import annotations

import io
import itertools
import json
import shutil
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves, tree_map

from merlin.common import cpu_pool
from merlin.compiler.frontend import ir
from merlin.compiler.frontend.prepare import ALLOWED_ELEMENTS

from .programs import mlir_verifier, refused_by_mlir
from .registry import Unfillable, _bind, _constant, candidate_calls, probe_shapes, resolve
from .search import isolated

TYPES = (torch.float32, torch.int64, torch.bool)
SAMPLES = 48  # Of one OpInfo entry, input type and gradient.
FILLED = 300  # Schema calls tried for one overload.
TRIED = 6  # Calls of one overload that may be captured before it counts as refused.
DISTINCT = 4  # Fewer different input values hide which one a result came from.
SMALL = 16  # A result with fewer elements shows less.
TILE = 4  # Of the shapes that schema calls take.
LARGE = 1 << 15  # Elements of a call that Spike runs in seconds.
SEED = 42


def roster(extra=()):
    """The installed overloads tagged ``core``, and ``extra`` ones."""
    from m2m.coverage import registry

    installed = registry()
    if unknown := sorted(set(extra) - set(installed)):
        raise ValueError("not an installed ATen overload: " + ", ".join(unknown))
    return sorted({key for key in installed if torch.Tag.core in resolve(key).tags} | set(extra))


def _tensors(value):
    return [leaf for leaf in tree_leaves(value) if isinstance(leaf, torch.Tensor)]


def _copies(value):
    return tree_map(lambda leaf: leaf.detach().clone() if isinstance(leaf, torch.Tensor) else leaf, value)


class CoreCall(torch.nn.Module):
    """One overload as a program on real tensors.

    It returns the operands that the call writes, then its results. A complex tensor is a real one with a last axis of
    two, as in ``torch.view_as_real``, and a number is a tensor without axes.
    """

    def __init__(self, overload, args, kwargs):
        super().__init__()
        self.overload, schema = resolve(overload), resolve(overload)._schema
        self.args, self.kwargs = tuple(args), dict(kwargs)
        self.complex = [t.is_complex() for t in _tensors((self.args, self.kwargs))]
        named = dict(zip((a.name for a in schema.arguments), self.args, strict=False)) | self.kwargs
        written = {a.name for a in schema.arguments if a.alias_info is not None and a.alias_info.is_write}
        self.written = [name for name in named if name in written]

    def inputs(self):
        return tuple(_real(t) for t in _tensors((self.args, self.kwargs)))

    def forward(self, *inputs):
        tensors = iter(torch.view_as_complex(t) if pair else t for t, pair in zip(inputs, self.complex, strict=True))
        args, kwargs = tree_map(lambda leaf: next(tensors) if isinstance(leaf, torch.Tensor) else leaf,
                                (self.args, self.kwargs))
        names = [a.name for a in self.overload._schema.arguments]
        given = dict(zip(names, args, strict=False)) | kwargs
        given |= {name: tree_map(torch.clone, given[name]) for name in self.written}
        result = self.overload(*(given[name] for name in names[:len(args)]), **{name: given[name] for name in kwargs})
        operands = _tensors([given[name] for name in self.written])
        returned = [v for v in tree_leaves(result) if v is not None and not any(v is operand for operand in operands)]
        values = tuple(_real(v) if isinstance(v, torch.Tensor) else _number(v) for v in (*operands, *returned))
        return values[0] if len(values) == 1 else values


def _real(tensor):
    return torch.view_as_real(tensor.resolve_conj()) if tensor.is_complex() else tensor


def _number(value):
    kinds = ((torch.bool, (bool, torch.SymBool)), (torch.int64, (int, torch.SymInt)), (torch.float32, (float, torch.SymFloat)))
    return torch.full((), value, dtype=next(dtype for dtype, kind in kinds if isinstance(value, kind)))


def results(model, inputs, fill=True):
    """What PyTorch returns from one fixed random state. ``fill`` puts a marker in memory that no operation wrote."""
    flags = torch.are_deterministic_algorithms_enabled(), torch.utils.deterministic.fill_uninitialized_memory
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.utils.deterministic.fill_uninitialized_memory = fill
    torch.manual_seed(SEED)
    try:
        with torch.no_grad():
            values = model(*(t.clone() for t in inputs))
    finally:
        torch.use_deterministic_algorithms(flags[0])
        torch.utils.deterministic.fill_uninitialized_memory = flags[1]
    return values if isinstance(values, tuple) else (values,)


def comparison(model, inputs):
    """``metadata`` when the values are whatever the memory held, else ``values``."""
    filled = results(model, inputs)
    left = [results(model, inputs, fill=False) for _ in range(8)]  # All are alive, so each one has other memory.
    same = all(a.numpy().tobytes() == b.numpy().tobytes() for again in left for a, b in zip(filled, again, strict=True))
    return "values" if same else "metadata"


def rank(inputs, outputs):
    """Sort key of a call. The first five entries are what a telling call avoids: a type that Merlin does not admit or a
    value that is not finite, a result that is empty or too large to run, a constant result or a lone zero, an unchanged
    input, and few distinct input values."""
    from m2m.bundle import mlir_dtype

    values = torch.cat([v.double().flatten() for v in outputs]) if outputs else torch.empty(0)
    given = torch.cat([v.double().flatten() for v in inputs]) if inputs else torch.empty(0)
    elements = values.numel() + given.numel()
    same = any(a.shape == b.shape and torch.equal(a, b) for a in inputs for b in outputs)
    usable = (bool(values.isfinite().all() and given.isfinite().all())
              and all(mlir_dtype(v.numpy()) in ALLOWED_ELEMENTS for v in (*inputs, *outputs)))
    return (not usable, not values.numel() or elements > LARGE,
            (values.numel() > 1 or not inputs or not values.any()) and values.unique().numel() == 1, same,
            bool(inputs) and given.unique().numel() < DISTINCT, elements < SMALL, elements)


def _told(found, overload, needed=any):
    """Whether the overload has a call, or only calls, that are finite, compute something from distinct values and are small
    enough to run."""
    return needed(not any(key[:5]) for key, _ in found.get(overload, {}).values())


class _Recorder(TorchDispatchMode):
    def __init__(self, wanted):
        super().__init__()
        self.wanted, self.calls = wanted, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) in self.wanted:
            self.calls.append((str(func), *_copies((args, kwargs or {}))))
        return func(*args, **(kwargs or {}))


def _shown(args, kwargs):
    """The call as text, with the type and shape of each tensor."""
    def show(value):
        if isinstance(value, torch.Tensor):
            return f"{str(value.dtype).removeprefix('torch.')}{list(value.shape)}"
        return f"[{', '.join(map(show, value))}]" if isinstance(value, (list, tuple)) else str(value)

    return ", ".join([*map(show, args), *(f"{name}={show(value)}" for name, value in kwargs.items())])


def _pack(source, args, kwargs):
    stream = io.BytesIO()
    torch.save((source, args, kwargs), stream)
    return stream.getvalue()


def _unpack(sample):
    return torch.load(io.BytesIO(sample), weights_only=False)


def _ranked(calls):
    """The best calls of each overload as ``{overload: {(types, text): (rank, call)}}``, one for each combination of
    shapes, types and options. A call that PyTorch refuses alone is left out."""
    found = {}
    for overload, source, args, kwargs in calls:
        try:
            model = CoreCall(overload, args, kwargs)
            inputs = model.inputs()
            types = tuple(str(t.dtype) for t in _tensors((args, kwargs)))
            made = {(types, _shown(args, kwargs)): (rank(inputs, results(model, inputs)), _pack(source, args, kwargs))}
        except Exception:  # noqa: S112
            continue
        _merge(found, {overload: made})
    return found


def _merge(found, more):
    for overload, calls in more.items():
        # An operator may differ by type, so the best call of each type goes before the second best of another.
        seen, order = Counter(), []
        for (types, text), (key, sample) in sorted((calls | found.get(overload, {})).items(), key=lambda item: item[1]):
            order.append((key[:4], seen[types], key, types, text, sample))
            seen[types] += 1
        found[overload] = {(types, text): (key, sample) for _, _, key, types, text, sample in sorted(order)[:TRIED]}


def _sampled(wanted, index):
    """The calls of ``wanted`` overloads that the samples of one OpInfo entry make, and their gradients."""
    from torch.testing._internal.common_methods_invocations import op_db

    info, calls = op_db[index], []
    for dtype in TYPES:
        if dtype not in info.supported_dtypes("cpu"):
            continue
        for gradient in (False, True)[:1 + (dtype.is_floating_point and info.supports_autograd)]:
            torch.manual_seed(SEED)
            samples = (sample for sample in info.sample_inputs("cpu", dtype, requires_grad=gradient)
                       if all(t.numel() for t in _tensors((sample.input, sample.args))))
            for _ in range(SAMPLES):
                recorder = _Recorder(wanted)
                try:
                    sample = next(samples)
                    with recorder:
                        outputs = [v for v in _tensors(info(sample.input, *sample.args, **sample.kwargs)) if v.requires_grad]
                        if outputs:
                            leaves = [v for v in _tensors((sample.input, sample.args)) if v.requires_grad]
                            torch.autograd.grad(outputs, leaves, [torch.rand_like(v) for v in outputs], allow_unused=True)
                except StopIteration:
                    break
                except Exception:  # noqa: S110 - the calls made before the refusal are still legal
                    pass
                calls += [(name, f"{info.name} sample", args, kwargs) for name, args, kwargs in recorder.calls]
    return _ranked(calls)


def _drawn(call, dtype, slot, rng):
    if slot.role != "data":
        return _constant(slot, min((n for s in call.slots() if s.role == "data" for n in s.shape), default=1))
    if dtype.is_floating_point:
        return torch.randn(slot.shape, generator=rng, dtype=dtype)
    return torch.randint(0, 2, slot.shape, generator=rng).bool() if dtype == torch.bool else \
        torch.randint(-9, 10, slot.shape, generator=rng, dtype=dtype)


def _filled(item):
    """The best of the schema calls numbered ``first`` to ``last``, until enough of them are telling."""
    overload, first, last = item
    best = {}
    try:
        for call in itertools.islice(candidate_calls(overload, probe_shapes(TILE), TYPES), first, last):
            for dtype in TYPES if call.slots() else TYPES[:1]:
                rng = torch.Generator().manual_seed(SEED)
                tensors = iter([_drawn(call, dtype, slot, rng) for slot in call.slots()])
                args, kwargs = _bind(call.args, tensors), {name: _bind(value, tensors) for name, value in call.kwargs}
                _merge(best, _ranked([(overload, "schema", args, kwargs)]))
                if len(best.get(overload, ())) == TRIED and _told(best, overload, all):
                    return best
    except Unfillable:
        pass
    return best


def find_calls(overloads, jobs):
    """The best calls of each overload, best first."""
    from torch.testing._internal.common_methods_invocations import op_db

    found = {}
    for calls in isolated(partial(_sampled, frozenset(overloads)), list(range(len(op_db))), jobs, timeout=300):
        if not isinstance(calls, str):
            _merge(found, calls)
    missing = [o for o in overloads if not _told(found, o)]
    crashed = []
    for overload, calls in zip(missing, isolated(_filled, [(o, 0, FILLED) for o in missing], jobs), strict=True):
        if isinstance(calls, str):
            crashed.append(overload)
        else:
            _merge(found, calls)
    # One call that kills PyTorch hides the others of its overload, so each one of those runs alone.
    singles = [(overload, i, i + 1) for overload in crashed for i in range(FILLED // 4)]
    for calls in isolated(_filled, singles, jobs):
        if not isinstance(calls, str):
            _merge(found, calls)
    return found


def _capture(programs, item):
    """Import one call and write its program. Returns the bundle entry, or why the importer refused it."""
    from m2m.api import convert
    from m2m.bundle import write_program
    from m2m.inspect import census

    overload, sample = item
    source, args, kwargs = _unpack(sample)
    model = CoreCall(overload, args, kwargs)
    inputs = model.inputs()
    row = {"overload": overload, "source": source, "call": _shown(args, kwargs)}
    stage, verifier = "export", mlir_verifier()
    try:
        exported = torch.export.export(model, inputs)
        stage = "import"
        torch.manual_seed(SEED)  # An importer that embeds the random state reads this one.
        converted = convert(exported, inputs)
        if converted.opaque_calls:
            return row | {"refusal": "the importer has no lowering for " + ", ".join(sorted(converted.opaque_calls))}
        name = overload.replace(".", "_")
        expected = [v.numpy() for v in results(model, inputs)]
        if (count := len(ir.entry_function(converted.module).function_type.outputs)) != len(expected):
            return row | {"refusal": f"the importer returns {count} of {len(expected)} results"}
        shutil.rmtree(programs / name, ignore_errors=True)
        entry = write_program(programs / name, mlir_text=converted.mlir_text, arguments=converted.arguments, outputs=expected)
        if invalid := verifier and refused_by_mlir(verifier, programs / name / "model.mlir"):
            shutil.rmtree(programs / name)
            return row | {"refusal": f"the importer wrote {invalid}"}
    except Exception as error:
        return row | {"refusal": f"{stage}: {type(error).__name__}: {' '.join(str(error).split())[:300]}"}
    return row | {"program": {"name": name, "dir": name, "census": census(converted.module),
                              "comparison": comparison(model, inputs), **entry}}


def generate_core(out, *, extra=(), only=(), jobs=None):
    """Write ``out/programs``, a bundle with a program for each overload, and ``out/core.json`` with what became of each."""
    from m2m.bundle import write_manifest

    out, jobs = Path(out), jobs or cpu_pool.capacity()
    if out.exists() or out.is_symlink():
        raise FileExistsError("the core suite needs a fresh output directory")
    names = roster(extra)
    if unknown := sorted(set(only) - set(names)):
        raise ValueError("not in the roster: " + ", ".join(unknown))
    names = sorted(set(only)) or names
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        root = Path(scratch) / "core"
        programs = root / "programs"
        programs.mkdir(parents=True)
        calls = find_calls(names, jobs)
        rows = {name: {"overload": name, "refused": []} for name in names}
        for attempt in range(TRIED):
            items = [(name, list(calls[name].values())[attempt][1]) for name in names
                     if "program" not in rows[name] and attempt < len(calls.get(name, ()))]
            for (name, _), row in zip(items, isolated(partial(_capture, programs), items, jobs, timeout=300), strict=True):
                if isinstance(row, str):
                    row = {"overload": name, "refusal": "PyTorch or the importer crashed"}
                rows[name]["refused"].append(row) if "refusal" in row else rows[name].update(row)
        for row in rows.values():
            if "program" not in row:
                # A refused export may come from a call that PyTorch wrongly accepts, so an importer's reason goes first.
                reasons = sorted((tried["refusal"] for tried in row["refused"]), key=lambda r: r.startswith("export: "))
                row["refusal"] = reasons[0] if reasons else "no legal call found"
        write_manifest(programs, {"format": "as_authored", "workload": {"name": "core_aten"}, "bindings": [],
                                  "programs": [row["program"] for row in rows.values() if "program" in row]})
        report = {"schema": "merlin.core_operators", "torch": str(torch.__version__),
                  "operators": [row | ({"program": row["program"]["name"]} if "program" in row else {})
                                for row in rows.values()]}
        (root / "core.json").write_text(json.dumps(report, indent=2) + "\n")
        root.rename(out)
    return report
