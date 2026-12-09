"""Replay complete application sections from exact frontend FX-to-SSA bindings."""

from __future__ import annotations

import operator
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

import numpy as np
from xdsl.dialects.builtin import TensorType
from xdsl.traits import is_side_effect_free

from merlin.api import load_bundle
from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
from merlin.compiler.frontend import ir, quant
from merlin.compiler.frontend.sections import ARGUMENT
from merlin.verification import reference
from merlin.verification.numerical import FloatPolicy, compare, load_program


class SectionRefusal(ValueError):
    """A section has a boundary or effect that cannot be replayed exactly."""


def _tensor(value):
    import torch

    if not isinstance(value, torch.Tensor):
        raise SectionRefusal("boundary is not a PyTorch tensor")
    return value.detach().resolve_conj().resolve_neg().clone()


def _restore_dense_layout(graph, node, original):
    """Materialize a saved dense CPU layout from canonically stored data."""
    import torch

    shape, stride = original.shape, original.stride()
    order = sorted(range(original.ndim), key=lambda dimension: (-stride[dimension], dimension))
    inverse = [order.index(dimension) for dimension in range(original.ndim)]
    if original.permute(order).is_contiguous():
        # Equivalent to staging the bytes in the physical axis order, then restoring the
        # logical view. This preserves layouts that select different PyTorch CPU kernels.
        physical_shape = tuple(shape[dimension] for dimension in order)
        dense_strides = torch.empty(physical_shape, device="meta").stride()
        if tuple(dense_strides[dimension] for dimension in inverse) == stride:
            physical = graph.call_function(torch.ops.aten.permute.default, (node, order))
            copied = graph.call_function(torch.ops.aten.clone.default, (physical,),
                                         {"memory_format": torch.contiguous_format})
            return graph.call_function(torch.ops.aten.permute.default, (copied, inverse))
    raise SectionRefusal(f"unsupported saved boundary strides {stride}")


def _typed_formats():
    import torch

    return (
        ("bf16", torch.bfloat16, np.uint16),
        ("f8E4M3FN", torch.float8_e4m3fn, np.uint8),
    )


def _torch_tensor(array):
    import torch

    for _, dtype, word in _typed_formats():
        if array.dtype.name == str(dtype).removeprefix("torch."):
            return torch.from_numpy(np.array(array.view(word), copy=True)).view(dtype)
    return torch.from_numpy(np.array(array, copy=True))


def _numpy_tensor(tensor, *, raw_words=False):
    import torch

    value = tensor.detach().contiguous()
    for element, dtype, word in _typed_formats():
        if value.dtype == dtype:
            torch_word = torch.uint8 if word is np.uint8 else torch.uint16
            stored = value.reshape(-1).view(torch_word).numpy().reshape(value.shape)
            return stored if raw_words else stored.view(reference.storage_dtype(element))
    return value.numpy()


def _compare_section_value(actual, expected):
    target = _numpy_tensor(expected)
    for _, dtype, word in _typed_formats():
        if expected.dtype == dtype and actual.dtype == target.dtype:
            # Packed bf16/f8 store a signed zero and implementation-defined NaN payloads.
            # Require exact storage agreement for this section witness.
            row = compare(actual.view(word), target.view(word), FloatPolicy())
            return {**row, "dtype": str(target.dtype), "policy": "exact_storage_words"}
    return compare(actual, target, FloatPolicy())


def _bits(tensor):
    import torch

    return tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()


def _same_tensor(actual, expected):
    return (actual.dtype == expected.dtype and actual.shape == expected.shape
            and np.array_equal(_bits(actual), _bits(expected)))


def _verify_source_outputs(outputs, goldens, *, exact, stage):
    import torch

    outputs = torch.utils._pytree.tree_leaves(outputs)
    if len(outputs) != len(goldens) or any(not isinstance(value, torch.Tensor) for value in outputs):
        raise SectionRefusal(f"{stage} does not return exactly the captured tensor results")
    checks = []
    for actual, expected in zip(outputs, goldens, strict=True):
        identical = _same_tensor(actual, _torch_tensor(expected))
        row = {"dtype": str(expected.dtype), "shape": list(expected.shape), "bit_exact": identical}
        if exact or not np.issubdtype(expected.dtype, np.floating):
            row.update(ok=identical, policy="exact_storage_words")
        else:
            row.update(compare(_numpy_tensor(actual), expected, FloatPolicy()))
        if not row["ok"]:
            raise SectionRefusal(f"{stage} disagrees with the saved phase golden")
        checks.append(row)
    return checks


def _same_phase_body(original, replayed):
    # Torch renames some serialized FX origins, such as `split` to `split_tensor`.
    # The original section report retains those names. Neither they nor their spelling
    # determine SSA equivalence. Source runtime identifies the PyTorch build that
    # folded a literal. The literal itself still has to match exactly.
    copies = (original.clone(), replayed.clone())
    for function in copies:
        for op in function.body.walk():
            op.attributes.pop("prov.original_sites", None)
            op.attributes.pop("prov.source_runtime", None)
    return copies[0].body.is_structurally_equivalent(copies[1].body)


def _dead_tensor_operation(op):
    if not op.results or not all(isinstance(result.type, TensorType) for result in op.results):
        return False
    if "prov.int8_conversion" in op.attributes:
        return False
    if is_side_effect_free(op):
        return True
    # xDSL does not attach an effect trait to linalg.generic. In tensor form, only
    # its scalar body can have an effect. Its index and terminator consume no storage.
    return (op.name == "linalg.generic"
            and all(isinstance(operand.type, TensorType) for operand in op.operands)
            and all(is_side_effect_free(inner) or inner.name in {"linalg.index", "linalg.yield", "scf.yield"}
                    for inner in op.walk() if inner is not op))


def _proven_dead(part, candidate):
    dead = set()
    for index in sorted(candidate, reverse=True):
        op = part._ops[index]
        if (_dead_tensor_operation(op)
                and all(part._users.get((index, result), set()) <= dead for result in range(len(op.results)))):
            dead.add(index)
    return dead


class _Phase:
    """A re-imported source proven to reproduce the selected capture on recorded arguments."""

    def __init__(self, bundle, program, part, source):
        import torch
        from m2m.api import ConversionError, convert

        self.part = part
        data = load_program(bundle.path, program.name)
        if bundle.format == "int8" or data.int8_conversions is not None:
            import torch.ao.quantization.fx._decomposed  # noqa: F401 - registers saved ATen operators
        try:
            exported = torch.export.load(source)
        except (OSError, RuntimeError, ValueError) as error:
            raise SectionRefusal(f"PyTorch could not load the phase source: {error}") from error
        signature = exported.graph_signature
        if signature.user_inputs_to_mutate or signature.buffers_to_mutate or signature.parameters_to_mutate:
            raise SectionRefusal("mutating source programs require an explicit state boundary")
        args = tuple(_torch_tensor(value) for arg, value in zip(program.arguments, data.arguments, strict=True)
                     if arg.kind == "input")
        with torch.no_grad():
            source_outputs = exported.module()(*args)
        raw_checks = _verify_source_outputs(source_outputs, data.goldens, exact=True, stage="saved PyTorch export")
        try:
            result = convert(exported, args)
        except ConversionError as error:
            raise SectionRefusal(f"model2MLIR refused the phase source: {error}") from error
        if result.opaque_calls:
            raise SectionRefusal(f"phase source has opaque calls: {result.opaque_calls}")
        original = ir.entry_function(part.module)
        received = ir.entry_function(result.module)
        # Older captures predate argument-ID metadata. Bind and compare arguments below.
        if dict(original.attributes) != dict(received.attributes):
            raise SectionRefusal("re-imported source function attributes changed")
        # Parse through Merlin's context as in the recorded phase. model2MLIR has
        # registered quant_ext operations while Merlin intentionally prepares them from generic IR.
        replayed = ir.entry_function(ir.parse(result.mlir_text))
        if ({k: v for k, v in original.properties.items() if k != "arg_attrs"}
                != {k: v for k, v in replayed.properties.items() if k != "arg_attrs"}
                or not _same_phase_body(original, replayed)):
            raise SectionRefusal("re-imported source body differs from the captured SSA")
        prepared_args = []
        if len(result.arguments) != len(program.arguments):
            raise SectionRefusal("source export argument count differs from the captured phase")
        for old, new, expected in zip(program.arguments, result.arguments, data.arguments, strict=True):
            if (old.name, old.kind, old.target) != (new.name, new.kind, new.target):
                raise SectionRefusal(f"argument identity changed for {old.name}")
            if tuple(new.value.shape) != old.tensor.shape:
                raise SectionRefusal(f"argument shape changed for {old.name}")
            snapshot = _torch_tensor(expected).reshape(new.value.shape)
            if not _same_tensor(new.value, snapshot):
                raise SectionRefusal(f"argument bytes changed for {old.name}")
            prepared_args.append(new.value)

        self.fx = result.exported_program.graph_module
        self.nodes = {node.name: node for node in self.fx.graph.nodes}
        block = received.body.block
        refs = {value: (ARGUMENT, i) for i, value in enumerate(block.args)}
        self.owned_ops = defaultdict(set)
        for index, op in enumerate(block.ops):
            refs.update({value: (index, i) for i, value in enumerate(op.results)})
            if (node := result.fx_operations.get(op)) is not None and not part._cheap[index]:
                self.owned_ops[node].add(index)
        self.by_ref = defaultdict(list)
        self.by_node = {}
        for name, value in result.fx_values.items():
            if value in refs:
                ref = refs[value]
                self.by_ref[ref].append(name)
                self.by_node[name] = ref
        self.values = {}
        needed_refs = {ref for section in part.sections for ref in (*section.inputs, *section.outputs)}
        needed_refs.update(refs[value] for value in block.last_op.operands if value in refs)
        conversion_refs = {
            ref: value.owner.attributes["prov.int8_conversion"].value.data
            for value, ref in refs.items() if ref[0] >= 0 and "prov.int8_conversion" in value.owner.attributes
        }
        self.conversion_tensors = {}
        needed_refs.update(conversion_refs)

        class Recorder(torch.fx.Interpreter):
            def run_node(interpreter, node):
                value = super().run_node(node)
                if self.by_node.get(node.name) in needed_refs and isinstance(value, torch.Tensor):
                    self.values[node.name] = _tensor(value)
                return value

        output = self.execute(Recorder(self.fx), prepared_args)
        decomposed_checks = _verify_source_outputs(
            output, data.goldens, exact=bundle.format != "fp32", stage="decomposed PyTorch source",
        )
        self.checks = {"saved_export": raw_checks, "decomposed_export": decomposed_checks}
        if data.int8_conversions is not None:
            if set(conversion_refs.values()) != set(range(len(data.int8_conversions))):
                raise SectionRefusal("re-imported source does not preserve all recorded conversions")
            for ref, index in conversion_refs.items():
                candidates = [name for name in self.by_ref[ref] if name in self.values]
                if not candidates or not any(_same_tensor(self.values[name], torch.from_numpy(
                        data.int8_conversions[index].copy())) for name in candidates):
                    raise SectionRefusal(f"PyTorch conversion {index} differs from the captured tensor")
                refinement = data.refinement[index] if data.refinement else 1.0
                self.conversion_tensors[index] = data.int8_conversions[index], refinement
        for ref in needed_refs:
            self.by_ref[ref] = [name for name in self.by_ref[ref] if name in self.values]
        self.aliases = {node.name for node in self.fx.graph.nodes if node.target is operator.getitem}

    def input_snapshot(self, ref):
        names = self.by_ref[ref]
        if not names or not all(_same_tensor(self.values[names[-1]], self.values[name]) for name in names):
            raise SectionRefusal(f"no consistent PyTorch value for SSA boundary {ref}")
        return self.values[names[-1]]

    @staticmethod
    def execute(interpreter, inputs):
        import torch

        with torch.no_grad():
            return interpreter.run(*inputs)

    def outline(self, section):
        import torch

        operations = set(section.ops)
        boundary = set(section.inputs)
        for ref in (*section.inputs, *section.outputs):
            if not self.by_ref[ref]:
                raise SectionRefusal(f"SSA boundary {ref} is internal to an ATen lowering")
        outs = [self.nodes[self.by_ref[ref][-1]] for ref in section.outputs]
        queue, selected = list(outs), set()
        while queue:
            node = queue.pop()
            if self.by_node.get(node.name) in boundary or node in selected:
                continue
            owned = self.owned_ops[node.name]
            if node.op != "call_function":
                raise SectionRefusal(f"FX node {node.name} crosses the section without an SSA boundary")
            if (node.target is not operator.getitem and
                    (not isinstance(node.target, torch._ops.OpOverload) or node.target._schema.is_mutable)):
                raise SectionRefusal(f"FX node {node.name} has unsupported effects or nested control flow")
            if owned - operations or not (owned or node.name in self.aliases or node.name in self.by_node):
                raise SectionRefusal(f"FX node {node.name} is split by the SSA section boundary")
            selected.add(node)
            queue.extend(node.all_input_nodes)
        lowered = {i for node in selected for i in self.owned_ops[node.name]}
        unrepresented = operations - lowered
        dead = _proven_dead(self.part, unrepresented)
        if missing := unrepresented - dead:
            raise SectionRefusal(f"{len(missing)} SSA operations have no selected FX origin "
                                 f"at positions {sorted(missing)[:12]}")
        graph, replacements, args = torch.fx.Graph(), {}, []
        model = torch.nn.Module()
        for index, (ref, role) in enumerate(zip(section.inputs, section.roles, strict=True)):
            names = self.by_ref[ref]
            value = self.input_snapshot(ref)
            cached = value.clone(memory_format=torch.contiguous_format)
            if role == "state":
                replacement = graph.get_attr(f"state_{index}")
                model.register_buffer(f"state_{index}", cached)
            else:
                replacement = graph.placeholder(f"input_{index}")
                args.append(cached)
            if value.stride() != cached.stride():
                replacement = _restore_dense_layout(graph, replacement, value)
            replacements.update((self.nodes[name], replacement) for name in names)
        for node in self.fx.graph.nodes:
            if node in selected:
                replacements[node] = graph.node_copy(node, replacements.__getitem__)
        graph.output(tuple(replacements[node] for node in outs))
        graph.lint()
        outlined = torch.fx.GraphModule(model, graph)
        expected = [self.values[node.name] for node in outs]
        physical = [_numpy_tensor(self.values[self.by_ref[ref][-1]]) for ref in section.inputs]
        text, _ = self.part.section_program(section)
        saved = ir.parse(text)
        quant.lower_quantize(saved)
        try:
            observed = reference.evaluate(saved, physical)
        except reference.ReferenceError as error:
            raise SectionRefusal(f"CPU reference cannot execute the captured SSA section: {error}") from error
        checks = [_compare_section_value(value, tensor) for value, tensor in zip(observed, expected, strict=True)]
        if not all(row["ok"] for row in checks):
            raise SectionRefusal("captured SSA section output does not agree with the deployed PyTorch value")
        output = self.execute(torch.fx.Interpreter(outlined), args)
        if not all(_same_tensor(actual, wanted) for actual, wanted in zip(output, expected, strict=True)):
            raise SectionRefusal("outlined PyTorch changed a parent boundary tensor")
        return outlined, tuple(args), expected, checks, sorted(dead)


def _export_section(phase, section, model, inputs, expected, folder):
    import torch

    try:
        exported = torch.export.export(model, inputs)
    except (RuntimeError, ValueError, torch._dynamo.exc.TorchDynamoException) as error:
        raise SectionRefusal(f"PyTorch could not export the complete section: {error}") from error
    local_marks = {index: local for local, index in enumerate(section.conversions)}
    renumbered = set()
    for node in exported.graph.nodes:
        meta = node.meta.get("custom", {})
        if (index := meta.get("m2m_int8_conversion")) is not None:
            if index not in local_marks or index in renumbered:
                raise SectionRefusal("section export changed the parent conversion bindings")
            node.meta["custom"] = {**meta, "m2m_int8_conversion": local_marks[index]}
            renumbered.add(index)
    if renumbered != set(local_marks):
        raise SectionRefusal("section export omitted a parent conversion")
    folder.mkdir(parents=True)
    path = folder / "program.pt2"
    torch.export.save(exported, path)
    with torch.no_grad():
        actual = torch.export.load(path).module()(*inputs)
    if not all(_same_tensor(a, b) for a, b in zip(actual, expected, strict=True)):
        raise SectionRefusal("serialized export changes a PyTorch boundary tensor")
    if local_marks:
        np.savez(folder / "int8-conversions.npz", **{
            f"c{local}": phase.conversion_tensors[index][0] for index, local in local_marks.items()
        })
        write_pretty_json(folder / "int8-refinement.json", {
            str(local): phase.conversion_tensors[index][1] for index, local in local_marks.items()
        })
    return path, actual


def replay_pytorch_phase(incoming, found, program, source, destination, *, package=None):
    """Wire live PyTorch section outputs to their consumers and verify the entire phase."""
    bundle = load_bundle(incoming)
    part = found.partition(program)
    graph = part.boundary_graph()
    dependencies = {section.index: set() for section in part.sections if section.outputs}
    for edge in graph["edges"]:
        if "section" in edge["producer"]:
            for dest in edge["consumers"]:
                if dest["section"] in dependencies:
                    dependencies[dest["section"]].add(edge["producer"]["section"])
    try:
        order = list(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        raise SectionRefusal("selected partition has cyclic section dependencies") from error
    phase = _Phase(bundle, bundle.program(program), part, source)
    destination = Path(destination)
    destination.mkdir(parents=True)
    live, sections, cases = {}, [], []
    for index in order:
        section = part.sections[index]
        model, _, expected, _, omitted = phase.outline(section)
        args = []
        for ref, role in zip(section.inputs, section.roles, strict=True):
            if role != "activation":
                continue
            snapshot = phase.input_snapshot(ref)
            if ref[0] == ARGUMENT:
                value = snapshot
            elif ref in live:
                value = live[ref]
            else:
                raise SectionRefusal(f"{section.label}: no replayed producer for live operand {ref}")
            if not _same_tensor(value, snapshot):
                raise SectionRefusal(f"{section.label}: live operand {ref} differs from the captured value")
            args.append(value.contiguous())
        args = tuple(args)
        name = f"section_{index:03d}"
        folder = destination / "sources" / name
        path, outputs = _export_section(phase, section, model, args, expected, folder)
        cases.append((name, folder, args, [_numpy_tensor(value, raw_words=True) for value in expected]))
        live.update(zip(section.outputs, outputs, strict=True))
        sections.append({"index": index, "signature": section.signature, "file": path.relative_to(destination).as_posix(),
                         "sha256": sha256_file(path),
                         "live_inputs": sum(ref[0] != ARGUMENT for ref in section.inputs),
                         "omitted_proven_dead_ops": omitted, "exact_outputs": len(outputs)})

    data = load_program(incoming, program, io_only=True)
    returned = [None] * len(data.goldens)
    for edge in graph["edges"]:
        ref = tuple(edge["value"])
        for port in edge["returns"]:
            if "section" in edge["producer"] and ref not in live:
                raise SectionRefusal(f"{program}: no replayed producer for phase result {port}")
            returned[port] = live[ref] if ref in live else phase.input_snapshot(ref)
    checks = _verify_source_outputs(returned, data.goldens, exact=bundle.format != "fp32", stage="stitched PyTorch phase")
    for edge in graph["edges"]:
        ref = tuple(edge["value"])
        if ref in live:
            edge["producer_cpu_sha256"] = sha256_bytes(_bits(live[ref]).tobytes())
    record = {"schema": "merlin.pytorch_section_replay.v1", "bundle_sha256": sha256_file(bundle.path / "bundle.json"),
              "source_export_sha256": sha256_file(source), "graph": graph, "replayed_sections": sections,
              "phase_checks": checks, "ok": True}
    if package is not None:
        record["checked_interfaces"] = package(cases)
    write_pretty_json(destination / "replay.json", record)
    return record


def generate_pytorch_sections(incoming, found, source_exports, destination):
    """Assemble replayable witnesses and refusal reasons for every live structural signature."""
    bundle = load_bundle(incoming)
    phases, failures = {}, {}
    for part in found.partitions:
        source = source_exports.get(part.program)
        if source is None:
            failures[part.program] = "captured phase has no recoverable source export"
            continue
        try:
            phases[part.program] = _Phase(bundle, bundle.program(part.program), part, source)
        except SectionRefusal as error:
            failures[part.program] = str(error)
    cases, receipts = [], []
    destination.mkdir(parents=True)
    for group in found.groups:
        section = group.sections[0]
        if not section.outputs:
            continue
        receipt = {"signature": group.signature, "origin": section.label, "occurrences": group.multiplicity}
        if section.program in failures:
            receipt.update(status="refused", reason=failures[section.program])
        else:
            try:
                phase = phases[section.program]
                model, inputs, expected, checks, dead = phase.outline(section)
                name = f"section_{len(receipts):03d}"
                folder = destination / "source" / name
                path, _ = _export_section(phase, section, model, inputs, expected, folder)
                cases.append((name, folder, inputs, [_numpy_tensor(value, raw_words=True) for value in expected]))
                receipt.update(status="captured", program=name, checks=checks,
                               torch_export=path.relative_to(destination).as_posix(),
                               omitted_proven_dead_ops=dead,
                               parent_int8_conversions=section.conversions)
            except SectionRefusal as error:
                receipt.update(status="refused", reason=str(error))
        receipts.append(receipt)
    write_pretty_json(destination / "coverage.json", {
        "parent_bundle_sha256": sha256_file(Path(incoming) / "bundle.json"),
        "phase_sources": {name: sha256_file(path) for name, path in source_exports.items()},
        "phase_output_checks": {name: phase.checks for name, phase in phases.items()},
        "live_signatures": len(receipts), "captured_signatures": len(cases),
        "dead_sections": [section.label for part in found.partitions for section in part.sections
                          if not section.outputs],
        "sections": receipts,
    })
    return cases
