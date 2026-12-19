"""Link typed MLIR calls to OOT device images through the graph runtime."""

import json
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from xdsl.dialects.builtin import ModuleOp, StringAttr
from xdsl.dialects.func import CallOp, FuncOp, ReturnOp
from xdsl.ir import Region

from merlin.common.digest import sha256_bytes
from merlin.compiler.frontend import ir
from merlin.compiler.interface import verify
from merlin.contracts.machine import isa_digest

from .graph import link_regions
from .ownership import AsyncQueue, AsyncRegion


IMAGE = "merlin_runtime.device_image"
RECEIPT = "merlin_runtime.compile_receipt"
RECEIPT_DIGEST = "merlin_runtime.compile_sha256"


@dataclass(frozen=True)
class DeviceImage:
    record: dict
    abi: dict
    code: bytes
    compile_sha256: str


def _file(root, name):
    if not isinstance(name, str):
        raise ValueError(f"expected a relative file path in {root}")
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"{name!r} is not a file relative to {root}")
    return path


def load_image(receipt, design, *, binary=None, digest=None):
    """Load an image and ABI only when they match the compile receipt and design."""
    raw = receipt.read_bytes()
    actual = sha256_bytes(raw)
    if digest is not None and actual != digest:
        raise ValueError("the compile receipt differs from the linked MLIR declaration")
    record = json.loads(raw)
    image = record.get("device_image", {})
    if (not isinstance(image, dict) or record.get("schema") != "merlin.oot.compile"
            or record.get("design_sha256") != design.sha256
            or image.get("isa_sha256") != isa_digest(design)
            or record.get("mapping") not in design.software["mappings"]):
        raise ValueError("the device image does not match the selected spec")
    image_path = _file(receipt.parent, image["path"])
    if binary is not None and binary != image_path:
        raise ValueError("the linked binary differs from the path in the compile receipt")
    code = image_path.read_bytes()
    abi = _file(receipt.parent, image["abi"]).read_bytes()
    if not code or sha256_bytes(code) != image["sha256"] or sha256_bytes(abi) != image["abi_sha256"]:
        raise ValueError("the device image or ABI differs from the compile receipt")
    if image.get("format") == "raw-le32" and (
        type(image.get("word_count")) is not int or image["word_count"] * 4 != len(code)
    ):
        raise ValueError("the declared instruction word count differs from the image")
    abi = json.loads(abi)
    if not isinstance(abi, dict):
        raise ValueError("a device image requires an ABI object")
    return DeviceImage(record, abi, code, actual)


def image_adapter(repository, design):
    """Load the device-image adapter declared by the selected OOT."""
    from merlin.oot.repository.manifest import load

    repository = Path(repository).resolve()
    if load(repository).target != design.name:
        raise ValueError("the OOT target does not match the selected spec")
    profile = json.loads((repository / "runtime/device-image.json").read_text())
    if profile.get("schema") != "merlin.runtime.device_image.v1":
        raise ValueError("unsupported OOT device image runtime profile")
    adapter = _file(repository, profile.get("adapter"))
    source = spec_from_file_location(f"merlin_{design.name}_image_adapter", adapter)
    if source is None or source.loader is None:
        raise ValueError(f"cannot load the OOT device image adapter at {adapter}")
    module = module_from_spec(source)
    source.loader.exec_module(module)
    return module


def image_binder(repository, *, design, async_queue=None, **options):
    """Bind device images, using a qualified queue only when the adapter supports it."""
    if async_queue is not None and not isinstance(async_queue, AsyncQueue):
        raise ValueError("image async opt-in requires a qualified queue")
    module = image_adapter(repository, design)
    binder = getattr(module, "bind_image", None)
    if not callable(binder):
        raise ValueError(f"{module.__file__} must define bind_image")

    bind_async = getattr(module, "bind_image_async", None)

    def bind(image, signature):
        if async_queue is not None and callable(bind_async):
            binding = bind_async(image, signature, design=design, queue=async_queue, **options)
            if binding is not None:
                if not isinstance(binding, AsyncRegion) or binding.queue is not async_queue:
                    raise ValueError("image async adapter returned a binding for a different queue")
                return binding
        return binder(image, signature, design=design, **options)

    return bind


def emit_image_call(interface, receipt, destination, *, design):
    """Write a typed call to the compiled interface using a relative receipt path."""
    text = Path(interface).read_bytes()
    module = ir.parse(text.decode())
    from merlin.compiler.placement import outlined

    if outlined.UNITS in module.attributes:
        outlined.verify(module, [design])
    else:
        module.verify()
        verify(module, [design])
    receipt = Path(receipt).resolve()
    image = load_image(receipt, design)
    if sha256_bytes(text) != image.record["input_sha256"]:
        raise ValueError("the compiled image was produced from a different MLIR interface")
    source = ir.entry_function(module)
    name = source.sym_name.data
    if image.abi.get("entry") != name:
        raise ValueError("the compiled ABI names a different entry function")
    device = FuncOp(f"{name}_image", source.function_type, Region(), visibility="private")
    destination = Path(destination)
    relative_receipt = receipt.relative_to(destination.resolve().parent)
    binary = relative_receipt.parent / image.record["device_image"]["path"]
    device.attributes.update({
        IMAGE: StringAttr(binary.as_posix()),
        RECEIPT: StringAttr(relative_receipt.as_posix()),
        RECEIPT_DIGEST: StringAttr(image.compile_sha256),
    })
    entry = FuncOp(name, source.function_type)
    block = entry.body.block
    call = CallOp(device.sym_name.data, block.args, source.function_type.outputs.data)
    block.add_ops([call, ReturnOp(*call.results)])
    linked_module = ModuleOp([device, entry])
    linked_module.verify()
    destination.write_text(ir.print_custom(linked_module) + "\n", encoding="utf-8")
    return source.function_type


def link_image_calls(source, *, design, bind):
    """Bind image declarations in a straight-line MLIR function.

    The adapter validates each image's ABI and returns a synchronous callable
    or an asynchronous binding on the qualified graph queue.
    """
    source = Path(source).resolve()
    module = ir.parse(source.read_text())
    module.verify()
    entry = ir.entry_function(module)
    if len(entry.body.blocks) != 1:
        raise ValueError("an image graph requires one straight-line entry block")
    declarations = {op.sym_name.data: op for op in module.ops
                    if isinstance(op, FuncOp) and not op.body.blocks}
    block = entry.body.block
    inputs = tuple(range(len(block.args)))
    slots = dict(zip(block.args, inputs, strict=True))
    commands = []
    for op in list(block.ops)[:-1]:
        if not isinstance(op, CallOp):
            raise ValueError("an image graph supports calls to declared device functions")
        results = list(range(len(slots), len(slots) + len(op.results)))
        commands.append({"target": "device", "operations": [op.callee.root_reference.data],
                         "inputs": [slots[val] for val in op.arguments], "outputs": results})
        slots.update(zip(op.results, results, strict=True))
    if not isinstance(block.last_op, ReturnOp):
        raise ValueError("an image graph must end with func.return")
    returns = tuple(slots[val] for val in block.last_op.arguments)
    implementations = {}

    def resolve(region):
        name, = region["operations"]
        if name not in implementations:
            if name not in declarations:
                raise ValueError(f"missing external device declaration @{name}")
            declaration = declarations[name]
            binary, receipt, digest = (declaration.attributes.get(key) for key in (IMAGE, RECEIPT, RECEIPT_DIGEST))
            if not all(isinstance(value, StringAttr) for value in (binary, receipt, digest)):
                raise ValueError(f"missing device image, compile receipt or digest for @{name}")
            image = load_image(_file(source.parent, receipt.data), design,
                               binary=_file(source.parent, binary.data), digest=digest.data)
            implementations[name] = bind(image, declaration.function_type)
        return implementations[name]

    graph = link_regions(commands, returns, resolve, inputs=inputs)

    def invoke(arguments, context=None):
        live = graph.run(dict(zip(inputs, arguments, strict=True)), context)
        return tuple(live[slot] for slot in returns)

    return invoke
