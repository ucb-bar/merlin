"""Link typed MLIR calls to OOT device images through the graph runtime."""

import json
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from xdsl.dialects.builtin import ModuleOp, StringAttr
from xdsl.dialects.func import CallOp, FuncOp, ReturnOp
from xdsl.ir import Region

from merlin.common.digest import sha256_bytes, sha256_file, write_pretty_json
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

    @property
    def mappings(self):
        """The distinct, validated mapping names in this receipt."""
        return (self.record["mapping"],) if "mapping" in self.record else tuple(self.record["mappings"])


def publish_image(directory, source: bytes, context, target, *, code, abi, metadata):
    """Publish a device image and ABI bound to the input bytes consumed by the compiler."""
    from merlin.contracts import load_design

    selected = context.get("designs", {}).get(target)
    if not selected:
        raise ValueError("device image emission requires the selected design in compile context")
    design = load_design(Path(selected))
    if design.name != target:
        raise ValueError("device image emission received a different design")
    if not isinstance(code, bytes) or not code or not isinstance(abi, dict):
        raise ValueError("device image emission requires nonempty bytes and an ABI object")
    if not isinstance(metadata, dict) or metadata.keys() - {"mapping", "mappings", "format", "word_count"}:
        raise ValueError("device image metadata accepts declared mappings, format and optional word_count")
    mappings, encoding = _image_mappings(metadata, design), metadata.get("format")
    if not isinstance(encoding, str) or not encoding:
        raise ValueError("device image requires a binary format")
    words = metadata.get("word_count")
    if ("word_count" in metadata and (type(words) is not int or words < 1)
            or encoding == "raw-le32" and (words is None or words * 4 != len(code))):
        raise ValueError("device image word count differs from its binary format")
    image_path, abi_path = directory / "program.bin", directory / "abi.json"
    write_pretty_json(abi_path, abi)
    image_path.write_bytes(code)
    image = {"path": image_path.name, "abi": abi_path.name, "format": encoding,
             "sha256": sha256_bytes(code), "abi_sha256": sha256_file(abi_path), "isa_sha256": isa_digest(design)}
    if words is not None:
        image["word_count"] = words
    identity = {"mapping": mappings[0]} if len(mappings) == 1 else {"mappings": list(mappings)}
    return {"input_sha256": sha256_bytes(source), "design_sha256": design.sha256,
            **identity, "device_image": image}


def _image_mappings(record, design):
    if "mapping" in record and "mappings" not in record:
        mappings = [record["mapping"]]
    elif "mappings" in record and "mapping" not in record:
        mappings = record["mappings"]
        if not isinstance(mappings, list) or len(mappings) < 2:
            raise ValueError("a device image mapping list requires at least two mappings")
    else:
        raise ValueError("device image requires an unambiguous declared mapping or mapping list")
    tables = ("mappings", "elementwise_mappings", "move_mappings", "region_mappings")
    declared = set().union(*(design.software.get(key, {}) for key in tables))
    if (any(not isinstance(mapping, str) or mapping not in declared for mapping in mappings)
            or len(set(mappings)) != len(mappings)):
        raise ValueError("device image requires distinct declared mappings")
    return tuple(mappings)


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
            or image.get("isa_sha256") != isa_digest(design)):
        raise ValueError("the device image does not match the selected spec")
    _image_mappings(record, design)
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


def _verified_entry(payload, design):
    from merlin.compiler.interface import DISPATCH
    from merlin.compiler.interface.tiles import TILE
    from merlin.compiler.placement import outlined

    module = ir.parse(payload.decode("utf-8"))
    if outlined.UNITS in module.attributes:
        outlined.verify(module, [design])
        mappings = {row.mapping for row in outlined.dispatches(module)}
    else:
        module.verify()
        verify(module, [design])
        mappings = {op.attributes["mapping"].data for op in module.walk() if ir.op_name(op) in (TILE, DISPATCH)}
    return ir.entry_function(module).clone_without_regions(), mappings


def _check_source(image, payload, entry, mappings):
    if image.record["input_sha256"] != sha256_bytes(payload):
        raise ValueError("the compiled image was produced from a different MLIR interface")
    if image.abi.get("entry") != entry.sym_name.data:
        raise ValueError("the compiled ABI names a different entry function")
    if mappings and set(image.mappings) != mappings:
        raise ValueError(f"image mappings {list(image.mappings)} differ from placed mappings {sorted(mappings)}")


def emit_image_call(interface, receipt, destination, *, design):
    """Write a typed call to the compiled interface using a relative receipt path."""
    text = Path(interface).read_bytes()
    source, mappings = _verified_entry(text, design)
    receipt = Path(receipt).resolve()
    image = load_image(receipt, design)
    _check_source(image, text, source, mappings)
    name = source.sym_name.data
    device = FuncOp(f"{name}_image", source.function_type, Region(), visibility="private")
    destination = Path(destination)
    _bind_declaration(device, image, receipt, destination.resolve().parent)
    entry = FuncOp(name, source.function_type)
    block = entry.body.block
    call = CallOp(device.sym_name.data, block.args, source.function_type.outputs.data)
    block.add_ops([call, ReturnOp(*call.results)])
    linked_module = ModuleOp([device, entry])
    linked_module.verify()
    destination.write_text(ir.print_custom(linked_module) + "\n", encoding="utf-8")
    return source.function_type


def _bind_declaration(declaration, image, receipt, root):
    if not receipt.is_relative_to(root):
        raise ValueError("image compile receipts must be inside the linked MLIR directory")
    relative = receipt.relative_to(root)
    declaration.attributes.update({
        IMAGE: StringAttr((relative.parent / image.record["device_image"]["path"]).as_posix()),
        RECEIPT: StringAttr(relative.as_posix()),
        RECEIPT_DIGEST: StringAttr(image.compile_sha256),
    })


def link_runtime_calls(module, images, destination, *, design):
    """Replace explicit external MLIR declarations with checked image bindings.

    Each binding maps a symbol to an interface and its compile receipt. The
    declaration's function type must match that interface exactly.
    """
    linked = module.clone()
    linked.verify()
    declarations = {op.sym_name.data: op for op in linked.ops
                    if isinstance(op, FuncOp) and not op.body.blocks}
    root = Path(destination).resolve().parent
    entries = {}  # Equal slices are verified once. Everything about one image is checked for each.
    for symbol, (interface, receipt) in images.items():
        declaration = declarations.get(symbol)
        if declaration is None or any(key in declaration.attributes for key in (IMAGE, RECEIPT, RECEIPT_DIGEST)):
            raise ValueError(f"expected an unbound external declaration for @{symbol}")
        payload = Path(interface).read_bytes()
        if payload not in entries:
            entries[payload] = _verified_entry(payload, design)
        entry, mappings = entries[payload]
        receipt = Path(receipt).resolve()
        image = load_image(receipt, design)
        _check_source(image, payload, entry, mappings)
        if declaration.function_type != entry.function_type:
            raise ValueError(f"image interface type differs from the declaration for @{symbol}")
        _bind_declaration(declaration, image, receipt, root)
    linked.verify()
    Path(destination).write_text(ir.print_custom(linked) + "\n", encoding="utf-8")


def link_image_calls(source, *, design, bind, bind_host=None):
    """Bind compiled host and device declarations in a straight-line MLIR function.

    The adapter validates each image's ABI and returns a synchronous callable
    or an asynchronous binding on the qualified graph queue. If provided,
    bind_host(symbol, signature) binds ordinary external functions to compiled
    host callables with the same ordered argument and result convention.
    """
    source = Path(source).resolve()
    module = ir.parse(source.read_text())
    module.verify()
    entry = ir.entry_function(module)
    if len(entry.body.blocks) != 1:
        raise ValueError("an image graph requires one straight-line entry block")
    declarations = {op.sym_name.data: op for op in module.ops
                    if isinstance(op, FuncOp) and not op.body.blocks}
    invoked = {}
    block = entry.body.block
    inputs = tuple(range(len(block.args)))
    slots = dict(zip(block.args, inputs, strict=True))
    commands = []
    for op in list(block.ops)[:-1]:
        if not isinstance(op, CallOp):
            raise ValueError("an image graph supports calls to external declarations")
        name = op.callee.root_reference.data
        declaration = declarations.get(name)
        if declaration is None:
            raise ValueError(f"missing external image graph declaration @{name}")
        fields = tuple(declaration.attributes.get(key) for key in (IMAGE, RECEIPT, RECEIPT_DIGEST))
        if not any(field is not None for field in fields):
            if bind_host is None:
                raise ValueError(f"missing device image, compile receipt or digest for @{name}")
            target = "host"
        elif all(isinstance(field, StringAttr) for field in fields):
            target = "device"
        else:
            raise ValueError(f"incomplete device image declaration @{name}")
        invoked[name] = declaration, fields
        results = list(range(len(slots), len(slots) + len(op.results)))
        commands.append({"target": target, "operations": [name],
                         "inputs": [slots[val] for val in op.arguments], "outputs": results})
        slots.update(zip(op.results, results, strict=True))
    if not isinstance(block.last_op, ReturnOp):
        raise ValueError("an image graph must end with func.return")
    returns = tuple(slots[val] for val in block.last_op.arguments)
    implementations = {}

    def resolve(region):
        name, = region["operations"]
        if name not in implementations:
            declaration, (binary, receipt, digest) = invoked[name]
            if region["target"] == "host":
                implementation = bind_host(name, declaration.function_type)
                if not callable(implementation):
                    raise ValueError(f"host binder must return a synchronous callable for @{name}")
            else:
                image = load_image(_file(source.parent, receipt.data), design,
                                   binary=_file(source.parent, binary.data), digest=digest.data)
                implementation = bind(image, declaration.function_type)
            implementations[name] = implementation
        return implementations[name]

    graph = link_regions(commands, returns, resolve, inputs=inputs)

    def invoke(arguments, context=None):
        live = graph.run(dict(zip(inputs, arguments, strict=True)), context)
        return tuple(live[slot] for slot in returns)

    return invoke
