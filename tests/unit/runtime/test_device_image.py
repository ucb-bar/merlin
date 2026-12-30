import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.assertions import raises

from merlin.common.digest import sha256_bytes
from merlin.contracts import load_design
from merlin.contracts.dialects.machine import isa_digest
from merlin.runtime import AsyncQueue, AsyncRegion, QueueQualification, Submission
from merlin.runtime import device_image
from merlin.runtime.device_image import emit_image_call, image_binder, link_image_calls, load_image


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def compiled(tmp_path):
    design = load_design(ROOT / "examples/designs/gemmini/spec")
    interface = tmp_path / "interface.mlir"
    interface.write_text(f'''module attributes {{merlin_iface.program = "forward",
        merlin_iface.units = {{gemmini = "{design.sha256}"}}}} {{
      func.func @forward(%x: tensor<1xi8>) -> tensor<1xi8> {{
        func.return %x : tensor<1xi8>
      }}
    }}''')
    output = tmp_path / "compiled"
    output.mkdir()
    code, abi = b"\x01\0\0\0", b'{"entry": "forward"}'
    (output / "program.bin").write_bytes(code)
    (output / "abi.json").write_bytes(abi)
    receipt = output / "compile.json"
    receipt.write_text(json.dumps({
        "schema": "merlin.oot.compile",
        "input_sha256": sha256_bytes(interface.read_bytes()),
        "design_sha256": design.sha256,
        "mapping": "matmul",
        "device_image": {"path": "program.bin", "abi": "abi.json", "sha256": sha256_bytes(code),
                         "abi_sha256": sha256_bytes(abi), "isa_sha256": isa_digest(design)},
    }))
    return design, interface, receipt


def test_relative_image_call_binds_once_and_forwards_live_results(compiled, tmp_path):
    design, interface, receipt = compiled
    linked = tmp_path / "linked.mlir"
    emit_image_call(interface, receipt, linked, design=design)
    text = linked.read_text()
    assert 'merlin_runtime.device_image = "compiled/program.bin"' in text
    assert 'merlin_runtime.compile_receipt = "compiled/compile.json"' in text
    text = text.replace("func.return %1 : tensor<1xi8>",
                        "%2 = func.call @forward_image(%1) : (tensor<1xi8>) -> tensor<1xi8>\n"
                        "    func.return %2 : tensor<1xi8>")
    assert text.count("func.call") == 2
    linked.write_text(text)

    bindings = []

    def bind(image, signature):
        bindings.append(str(signature))
        return lambda args, value: [bytes([args[0][0] + image.code[0] + value])]

    run = link_image_calls(linked, design=design, bind=bind)
    assert run([b"\x05"], 2) == (b"\x0b",)
    assert run([b"\x01"], 0) == (b"\x03",)
    assert bindings == ["(tensor<1xi8>) -> tensor<1xi8>"]


def test_rejects_mismatched_or_changed_image(compiled, tmp_path):
    design, interface, receipt = compiled
    linked = tmp_path / "linked.mlir"
    emit_image_call(interface, receipt, linked, design=design)
    interface.write_text(interface.read_text() + "\n")
    with raises(ValueError, contains="different MLIR interface"):
        emit_image_call(interface, receipt, linked, design=design)
    (receipt.parent / "program.bin").write_bytes(b"changed")
    with raises(ValueError, contains="differs from the compile receipt"):
        link_image_calls(linked, design=design, bind=lambda *_: pytest.fail("bound a changed image"))


def test_link_predeclared_multiple_images_checks_source_and_leaves_host_external(compiled, tmp_path):
    from merlin.compiler.frontend import ir

    design, interface, receipt = compiled
    module = ir.parse("""module {
      func.func private @first(tensor<1xi8>) -> tensor<1xi8>
      func.func private @host(tensor<1xi8>) -> tensor<1xi8>
      func.func private @second(tensor<1xi8>) -> tensor<1xi8>
      func.func @forward(%arg: tensor<1xi8>) -> tensor<1xi8> {
        %a = func.call @first(%arg) : (tensor<1xi8>) -> tensor<1xi8>
        %b = func.call @host(%a) : (tensor<1xi8>) -> tensor<1xi8>
        %c = func.call @second(%b) : (tensor<1xi8>) -> tensor<1xi8>
        return %c : tensor<1xi8>
      }
    }""")
    destination = tmp_path / "linked.mlir"
    bindings = {name: (interface, receipt) for name in ("first", "second")}
    device_image.link_runtime_calls(module, bindings, destination, design=design)
    assert destination.read_text().count('merlin_runtime.device_image = "compiled/program.bin"') == 2
    assert "merlin_runtime" not in ir.print_custom(module)
    with raises(ValueError, contains="unbound external declaration"):
        device_image.link_runtime_calls(module, {"missing": (interface, receipt)}, destination, design=design)
    interface.write_text(interface.read_text() + "\n")
    with raises(ValueError, contains="different MLIR interface"):
        device_image.link_runtime_calls(module, bindings, destination, design=design)


def test_link_verifies_equal_slices_once_and_checks_each_image(compiled, tmp_path, monkeypatch):
    from merlin.compiler.frontend import ir

    design, interface, receipt = compiled
    copy = tmp_path / "copy"
    shutil.copytree(receipt.parent, copy / "compiled")
    images = {"first": (interface, receipt),
              "second": (shutil.copy(interface, copy / "interface.mlir"), copy / "compiled/compile.json")}
    verified, verify = [], device_image._verified_entry
    monkeypatch.setattr(device_image, "_verified_entry",
                        lambda payload, design: verified.append(payload) or verify(payload, design))

    def link(second="tensor<1xi8>"):
        verified.clear()
        module = ir.parse(f"""module {{
          func.func private @first(tensor<1xi8>) -> tensor<1xi8>
          func.func private @second({second}) -> {second}
          func.func @forward(%a: tensor<1xi8>, %b: {second}) -> (tensor<1xi8>, {second}) {{
            %c = func.call @first(%a) : (tensor<1xi8>) -> tensor<1xi8>
            %d = func.call @second(%b) : ({second}) -> {second}
            return %c, %d : tensor<1xi8>, {second}
          }}
        }}""")
        device_image.link_runtime_calls(module, images, tmp_path / "linked.mlir", design=design)
        return (tmp_path / "linked.mlir").read_text()

    text = link()
    assert '"compiled/compile.json"' in text and '"copy/compiled/compile.json"' in text
    assert verified == [interface.read_bytes()]
    with raises(ValueError, contains="interface type differs from the declaration for @second"):
        link(second="tensor<2xi8>")
    abi = copy / "compiled/abi.json"
    abi.write_bytes(abi.read_bytes() + b" ")
    with raises(ValueError, contains="ABI differs from the compile receipt"):
        link()
    abi.write_bytes(abi.read_bytes()[:-1])
    images["second"][0].write_text(interface.read_text() + "\n")
    with raises(ValueError, contains="different MLIR interface"):
        link()
    assert len(verified) == 2


def test_compiled_host_call_waits_for_image_and_preserves_result_order(compiled, tmp_path):
    design, interface, receipt = compiled
    linked = tmp_path / "linked.mlir"
    emit_image_call(interface, receipt, linked, design=design)
    text = linked.read_text()
    text = text.replace("  func.func @forward(", """  func.func private @host(%arg: tensor<1xi8>)
      -> (tensor<1xi8>, tensor<1xi8>)
  func.func @forward(""")
    text = text.replace("func.return %1 : tensor<1xi8>",
                        "%a, %b = func.call @host(%1) : (tensor<1xi8>) -> (tensor<1xi8>, tensor<1xi8>)\n"
                        "    func.return %b : tensor<1xi8>")
    linked.write_text(text)
    calls = []
    queue = AsyncQueue(
        QueueQualification("fixture", "a" * 64, 1),
        wait=lambda event, _: calls.append("wait") or (event,),
        release=lambda *_: None, abort=lambda _: True,
    )

    def bind(image, signature):
        return AsyncRegion(queue, lambda args, _: Submission(args[0] + image.code[:1]))

    def bind_host(symbol, signature):
        assert symbol == "host"
        assert len(signature.inputs) == 1 and len(signature.outputs) == 2
        return lambda args, _: calls.append("host") or (args[0], args[0] + b"host")

    program = link_image_calls(linked, design=design, bind=bind, bind_host=bind_host)
    assert program([b"input"]) == (b"input\x01host",)
    assert calls == ["wait", "host"]

    linked.write_text(text.replace(
        "-> (tensor<1xi8>, tensor<1xi8>)\n  func.func @forward",
        '-> (tensor<1xi8>, tensor<1xi8>) attributes {merlin_runtime.device_image = "unbound.bin"}\n'
        "  func.func @forward", 1))
    with raises(ValueError, contains="incomplete device image declaration @host"):
        link_image_calls(linked, design=design, bind=bind, bind_host=bind_host)


@pytest.mark.parametrize("outlined", [True, False])
def test_declared_mapping_must_match_the_bound_tile(tmp_path, outlined):
    from merlin.compiler.interface.tiles import tile_program

    spec = ROOT / "examples/designs/atlas/spec"
    design = load_design(spec)
    first, other = design.software["mappings"]
    interface, receipt = tmp_path / "input.mlir", tmp_path / "compile.json"
    interface.write_text(tile_program(design, first, outlined=outlined))
    context = {"designs": {design.name: str(spec)}}
    record = device_image.publish_image(tmp_path, interface.read_bytes(), context, design.name,
                                        code=bytes(4), abi={"entry": "forward"},
                                        metadata={"mapping": first, "format": "raw-le32", "word_count": 1})
    for name in (first, other):
        receipt.write_text(json.dumps({**record, "schema": "merlin.oot.compile", "mapping": name}))
        if name == first:
            emit_image_call(interface, receipt, tmp_path / "linked.mlir", design=design)
        else:
            with raises(ValueError, contains="differ from placed mappings"):
                emit_image_call(interface, receipt, tmp_path / "wrong.mlir", design=design)


def test_rejects_replaced_compile_receipt(compiled, tmp_path):
    design, interface, receipt = compiled
    linked = tmp_path / "linked.mlir"
    emit_image_call(interface, receipt, linked, design=design)
    receipt.write_text(receipt.read_text() + "\n")
    with raises(ValueError, contains="differs from the linked MLIR"):
        link_image_calls(linked, design=design, bind=lambda *_: pytest.fail("bound a changed receipt"))


def test_raw_word_format_checks_instruction_count(compiled):
    design, _, receipt = compiled
    record = json.loads(receipt.read_text())
    record["device_image"].update(format="raw-le32", word_count=1)
    receipt.write_text(json.dumps(record))
    assert len(load_image(receipt, design).code) == 4
    record["device_image"]["word_count"] = 2
    receipt.write_text(json.dumps(record))
    with raises(ValueError, contains="word count differs"):
        load_image(receipt, design)


def test_rejects_an_image_path_that_disagrees_with_the_receipt(compiled, tmp_path):
    design, interface, receipt = compiled
    linked = tmp_path / "linked.mlir"
    emit_image_call(interface, receipt, linked, design=design)
    (tmp_path / "other.bin").write_bytes((receipt.parent / "program.bin").read_bytes())
    linked.write_text(linked.read_text().replace("compiled/program.bin", "other.bin"))
    with raises(ValueError, contains="differs from the path in the compile receipt"):
        link_image_calls(linked, design=design, bind=lambda *_: pytest.fail("bound a different image path"))


def test_image_binder_requires_explicit_async_and_falls_back_for_unsupported_images(compiled, tmp_path, monkeypatch):
    design, interface, receipt = compiled
    linked = tmp_path / "linked.mlir"
    emit_image_call(interface, receipt, linked, design=design)
    trace = []
    queue = AsyncQueue(QueueQualification("fixture", "a" * 64, 1),
                       wait=lambda event, _: (event,), release=lambda *_: None, abort=lambda _: True)

    def sync(image, signature, **_):
        trace.append(("bind-sync", str(signature)))
        return lambda args, _: (args[0] + image.code[:1],)

    def async_bind(image, signature, *, queue, enabled, **_):
        trace.append(("bind-async", str(signature)))
        if enabled:
            return AsyncRegion(queue, lambda args, _: Submission(args[0] + image.code[:1]))

    adapter = SimpleNamespace(bind_image=sync)
    monkeypatch.setattr(device_image, "image_adapter", lambda *_: adapter)
    bind = image_binder("unused", design=design, async_queue=queue)
    assert link_image_calls(linked, design=design, bind=bind)([b"input"]) == (b"input\x01",)

    adapter.bind_image_async = async_bind
    for opted_in, enabled in ((False, False), (True, False), (True, True)):
        trace.clear()
        bind = image_binder("unused", design=design, async_queue=queue if opted_in else None, enabled=enabled)
        assert link_image_calls(linked, design=design, bind=bind)([b"input"]) == (b"input\x01",)
        expected = (["bind-async"] if opted_in else []) + ([] if enabled else ["bind-sync"])
        assert [kind for kind, _ in trace] == expected

    other = AsyncQueue(queue.qualification, wait=queue.wait, release=queue.release, abort=queue.abort)
    adapter.bind_image_async = lambda *_args, **_opts: AsyncRegion(other, lambda *_: None)
    bind = image_binder("unused", design=design, async_queue=queue)
    with raises(ValueError, contains="different queue"):
        link_image_calls(linked, design=design, bind=bind)


def test_program_artifact_preserves_image_and_abi(compiled, tmp_path):
    from merlin.oot.artifacts import export

    design, interface, receipt = compiled
    record = json.loads(receipt.read_bytes())
    record.update(stages=[], passes=[])
    record["device_image"].update(format="raw-le32", word_count=1)
    receipt.write_text(json.dumps(record))
    out = tmp_path / "published"
    export(out, build=receipt.parent, design=design, placed=interface)
    emission = out / "11-emission"
    assert json.loads((emission / "program.json").read_bytes())["execution"] == "device"
    for name in ("program.bin", "abi.json"):
        assert (emission / name).read_bytes() == (receipt.parent / name).read_bytes()
    (receipt.parent / "program.bin").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="differs"):
        export(tmp_path / "wrong", build=receipt.parent, design=design)
