import pytest

from tests.assertions import raises

from merlin.runtime import assemble_regions, link_calls, link_regions


def op(key, target, reads, writes, *, intrinsic=False):
    return {"key": key, "target": target, "reads": reads, "writes": writes, "intrinsic": intrinsic}


def test_assembly_live_values_and_effects():
    commands = [op("a", "host", ["x", "x"], ["a"]), op("b", "host", ["a"], ["b"]),
                op("d", "device", ["b"], ["p", "unused"]), op("effect", "device", ["p"], []),
                op("end", "host", ["p", "x"], ["y"])]
    regions = assemble_regions(commands, ["x", "b", "y"], inputs=["x"])
    assert regions == [
        {"target": "host", "operations": ["a", "b"], "inputs": ["x"], "outputs": ["b"]},
        {"target": "device", "operations": ["d"], "inputs": ["b"], "outputs": ["p"]},
        {"target": "device", "operations": ["effect"], "inputs": ["p"], "outputs": []},
        {"target": "host", "operations": ["end"], "inputs": ["p", "x"], "outputs": ["y"]},
    ]

    def bind(region):
        def run(args, trace):
            trace.append(region["operations"][0])
            return [sum(args)] if region["outputs"] else []
        return run

    linked = link_regions(regions, ["x", "b", "y"], bind, inputs=["x"])
    for x in (2, 7):
        trace = []
        assert linked.run({"x": x}, trace) == {"x": x, "b": x, "y": 2*x}
        assert trace == ["a", "d", "effect", "end"]


def test_bad_program_refused_before_invocation():
    calls = [("one", ["in"], ["a"], None), ("two", ["typo"], ["b"], None)]
    with raises(ValueError, contains="undefined"):
        link_calls(calls, inputs=["in"], returns=["b"])
    with raises(ValueError, contains="overwrites"):
        link_calls([("one", ["in"], ["in"], None)], inputs=["in"], returns=["in"])
    with raises(ValueError, contains="multiple definitions"):
        link_calls([("one", [], ["a", "a"], None)], inputs=[], returns=["a"])
    with raises(ValueError, contains="undefined graph returns"):
        link_calls([], inputs=["x"], returns=["missing"])


def test_live_state_is_passed_between_compiled_calls():
    def phase(args, _context):
        state, delta = args
        return (state + delta, delta)

    steps = [("first", ["initial", "delta"], ["s1", "d1"], phase),
             ("second", ["s1", "d1"], ["s2", "d2"], phase)]
    program = link_calls(steps, inputs=["initial", "delta"], returns=["s1", "s2"])
    assert program.run({"initial": 10, "delta": 3}, None) == {"s1": 13, "s2": 16}
    with raises(ValueError, contains="missing graph inputs"):
        program.run({"initial": 10}, None)


def test_wrong_region_result_arity_does_not_publish_partial_outputs():
    program = link_calls([("pair", ["x"], ["a", "b"], lambda *_: [5])], inputs=["x"], returns=["a", "b"])
    frame = {"x": 1}
    with pytest.raises(ValueError):
        program.run(frame, None)
    assert frame == {"x": 1}


@pytest.mark.parametrize("selective", [False, True])
def test_qualified_device_reader_retains_each_forwarded_result_until_completion(selective):
    from merlin.runtime import AsyncQueue, AsyncRegion, BufferRange, DeviceDependency, QueueQualification, Submission

    trace = []
    held = {}

    def wait(event, _):
        trace.append(("wait", event))
        return held[event]

    def wait_selected(event, ports, _):
        trace.append(("wait", event, ports))
        return [held[event][port] for port in ports]

    queue = AsyncQueue(QueueQualification("qualified-fixture", "e" * 64, 2, device_forwarding=True,
                                          stable_host_results=True, device_visibility="dispatch_complete"),
                       wait=wait, release=lambda port, _: trace.append(("release", port.event, port.port)),
                       abort=lambda _: True, host_range=lambda _: None,
                       device_range=lambda handle: BufferRange(handle, 0, 16),
                       wait_selected=wait_selected if selective else None)

    def producer(args, buffers, _):
        trace.append("producer")
        assert buffers == ("result-a", "result-b")
        held["first"] = (args[0] + 1, args[0] + 2)
        return Submission("first")

    def consumer(args, buffers, _):
        trace.append("consumer")
        assert args == (DeviceDependency("first", 0, "result-a"),)
        assert buffers == ("result-c",)
        held["second"] = (held["first"][0] * 3,)
        return Submission("second")

    def host(args, _):
        trace.append(("host", tuple(args)))
        return [sum(args)]

    bindings = iter((AsyncRegion(queue, producer, lambda *_: ("result-a", "result-b")),
                     AsyncRegion(queue, consumer, lambda *_: ("result-c",)), host))
    program = link_regions([
        {"target": "device", "inputs": ["x"], "outputs": ["a", "b"]},
        {"target": "device", "inputs": ["a"], "outputs": ["c"]},
        {"target": "host", "inputs": ["b", "c"], "outputs": ["d"]},
    ], ["b", "d"], lambda row: next(bindings), inputs=["x"])
    assert program.run({"x": 2}, None) == {"b": 4, "d": 13}
    first = ("wait", "first", (1,)) if selective else ("wait", "first")
    second = ("wait", "second", (0,)) if selective else ("wait", "second")
    assert trace == ["producer", "consumer", first, ("release", "first", 1),
                     second, ("release", "second", 0), ("release", "first", 0),
                     ("host", (4, 9))]


def test_selective_wait_still_completes_a_submission_with_no_host_results():
    from merlin.runtime import AsyncQueue, AsyncRegion, BufferRange, QueueQualification, Submission

    calls = []
    queue = AsyncQueue(
        QueueQualification("qualified-fixture", "e" * 64, 1, device_forwarding=True,
                           stable_host_results=True, device_visibility="dispatch_complete"),
        wait=lambda *_: pytest.fail("the selective wait must complete the submission"),
        wait_selected=lambda event, ports, _: calls.append((event, ports)) or (),
        release=lambda _, __: calls.append("release"), abort=lambda _: True,
        device_range=lambda _: BufferRange("device", 0, 16), host_range=lambda _: None,
    )
    region = AsyncRegion(queue, lambda *_: Submission("event"), lambda *_: ("unused",))
    program = link_regions([{"target": "device", "inputs": ["x"], "outputs": ["dead"]}],
                           ["x"], lambda _: region, inputs=["x"])
    assert program.run({"x": 7}, None) == {"x": 7}
    assert calls == [("event", ()), "release"]


def test_depth_and_visibility_boundaries_keep_submissions_ordered():
    from merlin.runtime import AsyncQueue, AsyncRegion, QueueQualification, Submission

    trace = []
    queue = AsyncQueue(QueueQualification("test-device", "e" * 64, 2),
                       wait=lambda event, _: trace.append(f"wait {event}") or [len(event)],
                       release=lambda *_: pytest.fail("no forwarded storage"), abort=lambda _: True)

    def bind(row):
        name = row["outputs"][0]

        def issue(args, _):
            trace.append(f"issue {name} {args}")
            return Submission(name)

        return AsyncRegion(queue, issue)

    program = link_regions([
        {"target": "device", "inputs": ["x"], "outputs": ["aa"]},
        {"target": "device", "inputs": ["x"], "outputs": ["bb"]},
        {"target": "device", "inputs": ["x"], "outputs": ["cc"]},
        {"target": "device", "inputs": ["cc"], "outputs": ["dd"]},
    ], ["dd"], bind, inputs=["x"])
    assert program.run({"x": 9}, None) == {"dd": 2}
    assert trace == ["issue aa (9,)", "issue bb (9,)", "wait aa", "issue cc (9,)",
                     "wait bb", "wait cc", "issue dd (2,)", "wait dd"]


def test_failed_issue_retains_operands_until_queue_quiesces():
    import gc
    import weakref

    from merlin.runtime import AsyncQueue, AsyncRegion, QueueQualification, Submission

    class Operand:
        pass

    quiescent = False
    borrowed = None
    trace = []
    queue = AsyncQueue(QueueQualification("test-device", "e" * 64, 2),
                       wait=lambda *_: pytest.fail("work did not finish"),
                       release=lambda *_: pytest.fail("work still owns storage"),
                       abort=lambda context: trace.append(context) or quiescent)

    def launch(args, context):
        nonlocal borrowed
        borrowed = weakref.ref(args[0])
        if context == "first":
            raise RuntimeError("launch failed after issuing")
        return Submission(context)

    program = link_regions([{"target": "device", "inputs": ["x"], "outputs": []}], [],
                           lambda _: AsyncRegion(queue, launch), inputs=["x"])
    frame = {"x": Operand()}
    with raises(RuntimeError, contains="launch failed after issuing"):
        program.run(frame, "first")
    assert "x" in frame
    del frame
    gc.collect()
    assert borrowed() is not None
    with raises(RuntimeError, contains="retains ownership"):
        program.run({"x": Operand()}, "blocked")
    with raises(RuntimeError, contains="quiescence has not been established"):
        queue.recover()
    quiescent = True
    queue.recover()
    gc.collect()
    assert borrowed() is None
    assert trace == ["first"] * 3



def test_cannot_reuse_a_completed_producer_allocation_while_its_reader_is_in_flight():
    from merlin.runtime import AsyncQueue, AsyncRegion, BufferRange, QueueQualification, Submission

    trace = []
    first_buffer, second_buffer, aliases_first = object(), object(), object()
    addresses = {
        first_buffer: BufferRange("memory", 0, 16), second_buffer: BufferRange("memory", 16, 32),
        aliases_first: BufferRange("memory", 8, 16),
    }
    queue = AsyncQueue(QueueQualification("test-device", "a" * 64, 2, device_forwarding=True,
                                          stable_host_results=True, device_visibility="dispatch_complete"),
                       wait=lambda event, _: trace.append(("wait", event)) or [4],
                       release=lambda port, _: trace.append(("release", port.event)),
                       abort=lambda _: trace.append("abort") or True,
                       device_range=addresses.__getitem__, host_range=lambda _: None)
    callbacks = iter([
        AsyncRegion(queue, lambda *_: Submission("first"), lambda *_: (first_buffer,)),
        AsyncRegion(queue, lambda *_: Submission("reader"), lambda *_: (second_buffer,)),
        AsyncRegion(queue, lambda *_: pytest.fail("alias launched"), lambda *_: (aliases_first,)),
    ])
    graph = link_regions([
        {"target": "device", "inputs": ["x"], "outputs": ["first"]},
        {"target": "device", "inputs": ["first"], "outputs": ["reader"]},
        {"target": "device", "inputs": ["x"], "outputs": ["overwrite"]},
    ], ["reader", "overwrite"], lambda _: next(callbacks), inputs=["x"])
    frame = {"x": 3}
    with raises(ValueError, contains="overlaps a live device allocation"):
        graph.run(frame, None)
    assert trace == [("wait", "first"), "abort"]
    assert frame == {"x": 3}



@pytest.mark.parametrize("alias", ["input", "published"])
def test_reservation_and_host_visibility_refuse_same_backing_overlap(alias):
    from merlin.runtime import AsyncQueue, AsyncRegion, BufferRange, QueueQualification, Submission

    trace = []
    device, input_value, result_value = object(), object(), object()
    extent = BufferRange("memory", 0, 16)
    physical = {input_value if alias == "input" else result_value: BufferRange("memory", 4, 8)}
    queue = AsyncQueue(QueueQualification("fixture", "a" * 64, 1, device_forwarding=True,
                                          stable_host_results=True, device_visibility="dispatch_complete"),
                       wait=lambda *_: trace.append("wait") or [result_value],
                       release=lambda *_: pytest.fail("aliased storage released"),
                       abort=lambda _: trace.append("abort") or True,
                       device_range=lambda _: extent, host_range=physical.get)
    binding = AsyncRegion(queue, lambda *_: trace.append("issue") or Submission(object()), lambda *_: (device,))
    graph = link_regions([{"target": "device", "inputs": ["input"], "outputs": ["result"]}],
                         ["result"], lambda _: binding, inputs=["input"])
    frame = {"input": input_value}
    with raises(ValueError, contains="overlaps"):
        graph.run(frame, None)
    assert trace == (["abort"] if alias == "input" else ["issue", "wait", "abort"])
    assert frame == {"input": input_value}



def test_forwarding_requires_qualified_visibility_stable_hosts_and_reservation():
    from merlin.runtime import AsyncQueue, AsyncRegion, QueueQualification

    with raises(ValueError, contains="invalid asynchronous queue qualification"):
        QueueQualification("fixture", "a" * 64, 2, device_forwarding=True, stable_host_results=True)
    with raises(ValueError, contains="invalid asynchronous queue qualification"):
        QueueQualification("fixture", "a" * 64, 2, device_forwarding=True, device_visibility="dispatch_complete")
    with raises(ValueError, contains="invalid asynchronous queue qualification"):
        QueueQualification("fixture", "a" * 64, 2, device_forwarding=True, stable_host_results=True,
                           device_visibility="per_port")
    qualification = QueueQualification("fixture", "a" * 64, 2, device_forwarding=True, stable_host_results=True,
                                       device_visibility="dispatch_complete")
    callbacks = {"wait": lambda *_: None, "release": lambda *_: None, "abort": lambda *_: True}
    with raises(ValueError, contains="canonical device and host range callbacks"):
        AsyncQueue(qualification, **callbacks)
    queue = AsyncQueue(qualification, device_range=lambda _: None, host_range=lambda _: None, **callbacks)
    with raises(ValueError, contains="reserving outputs before issue"):
        AsyncRegion(queue, lambda *_: None)
