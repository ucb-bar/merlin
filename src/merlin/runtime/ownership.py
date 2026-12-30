"""Qualified asynchronous device submissions and their graph-owned buffer lifetimes."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

from merlin.common.digest import is_sha256


@dataclass(frozen=True)
class QueueQualification:
    """Evaluator-provided identity and bounds for one execution platform."""

    domain: str
    evidence_sha256: str
    max_in_flight: int
    device_forwarding: bool = False
    stable_host_results: bool = False
    device_visibility: str | None = None

    def __post_init__(self):
        if (not isinstance(self.domain, str) or not self.domain
                or not is_sha256(self.evidence_sha256)
                or type(self.max_in_flight) is not int or self.max_in_flight < 1
                or type(self.device_forwarding) is not bool
                or type(self.stable_host_results) is not bool
                or self.device_forwarding and (
                    not self.stable_host_results or self.device_visibility != "dispatch_complete")
                or not self.device_forwarding and self.device_visibility is not None):
            raise ValueError("invalid asynchronous queue qualification")


@dataclass(frozen=True)
class BufferRange:
    """A runtime-owned half-open byte range in a canonical physical backing."""

    backing: str
    start: int
    end: int

    def __post_init__(self):
        if (not isinstance(self.backing, str) or not self.backing
                or type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end):
            raise ValueError("invalid asynchronous buffer range")

    def overlaps(self, other):
        return self.backing == other.backing and self.start < other.end and other.start < self.end


@dataclass(frozen=True)
class DeviceDependency:
    """A stable device buffer plus its whole-dispatch completion event.

    A consumer must order reads after the event makes device writes visible.
    Individual result ports have storage lifetimes, not separate ready events.
    """

    event: object
    port: int
    buffer: object


@dataclass(frozen=True)
class Submission:
    """An issued operation with a platform completion event."""

    event: object


@dataclass(frozen=True)
class AsyncRegion:
    """Issue against the given queue, honoring submitted device dependencies."""

    queue: "AsyncQueue"
    issue: Callable[..., Submission]
    reserve: Callable[[tuple, object], tuple] | None = None

    def __post_init__(self):
        if not isinstance(self.queue, AsyncQueue) or not callable(self.issue):
            raise ValueError("an asynchronous region requires a qualified queue and issue callback")
        if self.queue.qualification.device_forwarding:
            if not callable(self.reserve):
                raise ValueError("device forwarding requires reserving outputs before issue")
        elif self.reserve is not None:
            raise ValueError("output reservations require qualified device forwarding")


class AsyncQueue:
    """Own a queue through completion, including failure with undrained work.

    wait(event, context) completes all input reads and returns stable,
    host-visible outputs independent of recyclable device buffers.
    An optional wait_selected(event, ports, context) provides that same
    completion guarantee while copying only the requested host-visible
    ports, in order. Even an empty request must complete all device effects.
    release(dependency, context) recycles one owned result after its
    producer and every device reader have completed. Forwarding adapters
    honor every dependency and supply disjoint output allocations. Their
    reserve(args, context) allocates handles without accessing their buffers.
    After the graph checks the reservations, issue(args, handles, context)
    uses exactly those outputs. Non-forwarding issue takes only args and
    context. abort returns True only after all work is quiescent and all
    outstanding work and reservations can be discarded. The platform
    must keep its device resources alive even if the caller drops the queue.

    device_range(handle) returns the canonical physical byte range of a
    device buffer. host_range(value) returns the range of a host value in
    that same address domain, or None for storage that cannot alias it.
    Both callbacks are supplied by the qualified platform. A returned host
    value must stay valid after the device allocation is recycled.
    """

    def __init__(self, qualification, *, wait, release, abort, device_range=None, host_range=None,
                 wait_selected=None):
        if not isinstance(qualification, QueueQualification) or not all(callable(fn) for fn in (wait, release, abort)):
            raise ValueError("an asynchronous queue requires a qualification and wait, release and abort callbacks")
        if qualification.device_forwarding and (not callable(device_range) or not callable(host_range)):
            raise ValueError("device forwarding requires canonical device and host range callbacks")
        if wait_selected is not None and (not qualification.device_forwarding or not callable(wait_selected)):
            raise ValueError("selective host copies require qualified device forwarding")
        self.qualification = qualification
        self.wait, self.release, self.abort = wait, release, abort
        self.device_range, self.host_range = device_range, host_range
        self.wait_selected = wait_selected
        self._lock = Lock()
        self._failed = None

    def recover(self):
        """Retry platform quiescence before unlocking buffers after a failed run."""
        with self._lock:
            self._recover_locked()

    def _recover_locked(self):
        if self._failed is not None:
            if self.abort(self._failed.context) is not True:
                raise RuntimeError("asynchronous queue quiescence has not been established")
            self._failed = None

    def run(self, steps, frame, context):
        with self._lock:
            if self._failed is not None:
                raise RuntimeError("asynchronous queue retains ownership after an earlier failure")
            invocation = _Invocation(self, dict(frame), context)
            try:
                invocation.run(steps)
            except BaseException as error:
                if invocation.in_flight:
                    self._failed = invocation
                    try:
                        self._recover_locked()
                    except BaseException as abort_error:
                        error.add_note(f"asynchronous queue remains quarantined: {abort_error}")
                raise
            frame.clear()
            frame.update(invocation.frame)
            return frame


@dataclass
class _Buffer:
    dependency: DeviceDependency
    physical: BufferRange
    readers: int = 0
    complete: bool = False


@dataclass
class _Flight:
    inputs: tuple
    borrowed: tuple
    host_ranges: tuple = ()
    reservation: tuple = ()
    submission: Submission | None = None
    owned: tuple = ()


@dataclass(frozen=True)
class _Pending:
    flight: _Flight
    index: int


class _Invocation:
    def __init__(self, queue, frame, context):
        self.queue, self.frame, self.context = queue, frame, context
        self.in_flight = deque()

    def run(self, steps):
        for step in steps:
            if isinstance(step.invoke, AsyncRegion):
                if len(self.in_flight) == self.queue.qualification.max_in_flight:
                    self._finish()
                self._issue(step)
            else:
                self._drain()
                values = step.invoke([self.frame[key] for key in step.inputs], self.context)
                self.frame.update(dict(zip(step.outputs, values, strict=True)))
            for slot in step.release:
                del self.frame[slot]
        self._drain()

    def _checked_host_range(self, value):
        if isinstance(value, _Pending):
            return None
        physical = self.queue.host_range(value)
        if physical is not None and not isinstance(physical, BufferRange):
            raise ValueError("the qualified host range callback must return a physical range or None")
        return physical

    def _host_ranges(self, values):
        return tuple(physical for value in values if (physical := self._checked_host_range(value)) is not None)

    def _issue(self, step):
        forwarding = self.queue.qualification.device_forwarding
        if not forwarding and any(isinstance(self.frame[key], _Pending) for key in step.inputs):
            self._drain()
        args = tuple(self.frame[key] for key in step.inputs)
        borrowed = tuple(value.flight.owned[value.index] for value in args if isinstance(value, _Pending))
        for buffer in borrowed:
            buffer.readers += 1
        actual = tuple(value.flight.owned[value.index].dependency if isinstance(value, _Pending) else value
                       for value in args)
        host_ranges = self._host_ranges(args) if forwarding else ()
        flight = _Flight(actual, borrowed, host_ranges)
        # A callback may raise after taking ownership of a reservation or launching.
        prior = tuple(active for active, _ in self.in_flight)
        self.in_flight.append((flight, step.outputs))
        if forwarding:
            flight.reservation = step.invoke.reserve(actual, self.context)
            physical = self._check_reservation(flight, len(step.outputs), prior)
            issued = step.invoke.issue(actual, flight.reservation, self.context)
        else:
            issued = step.invoke.issue(actual, self.context)
        flight.submission = issued
        if not isinstance(issued, Submission) or issued.event is None:
            raise ValueError("asynchronous submission requires a completion event")
        live_events = {id(active.submission.event) for active in prior}
        live_events.update(id(buffer.dependency.event) for active in (*prior, flight) for buffer in active.borrowed)
        if id(issued.event) in live_events:
            raise ValueError("asynchronous submissions cannot share a live event")
        if forwarding:
            flight.owned = tuple(_Buffer(DeviceDependency(issued.event, port, handle), extent)
                                 for port, (handle, extent) in enumerate(zip(flight.reservation, physical, strict=True)))
        self.frame.update((slot, _Pending(flight, port)) for port, slot in enumerate(step.outputs))

    def _check_reservation(self, flight, arity, prior):
        handles = flight.reservation
        if not isinstance(handles, tuple) or len(handles) != arity or any(handle is None for handle in handles):
            raise ValueError("asynchronous reservation has the wrong output arity")
        host = self._host_ranges(self.frame.values())
        retained = tuple(extent for active in (*prior, flight) for extent in active.host_ranges)
        living = (*host, *retained, *self._device_ranges())
        ranges = []
        for handle in handles:
            extent = self.queue.device_range(handle)
            if not isinstance(extent, BufferRange):
                raise ValueError("the qualified device range callback must return a physical range")
            if any(extent.overlaps(other) for other in (*living, *ranges)):
                raise ValueError("asynchronous result overlaps a live device allocation or host owner")
            ranges.append(extent)
        return ranges

    def _device_ranges(self):
        return tuple(buffer.physical for flight, _ in self.in_flight for buffer in (*flight.owned, *flight.borrowed))

    def _finish(self):
        flight, outputs = self.in_flight[0]
        event = flight.submission.event
        if self.queue.wait_selected is None:
            values = dict(zip(outputs, self.queue.wait(event, self.context), strict=True))
        else:
            ports = tuple(port for port, slot in enumerate(outputs) if slot in self.frame)
            selected = self.queue.wait_selected(event, ports, self.context)
            values = dict(zip((outputs[port] for port in ports), selected, strict=True))
        if self.queue.qualification.device_forwarding:
            live_ranges = self._device_ranges()
            if any(host.overlaps(device) for host in self._host_ranges(values.values()) for device in live_ranges):
                raise ValueError("host-visible result overlaps recyclable device storage")
        self.frame.update((slot, value) for slot, value in values.items() if slot in self.frame)
        for buffer in flight.owned:
            buffer.complete = True
            self._release(buffer)
        for buffer in flight.borrowed:
            buffer.readers -= 1
            self._release(buffer)
        self.in_flight.popleft()

    def _release(self, buffer):
        if buffer.complete and buffer.readers == 0:
            self.queue.release(buffer.dependency, self.context)

    def _drain(self):
        while self.in_flight:
            self._finish()
