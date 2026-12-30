# Complete device calls asynchronously

By default a **device call** returns when its results are written. A platform that can run several device images at once may return earlier and complete later. After this page you know what such a platform must provide and how the runtime keeps buffers safe meanwhile.

## What the platform provides

Two things are needed: an `AsyncQueue` built from a qualification of the platform, and a function `bind_image_async` in the adapter of the OOT compiler. The constructor in [ownership.py](../../src/merlin/runtime/ownership.py) shows the callbacks:

```python
def __init__(self, qualification, *, wait, release, abort, device_range=None, host_range=None,
             wait_selected=None):
```

`wait(event, context)` completes all work of one submission and returns outputs the host can read. `release` recycles one device buffer after its producer and every reader are done. `abort` returns true only when all work is quiescent. A platform that forwards results between images on the device adds `device_range` and `host_range`, so that the runtime can compare device and host buffers in one address domain.

Without both parts, [image_binder](../../src/merlin/runtime/device_image.py) binds every image synchronously.

## How the runtime uses the queue

A forwarding adapter first reserves its outputs without touching them. The graph checks that no reservation overlaps an outstanding reader or a live host value, and only then issues the work on exactly those buffers. All results of one submission share one completion event, yet each keeps its own lifetime up to its last reader.

The queue drains at host boundaries, and at return the runtime waits for every result the caller sees. The optional `wait_selected(event, ports, context)` copies only the requested ports to the host but must still complete every device effect, even for an empty request.

## After a failure

When a submission or a wait fails, the queue keeps every buffer locked until the platform confirms that nothing is running. Retry that confirmation with:

```python
queue.recover()
```

Until it succeeds, the queue refuses further use, because a device could still write into a buffer the host would reuse ([graph tests](../../tests/unit/runtime/test_graph.py)).

## Trust

`image_binder` imports adapter code named by `runtime/device-image.json` of the OOT repository and runs it in your process. Use it only with a repository you trust.

Next: [Run one binary on several simulators](run-one-binary-on-several-simulators.md)
