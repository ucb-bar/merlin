"""Read compiler manifests and independently recorded functional traces."""
from merlin.tools.cca.ports import Hooks
from . import connected, replay


def bind_connected(lifted, target, root, *, compile_input, compile_timing, compile_inputs, max_events):
    if not (root / "object/compile_manifest.json").is_file() or not (root / "connected.mlir").is_file():
        return None
    if compile_input or compile_timing or compile_inputs:
        raise ValueError("the connected publication supplies its own input and execution records")
    return connected.bind_connected(lifted, target, root, max_events=max_events)


def provide():
    return Hooks(bind_connected=bind_connected, replay_arm=replay.verify_arm)
