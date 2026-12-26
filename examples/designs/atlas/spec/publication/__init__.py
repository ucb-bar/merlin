"""Read physical word maps and simulator traces from the external toolchain."""
from merlin.tools.cca.ports import Hooks
from . import image, timeline


def provide():
    return Hooks(bind_image=image.bind, timing=timeline.atlas_timing)
