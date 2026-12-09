"""Serialize xDSL parsing shared by compiler and independent evaluators."""

from threading import Lock, RLock

from xdsl.parser import Parser


# Concurrent parsers can fail while constructing linalg regions even with
# separate contexts. Release the lock before any evaluation or subprocess.
IR_LOCK = RLock()


def parse_module(context, text, *, parser=Parser, name="<unknown>"):
    with IR_LOCK:
        return parser(context, text, name).parse_module()


def parse_operation(context, text):
    with IR_LOCK:
        return Parser(context, text).parse_operation()


# The lock serializes the parsers that go through this module. The failure itself comes from xDSL's
# ``ImplicitBuilder``, which a thread also enters outside a parse whenever it constructs a named linalg
# op or an implicit terminator (a layout pass creating ``linalg.transpose``, for example), and those
# constructions take no lock.
#
# xDSL keeps the current builder per thread, but a thread entering its outermost builder replaces the
# process-wide ``Operation.__post_init__`` with a wrapper that inserts each new op into that thread's
# builder, and on exit puts back what it saved. Two threads whose builders overlap chain two wrappers,
# so each op is inserted twice: "Can't add to a block an operation already attached to a block", which
# the parser reports as "Could not build linalg op". Whichever leaves first restores the hook the other
# still needs, so that thread's ops are dropped, and the last one out can leave a wrapper installed
# that breaks every later builder in the process.
#
# Installing the wrapper once, for the whole process, and making the per-entry override hand it back
# unchanged removes the race for every caller, locked or not: the wrapper already looks the builder up
# in the current thread. Checked against xDSL 0.75.0, the pinned version; 0.72.0, 0.79.0 and upstream
# main have the same code.
_INSTALL_LOCK = Lock()


def thread_safe_implicit_builders() -> bool:
    """Make xDSL's implicit builders safe to enter from several threads at once.

    Call it before starting threads that may build xDSL ops (parse, lower, rewrite). Idempotent.
    Returns False, and changes nothing, while some thread is inside an implicit builder: installing
    then would wrap that thread's temporary wrapper. Call again later.
    """
    from xdsl import builder
    from xdsl.ir import Operation

    with _INSTALL_LOCK:
        if getattr(builder, "_merlin_thread_safe", False):
            return True
        if "new_post_init" in getattr(Operation.__post_init__, "__qualname__", ""):
            return False
        builder._override_operation_post_init()  # wraps the original once, for the whole process
        installed = Operation.__post_init__
        builder._override_operation_post_init = lambda: installed  # ImplicitBuilder restores the same wrapper
        builder._merlin_thread_safe = True
        return True
