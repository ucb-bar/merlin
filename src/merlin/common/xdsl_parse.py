"""Serialize xDSL parsing shared by compiler and independent evaluators."""

from threading import RLock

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
