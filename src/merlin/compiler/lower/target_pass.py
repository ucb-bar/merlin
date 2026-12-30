"""Run a target's own pass, and at the ``commands`` level keep only what Merlin's checkers accept."""

from pathlib import Path


def rewrite(module, text: str, context: dict, design=None, left_out: dict | None = None) -> str:
    """Pass the context to modules that need target facts or compiler knobs, or make the ``steps`` a module asks for."""
    if hasattr(module, "steps"):
        return apply_steps(text, module.steps, design, left_out)
    contextual = getattr(module, "run_with_context", None)
    return module.run(text) if contextual is None else contextual(text, context)


def apply_steps(text: str, steps, design, left_out: dict) -> str:
    """The ``commands`` text after the changes ``steps`` asks for in each routine; ``left_out`` says why one was skipped.

    A change is made only when the routine is proved to issue the same commands (:mod:`merlin.verification.rewrite`).
    """
    from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules
    from merlin.contracts import load_design
    from merlin.compiler.lower.checks import check_same_commands

    design, schedules = load_design(Path(design)), read_schedules(text)
    for symbol, schedule in schedules.items():
        for change, *arguments in steps(schedule):
            try:
                changed = change(schedule, *arguments)
                check_same_commands(schedule, changed, design)
            except ValueError as error:
                left_out.setdefault(symbol, []).append(f"{change.__name__}{(*arguments,)}: {error}")
            else:
                schedule = schedules[symbol] = changed
    return print_schedules(schedules)


def keep_checked(before: str, after: str, design, left_out: dict) -> str:
    """The ``commands`` text ``after``, with each routine the checker refuses put back as it was in ``before``.

    So a pass that fails on one routine costs that routine its speed, not the program. ``left_out`` gets the reasons.
    """
    from xdsl.utils.exceptions import ParseError

    from merlin.compiler.target.common.loops.scf_commands import print_schedules, read_schedules
    from merlin.contracts import load_design
    from merlin.compiler.lower.checks import check_schedules

    if after == before:
        return after
    design = load_design(Path(design))
    try:
        check_schedules(before, after, design)
        return after
    except ValueError as error:
        whole = str(error)
    old = read_schedules(before)
    try:
        new = read_schedules(after)
    except (ParseError, ValueError):
        new = {}
    if new.keys() != old.keys():
        left_out.setdefault("every routine", []).append(whole)
        return before
    for symbol, schedule in new.items():
        try:
            if schedule != old[symbol]:
                check_schedules(*(print_schedules({symbol: s}) for s in (old[symbol], schedule)), design)
        except ValueError as error:
            left_out.setdefault(symbol, []).append(str(error))
            new[symbol] = old[symbol]
    return print_schedules(new)
