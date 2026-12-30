from merlin.tools.cca.loops import natural_loops


def test_nested_loops_with_exact_counts():
    # 0 -> 1 (outer header) -> 2 (inner header) -> 3 -> back to 2 (x3 per entry), 3 -> 4 -> back to 1 (x2), 4 -> 5
    edges = {(0, 1): 1, (1, 2): 3, (2, 3): 9, (3, 2): 6, (3, 4): 3, (4, 1): 2, (4, 5): 1}
    loops = natural_loops(edges, {}, {0: 1})
    outer, inner = loops
    assert (outer["header"], outer["entries"], outer["iterations"]) == (1, 1, 3)
    assert (inner["header"], inner["entries"], inner["iterations"], inner["parent"]) == (2, 3, 9, 0)


def test_a_backward_jump_that_does_not_close_a_cycle_is_not_a_loop():
    # 0 -> 5, 5 -> 2 (backward in address), 2 -> 6: no node dominates its predecessor through a cycle
    assert natural_loops({(0, 5): 1, (5, 2): 1, (2, 6): 1}, {}, {0: 1}) == []


def test_calls_do_not_join_caller_and_callee_loops():
    # the entry 0 heads a loop that runs 4 times and calls 10 at 1 each time; the callee is its own function
    edges = {(0, 1): 4, (1, 0): 3, (10, 11): 4}
    loops = natural_loops(edges, {1: (2, 4)}, {0: 1, 10: 4})
    assert [(lp["header"], lp["iterations"]) for lp in loops] == [(0, 4)]
