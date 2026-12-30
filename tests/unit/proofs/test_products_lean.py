"""The Python rules in ``products.py`` and ``reorder.py`` give the same verdict as the ones proved in Lean."""

import json
import random
import subprocess

import pytest

from merlin.verification import proofs
from merlin.verification.products import Copy, Load, Product, ProductError, Store, Zero, check_product
from merlin.verification.reorder import Footprint, Range, ReorderError, check_reordering, check_rewrite


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    if proofs.installed() is None:
        pytest.skip("Lean is not installed")
    program, path = proofs.program("model"), tmp_path_factory.mktemp("model") / "cases.json"

    def run(rule, cases):
        path.write_text(json.dumps({"cases": cases}))
        return json.loads(subprocess.run([str(program), rule, str(path)], check=True, capture_output=True, text=True).stdout)

    return run


def schedule(rng):
    """A correct product in tiles of ``t``: the next K step's tiles are loaded while the current one is multiplied.

    Sometimes the weights first move to a memory of their own, whose other rows become zero.
    """
    t, (m, k, n) = rng.choice((2, 3)), (rng.randint(1, 6) for _ in range(3))
    epochs, waiting = [], []
    for i in range(0, m, t):
        for j in range(0, n, t):
            rows, cols = min(t, m - i), min(t, n - j)
            for step, first in enumerate(range(0, k, t)):
                depth, half = min(t, k - first), 2 * t * (step % 2)
                loads = [Load(False, i, first, rows, depth, 1, half), Load(True, first, j, depth, cols, 1, half + t)]
                epochs.append([*waiting, *loads])
                waiting = [Product(1, half, 1, half + t, 2, 0, rows, depth, cols, step > 0)]
                if rng.random() < 0.5:
                    epochs += [[Copy(1, half + t, 3, 0, depth, cols), Zero(3, depth, t - depth, t)]]
                    waiting = [waiting[0]._replace(right_space=3, right_row=0)]
            epochs += [waiting, [Store(2, 0, i, j, rows, cols)]]
            waiting = []
    return (m, k, n), epochs


def spoil(epochs, rng):
    epochs = [list(epoch) for epoch in epochs]
    at = rng.choice([i for i, epoch in enumerate(epochs) if epoch])
    epoch, kind = epochs[at], rng.randrange(6)
    i = rng.randrange(len(epoch))
    if kind == 0:
        epoch.pop(i)
    elif kind == 1:
        epoch.insert(i, epoch[i])
    elif kind == 2 and at + 1 < len(epochs):
        epochs[at:at + 2] = [epoch + epochs[at + 1]]
    elif kind == 3 and at + 1 < len(epochs):
        epochs[at], epochs[at + 1] = epochs[at + 1], epochs[at]
    else:
        field = rng.randrange(len(epoch[i]))
        value = epoch[i][field]
        epoch[i] = epoch[i]._replace(**{epoch[i]._fields[field]: not value if type(value) is bool
                                        else max(0, value + rng.choice((-1, 1)))})
    return epochs


def test_the_product_rule_agrees_with_lean(model):
    rng, cases, verdicts = random.Random(20261223), [], []
    for _ in range(2500):
        shape, epochs = schedule(rng)
        for _ in range(rng.choice((0, 1, 1, 2))):
            epochs = spoil(epochs, rng)
        kinds = {Load: 0, Product: 1, Store: 2, Copy: 3, Zero: 4}
        cases.append({"shape": shape, "epochs": [[[kinds[type(op)], *map(int, op)] for op in epoch] for epoch in epochs]})
        try:
            check_product(*shape, epochs)
            verdicts.append(True)
        except ProductError:
            verdicts.append(False)
    assert model("check_product", cases) == verdicts
    assert 600 < sum(verdicts) < 1900  # both answers are exercised


@pytest.mark.parametrize("rule", [check_reordering, check_rewrite])
def test_the_reordering_rules_agree_with_lean(model, rule):
    rng, cases, verdicts, dropped = random.Random(20261224), [], [], 0
    for _ in range(2500):
        ranges = lambda: tuple(Range(rng.choice("ab"), rng.randrange(6), rng.randint(0, 2)) for _ in range(rng.randrange(3)))  # noqa: E731
        touched = [Footprint(ranges(), ranges()) for _ in range(rng.randint(1, 6))]
        before = [rng.randrange(len(touched)) for _ in range(rng.randint(1, 7))]
        after = list(before)
        for _ in range(rng.randrange(3)):
            i = rng.randrange(len(after))
            after.insert(rng.randrange(len(after)), after.pop(i))
        if rng.random() < 0.15:
            after[rng.randrange(len(after))] = rng.randrange(len(touched))
        if rng.random() < (0.1 if rule is check_reordering else 0.5):
            after.pop(rng.randrange(len(after)))

        def command(name):
            spans = lambda rs: [{"place": r.place, "first": r.first, "count": r.count} for r in rs]  # noqa: E731
            return {"text": str(name), "reads": spans(touched[name].reads), "writes": spans(touched[name].writes)}

        cases.append({"before": list(map(command, before)), "after": list(map(command, after))})
        try:
            order = rule([str(c) for c in before], [str(c) for c in after], lambda i: touched[before[i]])
            assert [before[i] for i in order] == after and len(set(order)) == len(order)
            dropped += len(order) < len(before)
            verdicts.append(True)
        except ReorderError:
            verdicts.append(False)
    assert model(rule.__name__, cases) == verdicts
    assert 600 < sum(verdicts) < 2000 and (dropped > 100) == (rule is check_rewrite)
