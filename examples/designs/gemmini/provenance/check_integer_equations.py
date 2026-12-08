import random
import sys
from merlin.contracts import evaluate_scalar, load_design
from spec.dsl.semantics.captured_values import CapturedFunction, evaluate
from examples.designs.gemmini.spec import nums


def check(spec):
    design = load_design(spec)
    rng = random.Random(19)
    originals = {"mac": nums.GemminiNumerics.mac, "add": nums.GemminiNumerics.accumulator_add,
                 "readout": nums.GemminiNumerics.full_readout}
    checked = 0
    for name, body in originals.items():
        public = design.numerics["functions"][name]
        captured = CapturedFunction(name, body).record()
        edges = [-(1 << (width - 1)) for _, width, _ in public["arguments"]]
        for iteration in range(260):
            args = edges if iteration == 0 else [(1 << (width - 1)) - 1 for _, width, _ in public["arguments"]] if iteration == 1 else [rng.randrange(-(1 << (width - 1)), 1 << (width - 1)) for _, width, _ in public["arguments"]]
            assert evaluate(captured, *args) == evaluate_scalar(public, *args), (name, args)
            checked += 1
    print(f"{checked} edge and random cases match the original captured hardware arithmetic")


if __name__ == "__main__":
    check(sys.argv[1])
