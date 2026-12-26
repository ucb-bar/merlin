"""Review obligations from the installed transformation catalog. No prediction of speedup."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Literal

from merlin import library


def _get(record, path):
    for key in path.split("."):
        if not isinstance(record, dict) or key not in record:
            return None
        record = record[key]
    return record


@dataclass(frozen=True)
class Observation:
    metric: str
    direction: Literal["increase", "decrease"]
    preserve: tuple[str, ...] = ()
    costs: tuple[str, ...] = ()
    tradeoff: str = "cost_increase"

    def __post_init__(self):
        if not self.metric or self.direction not in ("increase", "decrease"):
            raise ValueError("a comparison needs a metric and its direction")
        for field in ("preserve", "costs"):
            paths = getattr(self, field)
            if not isinstance(paths, (tuple, list)) or any(not isinstance(k, str) or not k for k in paths):
                raise ValueError("expected a list of metric paths")
            object.__setattr__(self, field, tuple(paths))

    def compare(self, before, after):
        pairs = {k: (_get(before, k), _get(after, k)) for k in (self.metric, *self.preserve, *self.costs)}
        if any(pairs[k][0] != pairs[k][1] for k in self.preserve):
            return "coverage_changed"
        if any(None in pair for pair in pairs.values()):
            return "unestablished"
        if any(type(v) is not int for k in (self.metric, *self.costs) for v in pairs[k]):
            return "unestablished"
        x, y = pairs[self.metric]
        if (y <= x if self.direction == "increase" else y >= x):
            return "not_observed"
        if any(pairs[k][1] > pairs[k][0] for k in self.costs):
            return self.tradeoff
        return "observed"


@dataclass(frozen=True)
class Contract:
    precondition: str
    storage: str
    expected_effect: str
    possible_cost: str
    observation: Observation | None = None

    @classmethod
    def parse(cls, entry):
        fields = dict(entry["contract"])
        if rule := fields.pop("observation", None):
            fields["observation"] = Observation(**rule)
        result = cls(**fields)
        for item in (result.precondition, result.storage, result.expected_effect, result.possible_cost,
                     entry["checker"], entry["test"]):
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"incomplete contract for {entry['id']}")
        return result


def contract(entry):
    return {
        "id": entry["id"], **asdict(Contract.parse(entry)),
        "checker": entry["checker"], "test": entry["test"],
        **{k: entry.get(k, []) for k in ("requires", "any", "needs")},
        "probe": entry.get("cca", {}).get("probe"), "admission": "unchecked",
    }


def catalog():
    return {key: contract(entry) for key, entry in library.catalog().items()}


@lru_cache(maxsize=1)
def _index():
    rules = {}
    for entry in library.catalog().values():
        if rule := Contract.parse(entry).observation:
            key = entry["cca"]["probe"]
            if rules.setdefault(key, rule) != rule:
                raise ValueError(f"ambiguous observation for {key}")
    return rules


def observation(probe):
    return _index().get(probe)
