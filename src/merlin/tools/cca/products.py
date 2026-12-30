"""Join declared and decoded products without equating IR ordinals with program counters."""

from merlin.common.digest import canonical_sha256


class Products:
    """Hash the ordered product domain, reaching definitions and physical placements separately."""

    def __init__(self):
        self._rows = {}
        self._loads = {}
        self._sums = {}
        self._examples = []
        self._count = 0

    def load(self, issue):
        # Configuration and synchronization commands may be inserted during emission.
        self._loads[issue] = len(self._loads)

    def product(self, point, extent, lhs, rhs, *, resident, accumulate, storage):
        m, _, n = point
        previous = self._sums[m, n] if accumulate else None
        if point in self._rows:
            raise ValueError("duplicate product coordinates")
        self._sums[m, n] = point
        row = {"domain": [point, extent],
               "dependencies": [self._loads[lhs], self._loads[rhs], bool(resident), previous],
               "placement": storage}
        self._rows[point] = row
        if self._count < 8:
            self._examples.append(row)
        self._count += 1

    def summary(self):
        ordered = sorted(self._rows)
        digests = {k: canonical_sha256([self._rows[p][k] for p in ordered])
                   for k in ("domain", "dependencies", "placement")}
        digests["issue_order"] = canonical_sha256(list(self._rows))
        return {"schema": "merlin.cca_products.v1", "count": self._count, "sha256": digests,
                "examples": self._examples}


def compare(a, b):
    """Compare the same products in issue order. Do not infer equality from missing evidence."""
    if not a or not b or a["schema"] != b["schema"] or not a["count"] or not b["count"]:
        return {"status": "unresolved"}
    same = {k: a["sha256"][k] == b["sha256"][k] for k in ("domain", "dependencies", "placement", "issue_order")}
    if not same["domain"] or a["count"] != b["count"]:
        return {"status": "different_domain"}
    return {"status": "matched" if all(same.values()) else "different", "same": same}
