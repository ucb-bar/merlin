"""Place overlapping public results and a short-lived temporary in one static workspace."""
from merlin.runtime.abi import Param
from merlin.runtime.graph import link_regions
from merlin.runtime.static import static_driver

if __name__ == "__main__":
    sizes = {"temporary": 64, "first": 32, "second": 32}
    returns = ("first", "second")
    regions = [dict(target="host", inputs=[], outputs=[slot]) for slot in sizes]
    graph = link_regions(regions, returns, lambda _: None, inputs=[])
    types = {slot: Param(slot, "i8", (size,)) for slot, size in sizes.items()}
    entries = [(f"produce_{slot}", None) for slot in sizes]
    driver = static_driver(graph, inputs=[], returns=returns, types=types, entries=entries, compact_workspace=True)
    print(f"Workspace for the three calls: {driver.workspace_bytes} bytes")
