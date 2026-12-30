"""Natural loops of the control flow a program actually executed.

Nodes are executed instruction addresses; edges are observed transfers with their execution
counts. Calls are replaced by an edge to the return point so each function is analysed on its
own. A back edge goes to a node that dominates its source; its loop is every node that reaches
the source without passing the header. Iterations and entries come from the edge counts.
"""

from __future__ import annotations

from collections import defaultdict


_ROOT = -1


def immediate_dominators(succ: dict[int, set[int]], roots: list[int]) -> dict[int, int]:
    """Cooper, Harvey and Kennedy's iterative algorithm over a virtual root above ``roots``."""
    graph = {_ROOT: set(roots), **succ}
    post, seen, stack = [], {_ROOT}, [(_ROOT, iter(sorted(graph.get(_ROOT, ()))))]
    while stack:
        node, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            post.append(node)
            stack.pop()
        elif nxt not in seen:
            seen.add(nxt)
            stack.append((nxt, iter(sorted(graph.get(nxt, ())))))
    rpo = post[::-1]
    index = {n: i for i, n in enumerate(rpo)}
    pred = defaultdict(list)
    for u in rpo:
        for v in graph.get(u, ()):
            pred[v].append(u)
    idom = {_ROOT: _ROOT}

    def intersect(a, b):
        while a != b:
            while index[a] > index[b]:
                a = idom[a]
            while index[b] > index[a]:
                b = idom[b]
        return a

    changed = True
    while changed:
        changed = False
        for n in rpo[1:]:
            done = [p for p in pred[n] if p in idom]
            new = done[0]
            for p in done[1:]:
                new = intersect(p, new)
            if idom.get(n) != new:
                idom[n], changed = new, True
    return idom


def _dominates(idom: dict[int, int], a: int, b: int) -> bool:
    while b in idom and b != _ROOT:
        if a == b:
            return True
        b = idom[b]
    return False


def natural_loops(edges: dict[tuple[int, int], int], calls: dict[int, tuple[int, int]],
                  entries: dict[int, int]) -> list[dict]:
    """Loops as ``{header, back_edges, body, entries, iterations}``, outermost first.

    ``edges`` maps intra-function transfers to their counts; ``calls`` maps each call site to the
    address execution resumes at after the callee returns and the number of calls; ``entries``
    maps each function entry to the number of times it was entered.
    """
    succ = defaultdict(set)
    nodes = set()
    for (u, v), _ in edges.items():
        succ[u].add(v)
        nodes |= {u, v}
    for site, (resume, _) in calls.items():
        succ[site].add(resume)
        nodes |= {site, resume}
    idom = immediate_dominators(succ, [e for e in entries if e in nodes])
    pred = defaultdict(set)
    for u, vs in succ.items():
        for v in vs:
            pred[v].add(u)

    loops: dict[int, dict] = {}
    for u, vs in succ.items():
        for h in vs:
            if _dominates(idom, h, u):
                body, todo = {h, u}, [u]
                while todo:
                    n = todo.pop()
                    for p in pred[n]:
                        if p not in body:
                            body.add(p)
                            todo.append(p)
                loop = loops.setdefault(h, {"header": h, "back_edges": [], "body": set()})
                loop["back_edges"].append(u)
                loop["body"] |= body
    out = []
    for h, loop in loops.items():
        back = sum(edges.get((u, h), 0) for u in loop["back_edges"])
        enter = sum(c for (u, v), c in edges.items() if v == h and u not in loop["body"])
        enter += sum(n for site, (resume, n) in calls.items() if resume == h and site not in loop["body"])
        enter += entries.get(h, 0)
        out.append({**loop, "back_edges": sorted(loop["back_edges"]), "entries": enter, "iterations": back + enter})
    out.sort(key=lambda lp: (-len(lp["body"]), lp["header"]))
    for i, loop in enumerate(out):
        loop["id"] = i
        parents = [p for p in out[:i] if loop["body"] < p["body"]]
        loop["parent"] = min(parents, key=lambda p: len(p["body"]))["id"] if parents else None
    return out
