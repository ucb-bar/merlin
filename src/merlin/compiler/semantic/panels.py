"""Logical output groups for a contraction with M, N and reduction K."""

from dataclasses import dataclass


def _ceil(count, width):
    return (count + width - 1) // width


@dataclass(frozen=True)
class Panel:
    """One rectangle of live output tiles. Last groups may be smaller."""

    rows: int
    columns: int

    def groups(self, m_tiles, n_tiles):
        for i in range(0, m_tiles, self.rows):
            for j in range(0, n_tiles, self.columns):
                yield range(i, min(m_tiles, i + self.rows)), range(j, min(n_tiles, j + self.columns))

    def sweeps(self, m_tiles, n_tiles):
        return _ceil(n_tiles, self.columns), _ceil(m_tiles, self.rows)


def panel_choices(rows, columns, tile, live_tiles, *, max_lhs_tiles=None):
    """Trade input sweeps for partial sums. One RHS tile can stream across the resident LHS group.

    For equal numbers of passes over both inputs keep the smallest group.
    The order minimizes elements read, before physical packing or transfer costs.
    """
    m, n, k = tile
    if any(type(v) is not int or v <= 0 for v in (rows, columns, m, n, k, live_tiles)):
        raise ValueError("panel dimensions and live tile count must be positive integers")
    if max_lhs_tiles is not None and (type(max_lhs_tiles) is not int or max_lhs_tiles <= 0):
        raise ValueError("no space for an input tile")
    mt, nt = _ceil(rows, m), _ceil(columns, n)
    limit = min(live_tiles, mt, max_lhs_tiles or mt)
    choices = []
    height = 1
    while height <= limit:
        # At fixed RHS sweeps, increasing height cannot improve LHS reuse.
        rhs = _ceil(mt, height)
        lhs = _ceil(nt, min(nt, live_tiles // height))
        panel = Panel(height, _ceil(nt, lhs))
        if not choices or choices[-1][0] < lhs:
            choices.append((lhs, rhs, panel))
        else:
            choices[-1] = (lhs, rhs, panel)
        if rhs == 1:
            break
        height = _ceil(mt, rhs - 1)
    return tuple(p for _, _, p in sorted(choices, key=lambda choice: (
        rows * choice[0] + columns * choice[1], choice[2].rows * choice[2].columns, choice[0]
    )))
