"""Static zero-point-zero grids supported by the signed contraction adapter."""

from dataclasses import dataclass

ACTIVATION_OBSERVERS = ("histogram", "minmax")


@dataclass(frozen=True)
class SymmetricQuantization:
    """One scale per activation tensor and one per group of output channels.

    The first observer and grouping are the defaults. A readout group uses
    the bound store width, which can differ between mappings on one device.
    """

    activation_observers: tuple[str, ...]
    weight_groups: tuple[str, ...]
    weight_observer: str = "minmax"

    def __post_init__(self):
        for choices, supported in (
            (self.activation_observers, ACTIVATION_OBSERVERS),
            (self.weight_groups, ("readout", "channel")),
        ):
            if (not isinstance(choices, tuple) or not choices or any(c not in supported for c in choices)
                    or len(set(choices)) != len(choices)):
                raise ValueError(f"expected distinct quantization choices from {supported}")
        if self.weight_observer != "minmax":
            raise ValueError("the static weight observer must be minmax")

    def record(self):
        return dict(
            mode="static", zero_point=0, rounding="half_even",
            activation=dict(grid="signed_twos_complement", granularity="tensor",
                            observers=list(self.activation_observers)),
            weight=dict(grid="symmetric_signed", observer=self.weight_observer, groups=list(self.weight_groups)),
        )

    @classmethod
    def from_record(cls, record):
        """Reject unsupported grids or rounding before emitting a recipe."""
        try:
            policy = cls(tuple(record["activation"]["observers"]), tuple(record["weight"]["groups"]),
                         record["weight"]["observer"])
        except (KeyError, TypeError) as exc:
            raise ValueError("incomplete signed quantization declaration") from exc
        if record != policy.record() or type(record["zero_point"]) is not int:
            raise ValueError("unsupported signed quantization declaration")
        return policy

    def group_widths(self, columns):
        if type(columns) is not int or columns < 1:
            raise ValueError("expected a positive readout group width")
        return tuple(dict.fromkeys(columns if group == "readout" else 1 for group in self.weight_groups))

    @staticmethod
    def bounds(bits, *, weight):
        """The symmetric weight grid omits the unpaired most negative code."""
        half = 1 << (bits - 1)
        return [-half + int(weight), half - 1]
