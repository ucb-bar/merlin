"""Wire the six authored views of a trusted package without a seventh source file."""

from importlib import import_module

from .architecture import Architecture
from .model import Design, assemble
from .programming import SoftwareTarget
from .views import Record


class Assembly:
    """Load siblings only while the snapshot importer is active."""

    def __init__(self, package: str) -> None:
        self.config = import_module(".config", package)
        self.isa = import_module(".isa", package)
        self.sw = import_module(".sw", package)
        self.nums = import_module(".nums", package)
        self.app = import_module(".app", package)

        prefix = type(self.isa.CATALOG).__name__.removesuffix("ISA")
        declaration = getattr(self.sw, prefix + "Software", None)
        if not isinstance(declaration, type) or not issubclass(declaration, Architecture):
            raise ValueError(f"expected {prefix}Software to inherit Architecture")
        self.software = declaration(self.config.CONFIG, self.isa.CATALOG)

    def target(self) -> SoftwareTarget:
        return self.software.target()

    def command_binding(self) -> dict:
        doc = self.software.traffic()
        if "spec" in doc:
            spec = dict(doc["spec"])
            if aliases := self._aliases():
                spec["aliases"] = aliases
            if rtl := getattr(self.config, "CIRCT", None):
                spec["rtl"] = {"name": rtl.name, "top": rtl.top}
            doc = {**doc, "spec": spec}
        return doc

    def build(self, profile: dict | None = None) -> dict:
        cfg, isa = self.config.CONFIG, self.isa
        if isa.ISA != isa.CATALOG.build():
            raise ValueError("ISA differs from its catalog. Declare effects before export")
        record = assemble(
            config=self.config.configuration(cfg),
            instructions=isa.ISA, controllers=getattr(isa.CATALOG, "controllers", None) or None,
            xlen=getattr(isa, "XLEN", None),
            stream=getattr(isa, "STREAM", None), state=getattr(isa, "STATE", None),
            numerics=self.nums.numerics(), software=self.target(), application=self.app.application(),
            unresolved=isa.UNRESOLVED,
        )
        if rtl := getattr(self.config, "CIRCT", None):
            record["rtl"] = (rtl.name, rtl.top)
        if profile is not None:
            self.software.apply_profile(record, profile)
        return record

    def _design(self) -> Design:
        record = self.build()
        return Design(record["sw"], record["nums"], record["isa"], record["app"], {}, record["config"], record.get("rtl"))

    def _aliases(self) -> dict[str, str]:
        return getattr(self.isa.CATALOG, "aliases", {})

    def bound_design(self) -> tuple[Design, Record]:
        """Build both views from the same immutable set of source bytes."""
        return self._design(), self.command_binding()

    def check_equations(self) -> None:
        from .isa.command_binding import check_equations

        check_equations(self._design(), self.command_binding(), self._aliases())

    def architecture(self) -> Record:
        from .isa.architecture_report import describe_architecture

        return describe_architecture(self._design(), self.command_binding(), self._aliases())
