"""Wire the six authored views of a trusted package without a seventh source file."""

from importlib import import_module

from .model import Design, assemble
from .programming import Software, SoftwareTarget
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
        self.software = None
        if declaration is not None:
            if not isinstance(declaration, type) or not issubclass(declaration, Software):
                raise ValueError(f"expected {prefix}Software to inherit Software")
            self.software = declaration(self.config.CONFIG, self.isa.CATALOG)

    def target(self) -> SoftwareTarget:
        if self.software is not None:
            return self.software.target()
        return self.sw.target(self.config.CONFIG, self.isa.CATALOG)

    def command_binding(self) -> dict:
        if self.software is not None:
            return self.software.traffic()
        if hasattr(self.sw, "traffic"):
            return self.sw.traffic(self.config.CONFIG, self.isa.CATALOG)
        return self.sw.command_binding(self.isa)

    def build(self, profile: dict | None = None) -> dict:
        cfg, isa, sw = self.config.CONFIG, self.isa, self.sw
        if isa.ISA != isa.CATALOG.build():
            raise ValueError("ISA differs from its catalog. Declare effects before export")
        if self.software is not None:
            parameters = self.software.configuration_inputs()
        else:
            parameters = sw.configuration_inputs(cfg) if hasattr(sw, "configuration_inputs") else {}
        controllers = getattr(isa, "CONTROLLERS", None)
        if declared := getattr(isa.CATALOG, "controllers", None):
            if controllers is not None:
                raise ValueError("declare controllers only once")
            controllers = declared
        if hasattr(sw, "controllers"):
            if controllers is not None:
                raise ValueError("declare controllers in one view")
            controllers = sw.controllers(isa.ISA)
        record = assemble(
            config=self.config.configuration(cfg, **parameters),
            instructions=isa.ISA, controllers=controllers, xlen=getattr(isa, "XLEN", None),
            stream=getattr(isa, "STREAM", None), state=getattr(isa, "STATE", None),
            numerics=self.nums.numerics(), software=self.target(), application=self.app.application(),
            unresolved=isa.UNRESOLVED,
        )
        if profile is not None:
            if self.software is not None:
                self.software.apply_profile(record, profile)
            elif hasattr(sw, "apply_profile"):
                sw.apply_profile(record, cfg, profile)
            else:
                raise ValueError("design declares no profile selection")
        return record

    def _design(self) -> Design:
        record = self.build()
        return Design(record["sw"], record["nums"], record["isa"], record["app"], {}, record["config"])

    def _aliases(self) -> dict[str, str]:
        if hasattr(self.sw, "COMMAND_ALIASES"):
            return self.sw.COMMAND_ALIASES
        return getattr(self.isa.CATALOG, "aliases", {})

    def check_equations(self) -> None:
        from .isa.command_binding import check_equations

        check_equations(self._design(), self.command_binding(), self._aliases())

    def architecture(self) -> Record:
        from .isa.architecture_report import describe_architecture

        return describe_architecture(self._design(), self.command_binding(), self._aliases())
