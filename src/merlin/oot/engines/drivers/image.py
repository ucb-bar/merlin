"""A simulator that runs a device image: the instruction words of a device that fetches them itself.

Role: ``runner``. A job's ``elf`` is the file of instruction words. The host memory of the program is next to it: ``.memory``
before the run and ``.after`` after it. ``run.memory`` is the address where it begins. In ``run.args``, ``{image}``,
``{memory}`` and ``{after}`` are these files, ``{base}`` is the address, ``{bytes}`` the size, and ``{report}`` a JSON file that
the simulator writes. ``run.expect`` lists what the report must say, such as how the program ended.
"""

from __future__ import annotations

import json

from merlin.oot.engines.base import Engine, register


@register
class DeviceImage(Engine):
    driver = "device-image"

    @property
    def base(self) -> int:
        return int(self.option.run["memory"], 0)

    def command(self, tools, elf, *, isa=None):
        return [str(self.binaries(tools)["runner"])]

    def job_command(self, tools, job):
        memory, after, report = job.elf.with_suffix(".memory"), job.elf.with_suffix(".after"), job.dest / "report.json"
        for old in (after, report):
            old.unlink(missing_ok=True)
        places = {"image": job.elf, "memory": memory, "after": after, "base": self.base, "bytes": memory.stat().st_size,
                  "report": report}
        return [*self.command(tools, job.elf), *(str(argument).format(**places) for argument in self.option.run["args"])]

    def result(self, job, log, returncode):
        path = job.dest / "report.json"
        report = json.loads(path.read_text()) if path.is_file() else {}
        wrong = [f"{key} is {report.get(key)}" for key, value in self.option.run["expect"].items() if report.get(key) != value]
        if wrong or returncode:
            return False, None, report.get("error") or f"{self.name} exit {returncode}: {', '.join(wrong) or log[-200:]}"
        return True, report.get("cycles"), "ended as declared"
