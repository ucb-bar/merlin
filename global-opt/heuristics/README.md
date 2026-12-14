# Heuristics

Cost models and selection rules (tile sizes, loop orders, placement) and the
facts they come from (design description, RTL facts, measurements). Each rule
states its inputs; none may select behavior by model or case name.

Every tunable value is a knob in `knobs.json` (`merlin.oot.knobs`): `name`, `type`
(`int`, `float`, `bool`, `str`), `default`, `facts` (what the value rests on), optional
`values` or `min`/`max`, and the selected `values`. Merlin checks each value against its
domain, hands the resolved values to the driver in `{context}`, and requires the driver
to report them in `compile.json` `knobs`.
