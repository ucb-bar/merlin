# Fusion

Which operations a dispatch absorbs is not decided here. Merlin decides what is legal
(from the design description) and `../plan.json` chooses among the legal alternatives
(`placement`: `prefer`, per-site `sites`, `shared_operands`). The manifest's `accepts`
lists the dispatch forms this compiler lowers (`dispatch`, `dispatch_bias_relu_scale`,
...); Merlin refuses to hand it any other form.

On prepared input, read the dispatch_search member of MERLIN_DISPATCH_CANDIDATES.
It lists local exact covers, representative comparison classes, SSA boundaries, and
readout refusals. Recheck discovery after changing the input. For interface input,
merlin lower --auto-dispatch writes dispatch-search.json and a replayable selected-plan.json.
Use --dispatch-runner to measure alternative placements on a whole program.

This directory documents how the compiler lowers each accepted form: where the bias is
preloaded, how the `relu` and `scale` epilogue map onto the unit's output path, and what
it does with `resident` operands. Nothing here may depend on a model, case or test name.
