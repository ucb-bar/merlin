# Authoring an accelerator in Merlin

Treat the six views as a hardware specification someone else will implement against.
Write down what the device guarantees and where that guarantee comes from. Leave
software tiling, fusion, prefetch, placement and profitability to the compiler author.

## One source for each fact

| File | Owns | Required interface |
| --- | --- | --- |
| config.py | Geometry, parameter domains, selected build, hardware provenance | NameConfig, CONFIG, configuration(cfg) |
| isa_encoding.py | Bit layouts, selectors, reserved fields | NameEncoding |
| isa.py | Instructions, state, legality, effects and known gaps | NameISA, CATALOG, ISA, UNRESOLVED |
| nums.py | Formats, arithmetic equations, order and rounding | numerics() |
| sw.py | Physical storage, resources, mappings, controller expansion, transfers | NameSoftware(Architecture[NameConfig, NameISA]) |
| app.py | Representative programs, observations and numerical acceptance | application() |

Use the same design prefix in the four class names. Merlin assembles these files.
Keep generated code, JSON, caches, tests and helper modules out of spec/. Put simulator
launchers in sims/, kernels and manifests in kernels/, and source pins in provenance/.
Never put a target-specific analyzer or compiler shortcut in shared code. New reusable
primitives belong in merlin.contracts with an independent example and a negative test.

For a cross-design refactor, review each view across all designs together.
Keep ISA behavior and encoding changes coordinated. Then verify the six views
together for each design. Check alternate geometries against the source when
changing a dimension or bit width.

## Writing declarations

- Annotate every function, including nested instruction bodies. Use Value for an
  instruction field, Annotated for a numerical port or a bound operand, and Formula
  for hardware equations. Keep inferred hardware facts distinguishable from measurements.
- Use the ISA's configuration and storage names directly. Declare an alias only when
  the controller and ISA genuinely use different names. On a RoCC command, declare
  the physical spelling with `rtl=` in isa_encoding.py. Keep alias tables out of sw.py.
  Check the actual build before claiming hardware support.
- Keep the mathematical update in nums.py. Put the event that invokes it in isa.py.
  Use sw.py for issue order imposed by hardware, slot reuse, resource limits, visibility
  and completion. A command count alone cannot establish overlap or completion.
- Declare a hardware sequencer in isa.py with its launch, slot count and any state cleared on reuse. Let the family supply setup membership.
  Use issue.controller for waits or finite state transitions and issue.on for other
  issue effects. Never patch exported instructions. Study exclusions belong in the
  experiment under compiler.hardware_control. Keep reserved and disabled forms in the ISA.
- Declare paths with typed engines, for example `(a | b).feeds(c)`. Keep arithmetic
  in nums.py and derive instruction references from the ISA. A path is a possible
  dependency. Declare independent issue separately, with supporting hardware facts.
  Leave the decision to fuse, reorder or overlap work to the experiment agent.
- Keep bus signals, host ABI assumptions and image transport in config.py. Declare
  storage(), compute(), transfers(), execution() and interface() in sw.py. Merlin
  derives target() and traffic(). Avoid command role tables, opcode sorting, manual
  catalog assembly and effect serialization. Leave tool limitations to the inspection report.
  Prefer named ports, ordered shape and pitch pairs, and register storage mappings
  over loops building serialized command records.
- Share loop projections between controller counts and DMA geometry. Use
  `Panel`, `TiledProduct`, `Stencil` or `Raster` when their semantics match.
  For custom sequencers, name setup ports with `port=` at the ISA declaration
  and read them through `self.registers` in a `Sequencer` or `Sequence`.
  Group related equations, counts and effects as a `Stage`. Prefer
  `PanelLoads.fetch` and `PairedTiles.store` when their request semantics match.
  Pass numerical formats directly to the contract exporter. Use `Setup` only
  for a catalog without named ports. Keep format selection and packing rules in
  `nums.py`. Check the count and transfer guards
  separately. Declare port exceptions such as full-row fetches.
  Keep logical elements, physical packing, tile counts and byte units distinct.
- State address units, layout, padding, alignment and live intervals. Require a
  declared bank mapping before making a bank-locality claim. Avoid guessed timing.
- Record unresolved behavior, disabled features and unsupported inputs explicitly.
  Never encode an expert schedule, expected trace or optimization verdict in a spec.
- Use typed arithmetic and geometry declarations for numerical policies and derived
  limits. Keep simulator pins, machine selectors and unresolved assumptions explicit.
  `CIRCT` must use literal arguments so the offline extractor can read it safely.
- Choose target applications in `app.py`. Reuse the shared `Capture` presets for
  unqualified models. Require independent evidence for placement and quality.

## Before integration

Run these commands from the repository root with SPEC set to the design's spec/ directory.

```sh
merlin design lint "$SPEC" --python
merlin design lint "$SPEC" --effects
merlin design inspect "$SPEC" --control --architecture
python -m pytest -q tests/unit/contracts tests/unit/test_no_target_names.py
```

The first lint reads source. The effects pass executes trusted bundled declarations.
For a refactor compare both the exported contract and command binding before and after.
For a new instruction include a legal execution and a rejected case. Keep independent
numerical validation, physical qualification and performance results separate.
See [the design guide](../../docs/design-format.md) for examples.
