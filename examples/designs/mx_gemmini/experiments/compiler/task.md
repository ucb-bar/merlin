# MX-Gemmini profiled compiler pilot

Implement the xDSL conversions from typed `merlin.placed` calls through the
generated tile and ISA dialects, then emit the RV64 entry implementing the
declared C ABI. Use the mappings, format selectors and ordered numerical
semantics in $DESIGN. Derive instructions from tile SSA and the target mapping.
Share the compiler across captures and parameterize format choices, packing and
scale traffic from the spec.

Preserve output bytes and device configuration and fence before returning.
Expose any scheduling choices as documented passes or policies. The grader
compiles fresh interfaces, checks PyTorch output bytes and measures them on an
explicitly pinned libgemmini hardware profile in timed Spike.
