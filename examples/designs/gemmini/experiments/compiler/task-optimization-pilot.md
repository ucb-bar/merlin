Improve the supplied functional Gemmini compiler. Focus on reusable rules for direct convolution and shared-weight projections. Start from the placed MLIR, the public workloads, and the baseline grade.

Keep the logical computation, all live results, and the numerical contract. Use shape, layout, access and storage constraints to select a legal schedule for each new input. Compare emitted transfers, compute and completion with the intended schedule. Keep a correct fallback when the fast path cannot apply.

Use the compiler tools available in this run to inspect evidence and develop the rule. Run exact checks before requesting cycle measurements. Record the source pattern, the selection rule, the implemented change, and the paired measurements in your report.
