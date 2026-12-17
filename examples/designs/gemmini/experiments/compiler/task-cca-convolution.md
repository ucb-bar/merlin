Improve the supplied compiler's direct convolution lowering. Use the assigned development case to check its input window, padding, declared storage, and completion. Keep the rule in the normal compiler path and preserve the input/output ABI and arithmetic.

Both arms can read the same licensed source at `$EXPERT_SOURCES`. If `cca_analyze` is available, inspect the catalog's `convolution` expert for evidence about staging and completion. Identify which effects are observed and which the compiler must establish for the assigned graph.

Compare exact outputs, executed device commands, and estimated cycles on the pinned model. Record when the new lowering applies, when the compiler takes its default route, and how the rule responds when convolution geometry changes.
