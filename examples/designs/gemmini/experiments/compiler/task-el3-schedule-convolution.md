Improve direct convolution in the supplied compiler. Use the assigned public
case and preserve the original arithmetic, input tensor and output tensor.
Derive input windows from the IR and check any reused storage against live
reads and target completion. Record the timings and decoded commands for
each attempted schedule.

Use the tools available to inspect the resulting placement, apply a legal
schedule and explain any fallback. Keep the chosen rule in the compiler.
It must work on new IR without a replay choice or a test identifier.
