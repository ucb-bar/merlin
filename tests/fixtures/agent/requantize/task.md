Implement `requantize` in `kernel.py`.

It converts int32 accumulator values from a matrix multiply into int8 outputs,
as an accelerator's output stage does:

    y = clamp(round_half_to_even(acc * scale) + zero_point, -128, 127)

- `acc` is a list of Python ints in the int32 range.
- `scale` is a positive float.
- `zero_point` is an int in [-128, 127]. It is added after rounding and before clamping.
- Return a new list of ints of the same length.

The `public-check` skill runs a few public examples. Passing them is necessary but
not sufficient: the grader also tests rounding ties, saturation and edge cases.
