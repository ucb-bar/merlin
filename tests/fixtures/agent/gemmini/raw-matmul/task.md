Implement `gemmini_matmul(lhs, rhs)` in `kernel.py`.

It must return exactly what Gemmini's raw signed-i8, i32-output matrix path computes for `lhs` (an m x k list of lists) times `rhs` (a k x n list of lists), for any m, k and n of at least 1 and any operand in the int8 range. The result is an m x n list of lists of Python ints.

The Gemmini design description is in `$DESIGN` (`sw.py`, `nums.py`, `isa.py`, `app.py`). It declares how the reduction is split into panels, the width and overflow behavior of each partial sum, and how panels combine in the accumulator. Follow it exactly; the grader compares results for equality.
