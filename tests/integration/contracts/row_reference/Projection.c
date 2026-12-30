// Exercise all K groups and column chunks using the upstream test issuer.
#include "include/mx_native.h"
#define ROWS 32
#define INNER 2048
#define COLS 2048
extern uint8_t xcodes[], weights[], xscale[], wscale[];
extern uint16_t gold[];
static uint16_t result[ROWS * COLS] __attribute__((aligned(64)));
static uint8_t blocked[ROWS * INNER] __attribute__((aligned(64)));
int main(void) {
  const int width = mxn_pick_nc(ROWS, COLS);
  const int step = STEP ? STEP : mxn_pick_kt(ROWS, INNER, width);
  if (STEP)
    for (int t = 0; t < INNER; t += step)
      for (int row = 0; row < ROWS; row++)
        for (int k = 0; k < step; k++)
          blocked[t * ROWS + row * step + k] = xcodes[row * INNER + t + k];
  if (BAD)
    wscale[63 * COLS + COLS - 1]++;
  for (int i = 0; i < ROWS * COLS; i++)
    result[i] = ~gold[i];
  gemmini_flush(0);
  gemmini_fence();
  int err = mxn_matmul_core(STEP ? blocked : xcodes, INNER, weights, COLS,
                            result, COLS, xscale, ROWS, wscale, COLS, ROWS,
                            INNER, COLS, 0, 0, STEP);
  gemmini_fence();
  int wrong = 0, foreign = 0;
  for (int i = 0; i < ROWS * COLS; i++) {
    if (result[i] != gold[i]) {
      if (wrong < 32)
        printf("first %d %d actual=%x gold=%x\n", i / COLS, i % COLS,
               (unsigned)result[i], (unsigned)gold[i]);
      wrong++;
      if (i % COLS != COLS - 1)
        foreign++;
    }
  }
  printf("FULL step=%d nc=%d loops=%d bad=%d err=%d compared=%d mismatch=%d "
         "outside=%d\n",
         step, width, mxn_loops, BAD, err, ROWS * COLS, wrong, foreign);
  return err || wrong;
}
