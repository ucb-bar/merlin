# Convolution as a matrix product

After this page you can see how a **convolution** is checked against a design that only multiplies matrices.

A convolution is a matrix product over patches. For output position `o` and filter tap `t`, the input coordinate on each spatial axis is `o * stride + t * dilation - padding`, and positions outside the input read zero. One patch per output position gives:

```text
M = batch × product(output spatial dimensions)
K = input channels per group × product(kernel dimensions)
N = output channels per group

(M × K) patches · (K × N) weights → (M × N) results per group
```

A 9 × 9 input with three channels, four 3 × 3 filters, padding one and stride two gives `M=25, K=27, N=4`.

The [window reference](../../src/merlin/testgen/support/windows.py) gathers these patches and evaluates the multiply-accumulate and readout the design declares. It checks indexing and arithmetic, and leaves open how a compiler implements the window.

In `support.json`, `window.signed_dot` is the proof that every panel and the full sum stay in range for all signed byte inputs, and `window_dispatches` is the placement that was found. Floating and block-scaled reductions need their own proofs.

Next: [Generate tests with proofs](generate-tests-with-proofs.md)
