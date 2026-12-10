package mxgen
import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Top-end counterpart of MxFp8WrapSweep: drive products with true exponent >= 8 (|p| >= 256) through
  * the default add path (normalize -> MxPEOutToRaw -> resize -> MxMulAddRecFN) at the product format
  * gemmini instantiates, (4,4), for the BF16 mesh row (accFormat (8,8), row 15 of accPrecision(16))
  * and an E4 row (accFormat (4,5), rows 0-7). Prints one line per case; expected values come from
  * gemmini's Spike model (software/libgemmini/spike/mx_fp_math.h), see spike_ref.cc. */
class MxFp8TopWrapSweep extends AnyFlatSpec with ChiselScalatestTester with Matchers {
  // (A code, W code, C as BF16 bits, label): E4M3 x E4M3, single mode (mode8), one product on lane 0
  type E4 = (Int, Int, Int, String)
  // (a0, a1, w0, w1, label): E3M2 x E3M2, dual mode (mode4), lanes a0w0, a0w1, a1w0, a1w1
  type E3 = (Int, Int, Int, Int, String)

  def bf(bits: BigInt): Float = java.lang.Float.intBitsToFloat(bits.toInt << 16)

  def sweep(acc: MxFormat, row: String, e4: Seq[E4], e3: Seq[E3]): Unit = {
    val cfg = MxConfig.mxGemmini.copy(productFormat = MxFormat(4, 4), accFormat = acc)
    test(new MxFpMulHarnessBf16Out_NewIO(cfg, lut = false, latency = 0)) { h =>
      val aW = h.io.in_activation.getWidth; val wW = h.io.in_weights.getWidth
      def lanes(n: Int): String = {
        val o = h.io.out_bf16.peek().litValue
        (0 until n).map { i => val b = (o >> (16 * i)) & 0xFFFF; f"lane$i=0x${b.toInt}%04X (${bf(b)}%s)" }.mkString(" ")
      }
      def types(e: Int, s: Int): Unit = {
        h.io.type_a.exp.poke(e.U); h.io.type_a.sig.poke(s.U)
        h.io.type_w.exp.poke(e.U); h.io.type_w.sig.poke(s.U)
      }
      h.io.enable.poke(true.B)
      types(4, 4)
      for ((a, w, c, lab) <- e4) {
        h.io.in_activation.poke(BigInt(a & 0xFF).U(aW.W))
        h.io.in_weights.poke(BigInt(w & 0xFF).U(wW.W))
        h.io.c_raw.poke(c.U(16.W))
        h.clock.step(1)
        println(f"[RTL]   row=$row%-2s $lab%-22s ${lanes(1)}")
      }
      types(3, 3)
      for ((a0, a1, w0, w1, lab) <- e3) {
        h.io.in_activation.poke((BigInt(a0 & 0x3F) | (BigInt(a1 & 0x3F) << (aW / 2))).U(aW.W))
        h.io.in_weights.poke((BigInt(w0 & 0x3F) | (BigInt(w1 & 0x3F) << (wW / 2))).U(wW.W))
        h.io.c_raw.poke(0.U(16.W))
        h.clock.step(1)
        println(f"[RTL]   row=$row%-2s $lab%-22s ${lanes(4)}")
      }
      h.io.enable.poke(false.B)
    }
  }

  behavior of "top-end product sweep at productFormat (4,4)"

  it should "print products at the BF16 row (accFormat (8,8))" in {
    sweep(MxFormat(8, 8), "15",
      Seq((0x38, 0x38, 0x0000, "1 x 1 (control)"),
          (0x57, 0x57, 0x0000, "15 x 15 = 225 (control)"),
          (0x58, 0x58, 0x0000, "16 x 16 = 256"),
          (0x78, 0x38, 0x0000, "256 x 1 = 256"),
          (0x7E, 0x38, 0x0000, "448 x 1 = 448"),
          (0x78, 0x40, 0x0000, "256 x 2 = 512"),
          (0x77, 0x77, 0x0000, "240 x 240 = 57600"),
          (0x78, 0x78, 0x0000, "256 x 256 = 65536"),
          (0x7E, 0x7E, 0x0000, "448 x 448 = 200704"),
          (0xF8, 0x78, 0x0000, "-256 x 256 = -65536"),
          (0x78, 0x78, 0x3F80, "256 x 256 + c=1.0")),
      Seq((0x1C, 0x0C, 0x1C, 0x0C, "E3M2 (16,1)x(16,1)"),
          (0x1D, 0x1F, 0x1C, 0x1F, "E3M2 (20,28)x(16,28)")))
  }

  // E5M2 x E5M2, dual mode, at MxConfig.allAsym (the PE of gemmini's MxAllAsym configs; productFormat (4,4)).
  // Elements are 8-bit codes in the two halves of the 16-bit bus; lanes a0w0, a0w1, a1w0, a1w1.
  def sweepE5M2(acc: MxFormat, row: String, cases: Seq[E3]): Unit = {
    val cfg = MxConfig.allAsym.copy(accFormat = acc)
    test(new MxFpMulHarnessBf16Out_NewIO(cfg, lut = false, latency = 0)) { h =>
      val aW = h.io.in_activation.getWidth; val wW = h.io.in_weights.getWidth
      h.io.enable.poke(true.B)
      h.io.type_a.exp.poke(5.U); h.io.type_a.sig.poke(3.U)
      h.io.type_w.exp.poke(5.U); h.io.type_w.sig.poke(3.U)
      for ((a0, a1, w0, w1, lab) <- cases) {
        h.io.in_activation.poke((BigInt(a0 & 0xFF) | (BigInt(a1 & 0xFF) << (aW / 2))).U(aW.W))
        h.io.in_weights.poke((BigInt(w0 & 0xFF) | (BigInt(w1 & 0xFF) << (wW / 2))).U(wW.W))
        h.io.c_raw.poke(0.U(16.W))
        h.clock.step(1)
        val o = h.io.out_bf16.peek().litValue
        val ls = (0 until 4).map { i => val b = (o >> (16 * i)) & 0xFFFF; f"lane$i=0x${b.toInt}%04X (${bf(b)}%s)" }.mkString(" ")
        println(f"[RTL]   row=$row%-2s $lab%-22s $ls")
      }
      h.io.enable.poke(false.B)
    }
  }
  val e5m2Cases: Seq[E3] = Seq(
    (0x3C, 0x4C, 0x3C, 0x4C, "E5M2 (1,16)x(1,16)"),
    (0x5C, 0x6C, 0x5C, 0x6C, "E5M2 (256,4096)^2"),
    (0x7B, 0x3C, 0x7B, 0x3C, "E5M2 (57344,1)^2"))

  it should "print E5M2 products at the BF16 row (allAsym, accFormat (8,8))" in {
    sweepE5M2(MxFormat(8, 8), "15", e5m2Cases)
  }

  it should "print E5M2 products at an E4 row (allAsym, accFormat (4,5))" in {
    sweepE5M2(MxFormat(4, 5), "0", e5m2Cases)
  }

  it should "print products at an E4 row (accFormat (4,5))" in {
    sweep(MxFormat(4, 5), "0",
      Seq((0x58, 0x58, 0x0000, "16 x 16 = 256"),
          (0x78, 0x78, 0x0000, "256 x 256 = 65536"),
          (0x78, 0x78, 0x3F80, "256 x 256 + c=1.0")),
      Seq())
  }
}
