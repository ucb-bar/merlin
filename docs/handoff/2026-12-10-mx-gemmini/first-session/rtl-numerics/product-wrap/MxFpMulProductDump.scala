package mxgen
import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Exhaustive single-product dump at the gemmini product format (4,4), c = 0:
  *   every E4M3 x E4M3 code pair (single mode, lane 0), and every E3M2 x E3M2 pair on lane 0 of the dual
  *   mode (a1 = w1 = 0), for the BF16 row (accFormat (8,8)) and an E4 row (accFormat (4,5)).
  * One line per pair: "[DUMP] <fmt> <row> <a> <w> <lane0 BF16 bits>", compared offline against
  * gemmini's Spike model by spike_compare.cc. */
class MxFpMulProductDump extends AnyFlatSpec with ChiselScalatestTester with Matchers {
  def dump(acc: MxFormat, row: String): Unit = {
    val cfg = MxConfig.mxGemmini.copy(productFormat = MxFormat(4, 4), accFormat = acc)
    // Verilator backend: treadle needs well over 15 minutes for one row of this sweep.
    test(new MxFpMulHarnessBf16Out_NewIO(cfg, lut = false, latency = 0))
      .withAnnotations(Seq(VerilatorBackendAnnotation)) { h =>
      val aW = h.io.in_activation.getWidth; val wW = h.io.in_weights.getWidth
      def types(e: Int, s: Int): Unit = {
        h.io.type_a.exp.poke(e.U); h.io.type_a.sig.poke(s.U)
        h.io.type_w.exp.poke(e.U); h.io.type_w.sig.poke(s.U)
      }
      val sb = new StringBuilder
      def lane0(): Int = (h.io.out_bf16.peek().litValue & 0xFFFF).toInt
      h.io.enable.poke(true.B)
      h.io.c_raw.poke(0.U(16.W))
      types(4, 4)
      for (a <- 0 until 256; w <- 0 until 256) {
        h.io.in_activation.poke(BigInt(a).U(aW.W)); h.io.in_weights.poke(BigInt(w).U(wW.W))
        h.clock.step(1)
        sb.append(f"[DUMP] e4m3 $row $a%02X $w%02X ${lane0()}%04X\n")
      }
      types(3, 3)
      for (a <- 0 until 64; w <- 0 until 64) {
        h.io.in_activation.poke(BigInt(a).U(aW.W)); h.io.in_weights.poke(BigInt(w).U(wW.W))
        h.clock.step(1)
        sb.append(f"[DUMP] e3m2 $row $a%02X $w%02X ${lane0()}%04X\n")
      }
      print(sb)
    }
  }

  behavior of "exhaustive (4,4) product dump"
  it should "dump the BF16 row" in { dump(MxFormat(8, 8), "15") }
  it should "dump an E4 row" in { dump(MxFormat(4, 5), "0") }
}
