object Emit extends App {
  val rowW = args(0).toInt
  val banks = 4
  val width = 14
  val blocks = if (rowW == 256) 2 else 1
  val fir = circt.stage.ChiselStage.emitCHIRRTL(new gemmini.SpadRequant(width, width-2, banks, rowW, 2048, blocks))
  java.nio.file.Files.writeString(java.nio.file.Paths.get("SpadRequant"+rowW+".fir"), fir)
}
