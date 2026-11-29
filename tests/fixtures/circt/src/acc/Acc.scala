package acc

class Acc extends Module {
  val io = IO(new AccIO)

  val slices = Seq.fill(2)(SyncReadMem(256, Vec(2, UInt(16.W))))
  val rows = Seq.fill(2)(SyncReadMem(128, UInt(32.W)))

  slices.zipWithIndex.foreach { case (m, i) => m.write(io.addr, io.wdata(i), io.mask) }
  rows.zipWithIndex.foreach { case (m, i) => when (io.sel === i.U) { m.write(io.addr, io.wdata(i).asUInt) } }
}
