package acc

class Spad extends Module {
  val io = IO(new SpadIO)

  val banks = Seq.fill(2)(SyncReadMem(1024, Vec(8, UInt(8.W))))
}
