package acc

class Mesh extends Module {
  val pes = Seq.tabulate(2, 2)((i, j) => Module(new PE))
}

class PE extends Module {
  val io = IO(new PEIO)
  io.out := io.a * io.b
}
