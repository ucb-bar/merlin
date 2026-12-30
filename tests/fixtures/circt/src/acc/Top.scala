package acc

class Top extends Module {
  val io = IO(new TopIO)

  val queue = Module(new Queue)
  val ctrl = Module(new Ctrl)
  val spad = Module(new Spad)
  val mesh = Module(new Mesh)
  val acc = Module(new Acc)
}
