package acc

import ISA._

class Ctrl extends Module {
  val io = IO(new CtrlIO)
  val funct = io.funct
  val is_load = funct === LOAD_CMD
  switch (funct) {
    is (STORE_CMD) { state := s_store }
  }

  val is_loop = funct >= LOOP_FIRST
  val rows = io.rs1(7, 4)
}
