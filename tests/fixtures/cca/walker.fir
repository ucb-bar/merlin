FIRRTL version 3.2.0
circuit Walker :
  module Walker :
    input tick : Clock
    input clear : UInt<1>
    input send_valid : UInt<1>
    output send_ready : UInt<1>
    input send_op : UInt<3>
    input send_x : UInt<8>
    input send_y : UInt<8>
    input receive_ready : UInt<1>
    output receive_valid : UInt<1>
    output receive_op : UInt<3>
    output receive_x : UInt<8>
    output receive_y : UInt<8>
    output active : UInt<1>

    reg remaining : UInt<8>, tick
    reg address : UInt<8>, tick
    reg tag : UInt<3>, tick
    node empty = eq(remaining, UInt<8>(0))
    node fire = and(not(empty), receive_ready)
    connect send_ready, empty
    connect active, not(empty)
    connect receive_valid, not(empty)
    connect receive_op, tag
    connect receive_x, address
    connect receive_y, remaining
    when clear :
      connect remaining, UInt<8>(0)
      connect address, UInt<8>(0)
      connect tag, UInt<3>(0)
    else :
      when and(empty, send_valid) :
        connect remaining, send_y
        connect address, send_x
        connect tag, send_op
      else :
        when fire :
          connect remaining, tail(sub(remaining, UInt<8>(1)), 1)
          connect address, tail(add(address, UInt<8>(1)), 1)
