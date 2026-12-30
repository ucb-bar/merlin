# RTL lines behind the controller effects

Each rule of the [controller effects](controller-effects.md) comes from the lines below. They refer to Gemmini `6ef699ba` with MxGen `0fe52bc6`, Chipyard 1.14.0 and `MxGemminiRocketConfig` with two vector units. The [simulators page](sims/README.md) says what that commit contains. Extract the facts again for another elaboration.

| Property | RTL source lines |
| --- | --- |
| DMA limit, accumulator type, memory geometry | `ConfigsMx.scala` 83, 96, 145 and `GemminiConfigs.scala` 84–87, 145–151 |
| Mode tagging, switch order, codebook flag | `Controller.scala` 306, 605–610, 1082–1196, 1277, 1807–1854 |
| Scale loads, slot reset and pair traversal | `LoopMatmul.scala` 542–550, 1300–1339, 1584–1715, 1800–1976, 2030–2097 |
| Store dependencies and packed columns | `ReservationStation.scala` 189–198, 336–339, 495–502 and `ExecuteController.scala` 809, 855, 887, 1292–1295 |
| Store beats and scale writes | `StoreController.scala` 85, 107–120, `Scratchpad.scala` 79–105, 538–556 and `MxRequantizer.scala` 498–510, 609–666 |
| Local address and convolution | `LocalAddr.scala` 21–31 and `LoopConv.scala` 891–894, 1251, 1299–1367 |
