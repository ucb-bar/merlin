# Legal dispatch candidates

Merlin offers an **integer** dispatch only after proving that it computes what the program computes. A float matmul or a plain vector operation is offered if its name and data formats match, and [module tests](../../src/merlin/testgen/README.md#which-mappings-did-the-modules-reach) measure how much the device's rounding changes the result. After this page you can read a refusal.

## Exits

A product in a quantized network is followed by a bias, a scaling and a narrowing to INT8. A dispatch can hand back its result at one of three exits. What comes after stays on the host.

```text
packed window × filter → INT32 sum → bias → scale and narrow
                              │        │              │
possible device exits       raw     biased         scaled
```

A later exit saves **host work**. It is legal only when the device rounds and saturates exactly as the program does.

## Read a refusal

`refusals` in the [search record](README.md#read-the-search-record) names every exit that was considered and refused. From the example:

```json
{"root": 55, "exit": "scaled", "mapping": "matmul", "code": "unsupported_consumer",
 "at": 60, "operation": "linalg.generic", "body": ["arith.mulf", "linalg.yield"], "unit": "gemmini"}
```

The `scaled` exit of the product at operation 55 is refused because its consumer, operation 60, is a floating-point multiplication. The `raw` exit remains.

## What is proved

For a bias, ReLU or scaled exit, Merlin proves the range of the **partial sums**, the observable uses and exact rounded saturation. For a retained operand it proves a legal insertion point and sufficient storage. A direct convolution needs a verified image window and an OOT compiler that declares `direct_convolution`. A stack of rows or columns needs shared weights or a shared input, and costs packing on the host, so time the packing too.

A dataflow edge between two dispatches does not keep the value on the device. That needs a proof of storage and completion ([connected groups](../08-compiler-optimizations/optimize-across-dispatches.md)).

## Sites, regions and groups

Read the counts of a record at three levels. A site is one placement decision. A region can absorb several operations at one site, such as a product with its bias and rounding. A group joins several sites in one dispatch and may hold independent products.

A group has at least two products and normally runs where its last product stood. If a reader needs a result sooner, the group may run at its first product ([early insertion](../05-lower-a-program/conversion-of-regions-into-dispatches.md#early-insertion)).

To find lowerings your compiler lacks, compare `source_connections`, the dataflow between single-site regions before your compiler's capabilities are applied, with the refusals coded `backend_capability`.

Next: [Order of the dispatch search](order-of-the-dispatch-search.md)
