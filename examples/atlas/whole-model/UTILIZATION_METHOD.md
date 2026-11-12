# Atlas utilization measurement contract

This is the reporting contract for compiler tuning. Report MAC utilization
for MXU0 and MXU1, operation-class throughput for VPU, engine activity,
overlap, memory traffic, and latency. Every percentage names its denominator
and scope. Current measured examples and evidence are in
[the utilization ledger](UTILIZATION_LEDGER_2026-11-11.md).

## 1. Common interval and provenance

Let T be target cycles in a compiler-instrumented DBG1 region. Use the same
start/end window for every unit and DMA measurement. Bound the window around
the declared workload and completion of its outstanding operations. Record
C01, source graph/quantization hashes, compiler/pass options, binary, tensor
shapes, memory mode, output oracle, and clock metadata. A short producer,
full projection, connected layer tile and action chunk are different scopes.

For current physical U250 histograms the raw C00 interval includes one
measured idle tail cycle: subtract it from bin0 and the interval, then require
sum(bins) = DBG1. Preserve both raw and corrected values. This correction is
specific to the validated current observer convention, not a general rule
for future counter implementations.

Keep target cycles separate from FPGA host cycles and wall time. Throughput
in MAC/s needs a declared target clock; conversion to silicon seconds needs
the actual silicon frequency. End-to-end time includes required staging,
weight transfers, program changes and launches. Sum cycles across phases;
never take an unweighted average of their utilization percentages.

## 2. MXU MAC utilization

For a dense, non-batched GEMM Y[M,N] = A[M,K] W[K,N], useful work is M*N*K
scalar multiply-accumulates. For batches sum over all actual instances. A MAC
counts as one MAC; under the conventional two-arithmetic-operation convention
it is two operations. Changing that convention must not change utilization.
Products of numerically zero source values still count if the dense operator
requires them. Exclude compiler padding, redundant recomputation and work
that is provably outside the source semantics.

The pinned FP8/BF16 configuration's structural nominal capacities are:

* P0 = 1024 scalar MAC/target cycle for MXU0.
* P1 = 1024 scalar MAC/target cycle for MXU1.

These are architectural nominal rates, not calibrated sustainable peaks.
Precision and arithmetic policy must remain attached: the two units' results
can differ because their accumulation trees and rounding differ.

For useful MAC counts W0 and W1 assigned to each unit:

    U_MAC0 = W0 / (1024*T)
    U_MAC1 = W1 / (1024*T)
    U_MAC_both = (W0+W1) / (2048*T)
    throughput_i = Wi/T                         [MAC/target cycle]

Report the targeted-unit metric and aggregate two-MXU metric together. If
only MXU0 is used, 100% MXU0 implies 50% of installed dual-MXU capacity.
Both are valid descriptions when their denominators are explicit. Do not
add per-unit percentages or silently switch between one and two units.

Also report compiler-issued MACs I0/I1, including padded dimensions:

    U_issued_i = Ii / (Pi*T)
    source_work_efficiency_i = Wi/Ii
    U_MAC_i = U_issued_i * source_work_efficiency_i

The identity requires the same unit, MAC convention and interval. It does
not make a busy bit an issued-MAC counter. Source work is derived from a
verified source/compile manifest; the current bitstream does not count
individual active MAC lanes. Call U_MAC a source-work-derived metric using
measured target cycles, rather than a hardware lane-counter measurement.

For example, a gate mapped from M50/K720 to M64/K736 has a tail efficiency
of (50/64)*(720/736) = 76.43%, if every padded product is issued. Even an
ideal issue stream under that mapping cannot reach 80% useful MAC capacity.
Changing the tiling can change this bound.

## 3. VPU throughput and utilization

MAC utilization is not a general VPU metric. A vector multiply, add, tanh,
FP8 pack and row reduction have different meanings and may have different
issue rates. For each operation class c, report:

    Nc = useful scalar element operations of class c
    Ic = issued scalar element operations of class c, including padding
    Pc = qualified peak initiation capacity for class c
    throughput_c = Nc/T
    U_c = Nc/(Pc*T)                [only when Pc is qualified]

State whether Pc is a structural nominal rate or an empirically calibrated
rate; use the structural rate for the primary hardware-capacity fraction.
Pc is determined by lane count and initiation interval, not latency alone.
A pipeline with latency L can accept new work every cycle if its initiation
interval is one. Conversely, 16 lanes do not establish 16 useful results per
cycle for every instruction class. Keep unqualified U_c null and still
report Nc, Ic, T and observed throughput.

Fix a canonical source-semantic decomposition before comparing compiler
variants. Added copies, repeated packing and redundant math do not increase
the useful numerator. A multiply and a tanh each count as one elementwise
operation of their own class, not equal floating-point work. For reduction
of n valid values, n-1 additions/comparisons is the logical work of sum/max;
tree padding, shuffle and broadcast work must be recorded separately.
Arithmetic on masked positions is useful only when source semantics require
it; mask construction and mask application can themselves be required work.

For the current BF16 SiLU-times-up isolate, the canonical Atlas operation
sequence per element is:

    h = gate*0.5; t = tanh(h); s = 1+t; y = (h*s)*up

For E=65536 elements it has 3E multiply, E add and E tanh operations,
or 327680 element operations. Its nominal aggregate-lane metric is
327680/(16*30045) = 68.16%. This assumes the selected BF16 add/multiply/tanh
paths each sustain 16 lanes/cycle and share the applicable issue resource.
It is an operation-mix-specific nominal normalization. It is neither MAC
utilization nor a universal VPU utilization number. It excludes general
PACK, reduction, cross-lane and conversion rate claims.

The pinned RTL audit confirms this specific 16-lane denominator:
`VpuParams.scala` SHA prefix `075f0ccd`, `VectorEngine.scala` `356da155`,
`MulRec.scala` `210f0b7d`, `AddSubSumVec.scala` `1a67aa2b`, and
`TanhRec.scala` `4a8d1948` instantiate/drive 16 ordinary add, multiply and
tanh lanes. `VectorFSM.scala` `8b199ab4` streams 1024-element tiles over
64 data beats; issue-to-last-write spans about 66 cycles and same-operation
overlap is blocked by the shared-logic issue state. The fixed full-tile
same-op instruction ceiling is consequently about 1024/66 = 15.52
elements/cycle before gaps, below the 16-element datapath nominal peak.
That instruction overhead belongs in the utilization loss. The SiLU model's
21248 broad busy cycles are 64 tiles*5 operations*66 cycles plus 128 splat
cycles; 21248/30045 = 70.72% busy, distinct from 68.16% useful-lane capacity.
PACK consumes 16 BF16 values per request and emits 32 FP8 values every two
requests; UNPACK emits 16 BF16 values per beat. Count converted elements
rather than treating a 32-byte output as 32 conversions per cycle.
Transpose executes on XLU, a separate cross-lane unit, and needs separate
activity and throughput accounting.

If classes share one serialized execution resource and each has qualified
capacity Pc, ideal useful service time is sum_c(Nc/Pc), and the aggregate
service utilization is that sum divided by T. If classes execute on
independent resources, summing their service times can exceed T: report
per-resource duty and use a resource-constrained ideal schedule for an
aggregate efficiency. Never apply the serialized formula without checking
the issue/execution structure.

## 4. Engine duty and concurrent execution

For a named RTL activity signal busy_i(t):

    D_i = sum_t busy_i(t)/T

This reports asserted signal time. It cannot establish active MAC/lane
counts or source work. A model all-operation busy event may cover pushes,
pops and relayout; an RTL computeBusy event has its own definition. Compare
the events only after matching their semantics and time boundaries.

In the pinned MXU sequencers, RTL `computeBusy` is
`p0IsCompute || anyComputeInFlight`: it includes compute pipeline fill/drain
and excludes weight pushes/pops. Model `mxu.py` broad busy includes any
active operation, including weight pushes/pops. This is the concrete reason
the 78.57% model full-gate busy figure cannot be substituted for a physical
RTL `computeBusy` duty.

Current U250 bins b0..b7 encode bits [MXU0,MXU1,VPU], with one bin per
target cycle and sum(b)=T:

    D0 = (b1+b3+b5+b7)/T
    D1 = (b2+b3+b6+b7)/T
    DV = (b4+b5+b6+b7)/T
    overlap_0V = (b5+b7)/T
    overlap_01 = (b3+b7)/T
    overlap_1V = (b6+b7)/T
    overlap_all_three = b7/T
    any_unit_busy = 1-b0/T

These establish simultaneous activity, not simultaneous useful lane
occupancy. High overlap plus low U_MAC can still mean substantial overhead.

Physical U250 N128 lookahead example: T=18948, W0=W1=2304000, corrected
bins=[3340,2836,44,136,6520,3124,396,2552]. Thus each MXU has MAC
utilization 11.87%; aggregate dual-MXU MAC utilization is also 11.87%.
RTL duties are 45.64%,16.51%,66.46%, and triple overlap is 13.47%.
VPU duty is qualified; source-work-derived VPU operation utilization is not
yet qualified for this mixed N128 instruction stream.

## 5. DMA and attainable performance

Report useful logical tensor bytes, actual requested bytes, transaction
count/size, DMA active cycles, total T and bandwidth in bytes/target cycle.
DMA busy/T is activity, not bandwidth efficiency. Requested bytes/T is
average traffic bandwidth; requested bytes/DMA-active-cycles is active
bandwidth. An overlapping DMA percentage is not a count of stall cycles.
To claim compute stalls caused by DMA requires the relevant stall event or
a controlled dependency/performance comparison.

For an effective bottleneck bandwidth B [bytes/target cycle] and arithmetic
intensity I [useful MAC/actual transferred byte], a necessary bound for a
single MXU is U_MAC <= min(1, B*I/1024). Include padding, shared VMEM ports,
issue bandwidth, dependency and pipeline fill/drain constraints as additional
bounds. Use the actual compiler transfer volume for the current schedule,
and logical minimum bytes only for an explicitly ideal reuse scenario.

The configured direct-AXI npu_model link is not calibrated to the physical
U250 SerialTL/FASED DDR3 path. Its roofline cannot be presented as a chip or
FPGA hardware ceiling. The current 15-event bitstream lacks observed DMA
A/D ROI counts; exact bytes from source programs must be labelled static
counts until the new observer qualifies actual traffic.

## 6. Theoretical, achieved and targeted

Each unit has a 100% individually normalized structural ceiling. This does
not prove that all three can simultaneously sustain their individual peak
on shared ports and a particular operator graph. Maximum attainable
utilization is workload-, memory- and schedule-dependent.

Demonstrated useful results are 45.61% MXU0 for a connected model MLP tile,
28.73% MXU1 for an isolated source-value gate, and 68.16% nominal VPU lane
utilization for the SiLU isolate. Current full-size DRAM vision MXU1 reaches
3.08% in the first exact optimized model replay. Physical U250 N128 reaches
11.87% MAC utilization per MXU and 66.46% VPU activity. These are distinct
workloads and measurement types, not a single combined peak result.

A practical next compiler target is 50-55% useful MXU0 for the current
resident connected tile and 70-80% nominal useful VPU throughput for a qualified elementwise
mix. These are engineering targets based on the current 45.61%/68.16%
measurements, not promised hardware outcomes. The current connected MLP's
corrected VLOAD/decomposition analysis gives a conservative upper bound
of 57.19% with current prepack/down binaries and the same 69 loads/producer;
70-80% useful MAC requires changing reuse/tiling. The previous 32-cycle
load-interval assumption overstated the bound; RTL/compiler issue interval
is 35 cycles. See [the connected MLP analysis](CONNECTED_MLP_ROOFLINE.md).
No defensible numerical full-model or physical DRAM target
exists until the complete graph and actual memory path are measured.

Every headline result should include: useful MAC utilization for each MXU
and aggregate, VPU per-class throughput and qualified normalization,
engine duties and overlaps, DMA traffic, total target cycles, end-to-end
scope, exactness/quality, and whether the denominator is structural nominal
or empirically calibrated.
