// Adapter for isolated Cyclotron register reads, integer execution and writeback.
// Source hashes and extraction boundaries are checked by test_native_alu.py.
#![allow(dead_code, unused_variables, unused_imports, unused_macros, non_snake_case)]
use std::fmt::{Debug, Display, Formatter};
use std::sync::Arc;

#[derive(Debug, Default)]
struct ModuleBase<S: Default, C> {
    state: S,
    conf: Arc<C>,
}

#[derive(Debug, Default)]
pub struct MuonConfig {
    num_regs: usize,
    num_lanes: usize,
    num_warps: usize,
    start_pc: u32,
}

impl RegFile {
    fn init_conf(&mut self, conf: Arc<MuonConfig>) {
        self.base.conf = conf;
    }
    fn conf(&self) -> &MuonConfig {
        &self.base.conf
    }
}

type Cycle = u64;
use std::collections::VecDeque;
macro_rules! info { ($($input:tt)*) => {} }

trait IsBit {
    fn mut_bit(&mut self, idx: usize, to: bool);
    fn bit(&self, idx: usize) -> bool;
}

impl IsBit for u32 {
    fn mut_bit(&mut self, idx: usize, to: bool) {
        *self = (*self & !(1 << idx)) | ((to as u32) << idx)
    }
    fn bit(&self, idx: usize) -> bool {
        (*self >> idx) & 1 != 0
    }
}

// Record the operation selected by each active lane. Use the upstream
// opcode tables with a standard-library map to avoid a Cargo build.
macro_rules! debug {
    ($format:literal, $name:expr) => {};
    ($format:literal, $name:expr, $args:expr) => { print!("{} ", $name) };
}
macro_rules! error {
    ($format:literal) => { panic!("unexpected decode error") };
}
macro_rules! phf_map {
    ($( $key:expr => $value:expr, )+) => {
        std::collections::BTreeMap::from([$( ($key,$value), )+])
    }
}

macro_rules! branch_table {
    ($( $key:expr => $value:expr, )+) => {{
        let entries: [(u8, InstDef<fn([u32; 2]) -> bool>); 6] = [$( ($key,$value), )+];
        std::collections::BTreeMap::from(entries)
    }}
}

include!("integer.rs");

impl Scheduler {
    fn init_conf(&mut self, conf: Arc<MuonConfig>) {
        self.base.conf = conf;
    }
    fn conf(&self) -> &MuonConfig {
        &self.base.conf
    }
    fn state(&self) -> &SchedulerState {
        &self.base.state
    }
}

fn control(fields: &[u64], conf: Arc<MuonConfig>, rf: &mut [RegFile]) {
    let mut scheduler = Scheduler::new(conf, 0);
    scheduler.base.state.thread_masks[0] = fields[1] as u32;
    for (i, r) in rf.iter_mut().enumerate() {
        r.write_gpr(1, (fields[2] >> i) as u32 & 1);
        r.write_gpr(2, 1 << i);
    }
    let mut issue = |word, pc| {
        let mask = scheduler.state().thread_masks[0];
        let d = DecodeUnit::decode(word, pc);
        let issued = ExecuteUnit::collect(&MicroOp { inst: d, tmask: mask }, rf);
        ExecuteUnit::sfu(&issued, 0, mask.trailing_zeros() as usize, rf, &mut scheduler);
        let state = scheduler.state();
        print!(" {:x} {:x}", state.thread_masks[0], state.pc[0]);
        !state.ipdom_stack[0].is_empty()
    };
    if issue(fields[0], 0x1000) && issue(fields[3], 0x1040) {
        assert!(!issue(fields[3], 0x1040));
    }
    println!();
}

fn main() {
    let run_branch = std::env::args().nth(1).as_deref() == Some("branch");
    let run_control = std::env::args().nth(1).as_deref() == Some("control");
    for line in std::io::stdin().lines() {
        let fields: Vec<u64> = line.unwrap().split_whitespace()
            .map(|n| u64::from_str_radix(n, 16).unwrap()).collect();
        let d = DecodeUnit::decode(fields[0], 0);
        let mask = fields[1] as u32;
        let conf = Arc::new(MuonConfig { num_regs: 128, num_warps: 1, num_lanes: 16, start_pc: 0x1000 });
        let mut rf: Vec<_> = (0..16).map(|lane| RegFile::new(conf.clone(), lane)).collect();
        if run_control {
            control(&fields, conf, &mut rf);
            continue;
        }
        for (lane, r) in rf.iter_mut().enumerate() {
            for j in 0..128 {
                let value = (lane as u32).wrapping_mul(0x82abc123)
                    .wrapping_add((j as u32).wrapping_mul(0x3fefffd1));
                r.write_gpr(j, value);
            }
            if fields.len() == 4 {
                r.write_gpr(1, fields[2] as u32);
                r.write_gpr(2, fields[3] as u32);
            }
        }
        let ib = MicroOp { inst: d, tmask: mask };
        let issued = ExecuteUnit::collect(&ib, &rf);
        if run_branch {
            // Cyclotron selects the first result. The hardware reduces all active comparisons.
            for lane in 0..16 {
                if mask & (1 << lane) == 0 {
                    continue;
                }
                match ExecuteUnit::branch(&issued, lane) {
                    Some(pc) => print!("{:x} ", pc),
                    None => print!("- "),
                }
            }
            println!();
            continue;
        }
        let output = ExecuteUnit::collect_lanes(|lane| ExecuteUnit::alu(&issued, lane), mask, &mut rf);
        for (lane, r) in rf.iter_mut().enumerate() {
            if let Some(value) = output[lane] {
                r.write_gpr(d.rd_addr, value);
            }
            print!(" {:08x}", r.read_gpr(d.rd_addr));
        }
        println!();
    }
}
