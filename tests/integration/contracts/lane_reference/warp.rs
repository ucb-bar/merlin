#![allow(
    dead_code,
    unused_variables,
    unused_imports,
    unused_macros,
    private_interfaces,
    non_snake_case
)]
use std::cmp::Ordering;
use std::collections::{HashMap, VecDeque};
use std::fmt::{Debug, Display, Formatter};
use std::io::Write;
use std::iter::zip;
use std::ops::DerefMut;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, RwLock};
use JobStatus::NotStarted;
type Cycle = u64;
mod anyhow {
    pub type Error = String;
}
macro_rules! bail {($($args:tt)*)=>{return Err(format!($($args)*))};}
macro_rules! debug {
    ($($args:tt)*) => {};
}
macro_rules! info {
    ($($args:tt)*) => {};
}
macro_rules! error {
    ($($args:tt)*) => {};
}
macro_rules! phf_map {
    ( $( $key:expr => $value:expr, )+ ) => {std::collections::BTreeMap::from([$( ($key,$value), )+])}
}
#[derive(Debug, Default)]
struct ModuleBase<S: Default, C> {
    state: S,
    conf: Arc<C>,
    cycle: u64,
}
#[derive(Debug, Default)]
struct LaneConfig {
    core_id: usize,
}
#[derive(Debug, Default)]
pub struct MuonConfig {
    num_regs: usize,
    num_lanes: usize,
    num_warps: usize,
    num_cores: usize,
    lane_config: LaneConfig,
}
#[derive(Debug, Copy, Clone)]
pub struct MemConfig {
    io_cout_addr: usize,
    io_cout_size: usize,
}
#[derive(Default)]
struct NeutrinoConfig {
    num_entries: usize,
    task_id_width: usize,
    counter_width: usize,
    in_order_issue: bool,
    muon_config: MuonConfig,
}
struct Neutrino {
    scoreboard: Scoreboard,
}
struct CSRFile;
#[derive(Default)]
struct WarpState {
    reg_file: Vec<RegFile>,
    csr_file: Vec<CSRFile>,
}
pub struct Warp {
    wid: usize,
    base: ModuleBase<WarpState, MuonConfig>,
    gmem: Arc<RwLock<FlatMemory>>,
}
#[derive(Default)]
pub struct Scheduler {
    base: ModuleBase<SchedulerState, MuonConfig>,
}
macro_rules! config {
    ($name:ty,$conf:ty) => {
        impl $name {
            fn init_conf(&mut self, config: Arc<$conf>) {
                self.base.conf = config;
            }
            fn conf(&self) -> &$conf {
                &self.base.conf
            }
        }
    };
}
config!(RegFile, MuonConfig);
config!(Scheduler, MuonConfig);
config!(Warp, MuonConfig);
config!(Counters, NeutrinoConfig);
config!(Scoreboard, NeutrinoConfig);
impl Scheduler {
    fn state(&self) -> &SchedulerState {
        &self.base.state
    }
    fn state_mut(&mut self) -> &mut SchedulerState {
        &mut self.base.state
    }
}
trait Bit {
    fn bit(&self, i: usize) -> bool;
    fn mut_bit(&mut self, i: usize, to: bool);
}
macro_rules! bit {
    ($type:ty) => {
        impl Bit for $type {
            fn bit(&self, i: usize) -> bool {
                self >> i & 1 == 1
            }
            fn mut_bit(&mut self, i: usize, to: bool) {
                *self = (*self & !(1 << i)) | ((to as $type) << i)
            }
        }
    };
}
bit!(u32);
bit!(u64);
bit!(u8);
impl BitSlice64 for u32 {
    fn sel(&self, m: usize, l: usize) -> Self {
        u64::from(*self).sel(m, l) as Self
    }
}
include!("cyclotron.rs");
fn main() {
    let mut sch = Scheduler::default();
    let mut nu = Neutrino {
        scoreboard: Scoreboard::new(Arc::new(NeutrinoConfig {
            num_entries: 32,
            task_id_width: 8,
            counter_width: 24,
            in_order_issue: false,
            muon_config: MuonConfig {
                num_regs: 128,
                num_lanes: 16,
                num_warps: 8,
                num_cores: 1,
                ..MuonConfig::default()
            },
        })),
    };
    let gmem = Arc::new(RwLock::new(FlatMemory::new_with_size(1 << 20, None)));
    let mut smem = FlatMemory::new_with_size(1 << 20, None);
    let words: Vec<u64> = std::io::stdin()
        .lines()
        .map(|l| u64::from_str_radix(l.unwrap().trim(), 16).unwrap())
        .collect();
    let e = std::env::args().nth(1).unwrap_or_default();
    let active = 0x7f7fu32;
    let slot = if e == "task" { 8 } else { 1 };
    let start = 0x1000;
    sch.base.state.active_warps = 3;
    sch.base.state.pc = vec![start; 8];
    sch.base.state.thread_masks = vec![active; 8];
    sch.base.state.ipdom_stack = (0..8).map(|_| VecDeque::new()).collect();
    let regs = (0..2)
        .map(|w| {
            (0..16)
                .map(|i| {
                    let mut r = RegFile::new(
                        Arc::new(MuonConfig {
                            num_regs: 128,
                            num_lanes: 16,
                            num_warps: 8,
                            num_cores: 1,
                            ..MuonConfig::default()
                        }),
                        i,
                    );
                    // Poison inactive addresses, distinct from every valid address and outside allocated memory.
                    let addr = |w: u32| {
                        if active.bit(i) {
                            0x210 + 64 * w + 4 * i as u32
                        } else {
                            0xffff_ffff
                        }
                    };
                    r.write_gpr(1, addr(w));
                    r.write_gpr(2, 0x100 + 0x40 * w + i as u32);
                    r.write_gpr(3, (i as u32 ^ w) & 1);
                    r.write_gpr(4, 0xbadc0de);
                    r.write_gpr(
                        5,
                        addr(1 - w) + u32::from(e == "unaligned" && w == 1 && i == 3),
                    );
                    r.write_gpr(6, slot);
                    r.write_gpr(7, if e == "count" && w == 1 { 3 } else { 2 });
                    r.write_gpr(8, 0xfacefeed);
                    r
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut warps = regs
        .into_iter()
        .enumerate()
        .map(|(wid, reg_file)| Warp {
            wid,
            base: ModuleBase {
                state: WarpState {
                    reg_file,
                    csr_file: vec![],
                },
                ..Default::default()
            },
            gmem: gmem.clone(),
        })
        .collect::<Vec<_>>();
    let end = start + 8 * words.len() as u32;
    for cycle in 0..96 {
        if sch.state().pc[..2].iter().all(|pc| *pc == end) {
            break;
        }
        let order = if e == "rotate" {
            [cycle % 2, 1 - cycle % 2]
        } else {
            [0, 1]
        };
        let Some(wid) = order
            .into_iter()
            .find(|i| !sch.stalled_warp_mask().bit(*i) && sch.state().pc[*i] != end)
        else {
            println!("deadlock");
            break;
        };
        let schedule = sch.get_schedule(wid).unwrap();
        let (pc, mask) = (schedule.pc, schedule.mask);
        let warp = &mut warps[wid];
        let uop = warp.frontend_nofetch(schedule, words[((pc - start) / 8) as usize]);
        let (_, mem) = warp.backend(uop, &mut sch, &mut nu, &mut smem).unwrap();
        let events = mem
            .iter()
            .map(|r| {
                format!(
                    "{}:{}:{}:{:x}:{:x}",
                    r.lane_id,
                    if r.is_smem { "s" } else { "g" },
                    if r.store { "w" } else { "r" },
                    r.address,
                    r.data
                )
            })
            .collect::<Vec<_>>();
        nu.update(&mut vec![&mut sch]);
        println!(
            "step {} {:x} {:x} {:x} {:x} {:x} {}",
            wid,
            pc,
            mask,
            sch.state().thread_masks[wid],
            sch.state().pc[wid],
            sch.stalled_warp_mask(),
            events.join(" ")
        );
    }
    for w in 0..2 {
        println!(
            "result {} {}",
            w,
            warps[w]
                .base
                .state
                .reg_file
                .iter()
                .map(|r| format!("{:x}", r.read_gpr(8)))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
}
