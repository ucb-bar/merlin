#include "mlir/Parser/Parser.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "MachineDialect.h.inc"
#include "llvm/ADT/TypeSwitch.h"
#include "mlir/IR/OpImplementation.h"
#define GET_TYPEDEF_CLASSES
#include "MachineTypes.h.inc"
#define GET_TYPEDEF_CLASSES
#include "MachineTypes.cpp.inc"
#define GET_OP_CLASSES
#include "MachineOps.h.inc"
#include "MachineDialect.cpp.inc"
#define GET_OP_CLASSES
#include "MachineOps.cpp.inc"
using namespace atlas_isa;
void Machine::initialize() {
addTypes<StateType>();
addOperations<
#define GET_OP_LIST
#include "MachineOps.cpp.inc"
>(); }
mlir::LogicalResult Inst_add::verify() { return verifyFields(); }
mlir::LogicalResult Inst_sub::verify() { return verifyFields(); }
mlir::LogicalResult Inst_sll::verify() { return verifyFields(); }
mlir::LogicalResult Inst_slt::verify() { return verifyFields(); }
mlir::LogicalResult Inst_sltu::verify() { return verifyFields(); }
mlir::LogicalResult Inst_xor::verify() { return verifyFields(); }
mlir::LogicalResult Inst_srl::verify() { return verifyFields(); }
mlir::LogicalResult Inst_sra::verify() { return verifyFields(); }
mlir::LogicalResult Inst_or::verify() { return verifyFields(); }
mlir::LogicalResult Inst_and::verify() { return verifyFields(); }
mlir::LogicalResult Inst_addi::verify() { return verifyFields(); }
mlir::LogicalResult Inst_slti::verify() { return verifyFields(); }
mlir::LogicalResult Inst_sltiu::verify() { return verifyFields(); }
mlir::LogicalResult Inst_xori::verify() { return verifyFields(); }
mlir::LogicalResult Inst_ori::verify() { return verifyFields(); }
mlir::LogicalResult Inst_andi::verify() { return verifyFields(); }
mlir::LogicalResult Inst_slli::verify() { return verifyFields(); }
mlir::LogicalResult Inst_srli::verify() { return verifyFields(); }
mlir::LogicalResult Inst_srai::verify() { return verifyFields(); }
mlir::LogicalResult Inst_beq::verify() { return verifyFields(); }
mlir::LogicalResult Inst_bne::verify() { return verifyFields(); }
mlir::LogicalResult Inst_blt::verify() { return verifyFields(); }
mlir::LogicalResult Inst_bge::verify() { return verifyFields(); }
mlir::LogicalResult Inst_bltu::verify() { return verifyFields(); }
mlir::LogicalResult Inst_bgeu::verify() { return verifyFields(); }
mlir::LogicalResult Inst_jal::verify() { return verifyFields(); }
mlir::LogicalResult Inst_jalr::verify() { return verifyFields(); }
mlir::LogicalResult Inst_delay::verify() { return verifyFields(); }
mlir::LogicalResult Inst_lui::verify() { return verifyFields(); }
mlir::LogicalResult Inst_auipc::verify() { return verifyFields(); }
mlir::LogicalResult Inst_csrrw::verify() { return verifyFields(); }
mlir::LogicalResult Inst_csrrs::verify() { return verifyFields(); }
mlir::LogicalResult Inst_csrrc::verify() { return verifyFields(); }
mlir::LogicalResult Inst_csrrwi::verify() { return verifyFields(); }
mlir::LogicalResult Inst_csrrsi::verify() { return verifyFields(); }
mlir::LogicalResult Inst_csrrci::verify() { return verifyFields(); }
mlir::LogicalResult Inst_ecall::verify() { return verifyFields(); }
mlir::LogicalResult Inst_ebreak::verify() { return verifyFields(); }
mlir::LogicalResult Inst_fence::verify() { return verifyFields(); }
mlir::LogicalResult Inst_lb::verify() { return verifyFields(); }
mlir::LogicalResult Inst_lh::verify() { return verifyFields(); }
mlir::LogicalResult Inst_lw::verify() { return verifyFields(); }
mlir::LogicalResult Inst_lbu::verify() { return verifyFields(); }
mlir::LogicalResult Inst_lhu::verify() { return verifyFields(); }
mlir::LogicalResult Inst_seld::verify() { return verifyFields(); }
mlir::LogicalResult Inst_seli::verify() { return verifyFields(); }
mlir::LogicalResult Inst_sb::verify() { return verifyFields(); }
mlir::LogicalResult Inst_sh::verify() { return verifyFields(); }
mlir::LogicalResult Inst_sw::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vload::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vstore::verify() { return verifyFields(); }
mlir::LogicalResult Inst_dma_load_any::verify() { return verifyFields(); }
mlir::LogicalResult Inst_dma_store_any::verify() { return verifyFields(); }
mlir::LogicalResult Inst_dma_config_any::verify() { return verifyFields(); }
mlir::LogicalResult Inst_dma_wait_any::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpush_w_mxu0::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpush_afp8_mxu0::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpush_abf16_mxu0::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpop_fp8_mxu0::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpop_bf16_mxu0::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatmul_mxu0::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatmul_acc_mxu0::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpush_w_mxu1::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpush_afp8_mxu1::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpush_abf16_mxu1::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpop_fp8_mxu1::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatpop_bf16_mxu1::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatmul_mxu1::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmatmul_acc_mxu1::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vadd_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vsub_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmul_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmin_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmax_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vredsum_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vredmin_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vredmax_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vredsum_row_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vredmin_row_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vredmax_row_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vmov::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vrecip_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vexp::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vexp2::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vsquare_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vcube_bf16::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vfp8pack::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vfp8unpack::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vrelu::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vsin::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vcos::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vtanh::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vlog2::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vsqrt::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vli_all::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vli_row::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vli_col::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vli_one::verify() { return verifyFields(); }
mlir::LogicalResult Inst_vtrpose_xlu::verify() { return verifyFields(); }

static bool verifyStream(mlir::ModuleOp module) {
  mlir::Value previous;
  unsigned slots = 0, count = 0;
  auto fail = [&](llvm::StringRef message) { module.emitError(message); return false; };
  if (module->hasAttr("atlas.generated_from_virtual"))
    return fail("a generated schedule requires separate timing verification");
  for (auto &op : module.getBody()->getOperations()) {
    auto name = op.getName().getStringRef();
    if (!previous) {
      if (name != "atlas_isa.start") return fail("expected a leading machine start");
      previous = op.getResult(0);
      continue;
    }
    if (op.getName().getDialectNamespace() != "atlas_isa" || op.getNumRegions() ||
        op.getNumOperands() != 1 || op.getOperand(0) != previous || op.getNumResults() != 1)
      return fail("expected a flat, linear machine state chain");
    auto field = [&](llvm::StringRef key) { return op.getAttrOfType<mlir::IntegerAttr>(key).getValue().getZExtValue(); };
    bool redirect = false;
    if (name == "atlas_isa.beq") {
      redirect = true;
    }
    if (name == "atlas_isa.bne") {
      redirect = true;
    }
    if (name == "atlas_isa.blt") {
      redirect = true;
    }
    if (name == "atlas_isa.bge") {
      redirect = true;
    }
    if (name == "atlas_isa.bltu") {
      redirect = true;
    }
    if (name == "atlas_isa.bgeu") {
      redirect = true;
    }
    if (name == "atlas_isa.jal") {
      redirect = true;
    }
    if (name == "atlas_isa.jalr") {
      redirect = true;
    }
    if (name == "atlas_isa.csrrw") {
      auto address = field("word_csr");
      if (!(address == 3072 || address == 3073 || address == 3088 || address == 3089)) return fail("unsupported register access");
    }
    if (name == "atlas_isa.csrrs") {
      auto address = field("word_csr");
      if (!(address == 3072 || address == 3073 || address == 3088 || address == 3089 || ((address == 3074 || address == 3075) && field("word_rs1") == 0))) return fail("unsupported register access");
    }
    if (name == "atlas_isa.csrrc") {
      auto address = field("word_csr");
      if (!(address == 3072 || address == 3073 || address == 3088 || address == 3089 || ((address == 3074 || address == 3075) && field("word_rs1") == 0))) return fail("unsupported register access");
    }
    if (name == "atlas_isa.csrrwi") {
      auto address = field("word_csr");
      if (!(address == 3072 || address == 3073 || address == 3088 || address == 3089)) return fail("unsupported register access");
    }
    if (name == "atlas_isa.csrrsi") {
      auto address = field("word_csr");
      if (!(address == 3072 || address == 3073 || address == 3088 || address == 3089 || ((address == 3074 || address == 3075) && field("word_immediate") == 0))) return fail("unsupported register access");
    }
    if (name == "atlas_isa.csrrci") {
      auto address = field("word_csr");
      if (!(address == 3072 || address == 3073 || address == 3088 || address == 3089 || ((address == 3074 || address == 3075) && field("word_immediate") == 0))) return fail("unsupported register access");
    }
    if (name == "atlas_isa.vmatpush_abf16_mxu0") {
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vmatpop_bf16_mxu0") {
      if (field("word_destination") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vmatpush_abf16_mxu1") {
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vmatpop_bf16_mxu1") {
      if (field("word_destination") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vadd_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_lhs") % 2) return fail("unaligned register group");
      if (field("word_rhs") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vsub_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_lhs") % 2) return fail("unaligned register group");
      if (field("word_rhs") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vmul_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_lhs") % 2) return fail("unaligned register group");
      if (field("word_rhs") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vmin_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_lhs") % 2) return fail("unaligned register group");
      if (field("word_rhs") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vmax_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_lhs") % 2) return fail("unaligned register group");
      if (field("word_rhs") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vredsum_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vredmin_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vredmax_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vredsum_row_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vredmin_row_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vredmax_row_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vmov") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vrecip_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vexp") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vexp2") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vsquare_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vcube_bf16") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vfp8pack") {
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vfp8unpack") {
      if (field("word_destination") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vrelu") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vsin") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vcos") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vtanh") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vlog2") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vsqrt") {
      if (field("word_destination") % 2) return fail("unaligned register group");
      if (field("word_source") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vli_all") {
      if (field("word_destination") % 2) return fail("unaligned register group");
    }
    if (name == "atlas_isa.vli_row") {
      if (field("word_destination") % 2) return fail("unaligned register group");
    }
    if (redirect && slots) return fail("control transfer in delay slot");
    if (redirect) slots = 1;
    else if (slots) --slots;
    previous = op.getResult(0);
    ++count;
  }
  return (count && !slots) || fail("empty stream or missing delay-slot instruction");
}

int main(int argc, char **argv) { mlir::DialectRegistry r; r.insert<Machine>();
if (argc == 3 && (llvm::StringRef(argv[1]) == "--encode" || llvm::StringRef(argv[1]) == "--encode-words")) { mlir::MLIRContext ctx(r);
auto module = mlir::parseSourceFile<mlir::ModuleOp>(argv[2], &ctx); if (!module) return 1;
if (llvm::StringRef(argv[1]) == "--encode" && !verifyStream(*module)) return 1;
module->walk([&](mlir::Operation *op) { llvm::SmallVector<uint64_t> words;
if (auto inst = llvm::dyn_cast<Inst_add>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_sub>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_sll>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_slt>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_sltu>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_xor>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_srl>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_sra>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_or>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_and>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_addi>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_slti>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_sltiu>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_xori>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_ori>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_andi>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_slli>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_srli>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_srai>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_beq>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_bne>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_blt>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_bge>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_bltu>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_bgeu>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_jal>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_jalr>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_delay>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_lui>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_auipc>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_csrrw>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_csrrs>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_csrrc>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_csrrwi>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_csrrsi>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_csrrci>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_ecall>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_ebreak>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_fence>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_lb>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_lh>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_lw>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_lbu>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_lhu>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_seld>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_seli>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_sb>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_sh>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_sw>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vload>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vstore>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_dma_load_any>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_dma_store_any>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_dma_config_any>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_dma_wait_any>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpush_w_mxu0>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpush_afp8_mxu0>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpush_abf16_mxu0>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpop_fp8_mxu0>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpop_bf16_mxu0>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatmul_mxu0>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatmul_acc_mxu0>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpush_w_mxu1>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpush_afp8_mxu1>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpush_abf16_mxu1>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpop_fp8_mxu1>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatpop_bf16_mxu1>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatmul_mxu1>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmatmul_acc_mxu1>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vadd_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vsub_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmul_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmin_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmax_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vredsum_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vredmin_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vredmax_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vredsum_row_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vredmin_row_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vredmax_row_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vmov>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vrecip_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vexp>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vexp2>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vsquare_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vcube_bf16>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vfp8pack>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vfp8unpack>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vrelu>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vsin>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vcos>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vtanh>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vlog2>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vsqrt>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vli_all>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vli_row>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vli_col>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vli_one>(op)) words = inst.encodeWords();
if (auto inst = llvm::dyn_cast<Inst_vtrpose_xlu>(op)) words = inst.encodeWords();
if (!words.empty()) { llvm::outs() << op->getName(); for (auto word : words) llvm::outs() << " " << word;
llvm::outs() << "\n"; } }); return 0; }
return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "machine verifier", r)); }
