include "mlir/IR/OpBase.td"
include "mlir/IR/CommonAttrConstraints.td"
def Machine : Dialect { let name = "atlas_isa"; let cppNamespace = "::atlas_isa"; let useDefaultTypePrinterParser = 1; }
include "mlir/IR/AttrTypeBase.td"
def State : TypeDef<Machine, "State"> { let mnemonic = "state"; let assemblyFormat = ""; }
def Start : Op<Machine, "start"> { let results = (outs State:$state); }
def Op_Inst_add : Op<Machine, "add"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {51ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_sub : Op<Machine, "sub"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {1073741875ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_sll : Op<Machine, "sll"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {4147ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_slt : Op<Machine, "slt"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {8243ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_sltu : Op<Machine, "sltu"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {12339ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_xor : Op<Machine, "xor"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {16435ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_srl : Op<Machine, "srl"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {20531ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_sra : Op<Machine, "sra"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {1073762355ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_or : Op<Machine, "or"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {24627ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_and : Op<Machine, "and"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_rs2);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {28723ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_addi : Op<Machine, "addi"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {19ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_slti : Op<Machine, "slti"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {8211ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_sltiu : Op<Machine, "sltiu"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {12307ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_xori : Op<Machine, "xori"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {16403ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_ori : Op<Machine, "ori"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {24595ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_andi : Op<Machine, "andi"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {28691ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_slli : Op<Machine, "slli"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_shift);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_shift = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_shift").getValue().getZExtValue();
if (word_shift < 0ULL || word_shift > 31ULL || word_shift % 1ULL) return emitOpError("invalid word_shift");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {4115ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_shift").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_srli : Op<Machine, "srli"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_shift);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_shift = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_shift").getValue().getZExtValue();
if (word_shift < 0ULL || word_shift > 31ULL || word_shift % 1ULL) return emitOpError("invalid word_shift");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {20499ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_shift").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_srai : Op<Machine, "srai"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_shift);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_shift = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_shift").getValue().getZExtValue();
if (word_shift < 0ULL || word_shift > 31ULL || word_shift % 1ULL) return emitOpError("invalid word_shift");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {1073762323ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_shift").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_beq : Op<Machine, "beq"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_4_1, UI64Attr:$word_immediate_10_5, UI64Attr:$word_immediate_11, UI64Attr:$word_immediate_12);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_4_1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue();
if (word_immediate_4_1 < 0ULL || word_immediate_4_1 > 15ULL || word_immediate_4_1 % 1ULL) return emitOpError("invalid word_immediate_4_1");
auto word_immediate_10_5 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue();
if (word_immediate_10_5 < 0ULL || word_immediate_10_5 > 63ULL || word_immediate_10_5 % 1ULL) return emitOpError("invalid word_immediate_10_5");
auto word_immediate_11 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue();
if (word_immediate_11 < 0ULL || word_immediate_11 > 1ULL || word_immediate_11 % 1ULL) return emitOpError("invalid word_immediate_11");
auto word_immediate_12 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue();
if (word_immediate_12 < 0ULL || word_immediate_12 > 1ULL || word_immediate_12 % 1ULL) return emitOpError("invalid word_immediate_12");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {99ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue() << 8) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue() << 25) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue() << 31)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_bne : Op<Machine, "bne"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_4_1, UI64Attr:$word_immediate_10_5, UI64Attr:$word_immediate_11, UI64Attr:$word_immediate_12);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_4_1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue();
if (word_immediate_4_1 < 0ULL || word_immediate_4_1 > 15ULL || word_immediate_4_1 % 1ULL) return emitOpError("invalid word_immediate_4_1");
auto word_immediate_10_5 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue();
if (word_immediate_10_5 < 0ULL || word_immediate_10_5 > 63ULL || word_immediate_10_5 % 1ULL) return emitOpError("invalid word_immediate_10_5");
auto word_immediate_11 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue();
if (word_immediate_11 < 0ULL || word_immediate_11 > 1ULL || word_immediate_11 % 1ULL) return emitOpError("invalid word_immediate_11");
auto word_immediate_12 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue();
if (word_immediate_12 < 0ULL || word_immediate_12 > 1ULL || word_immediate_12 % 1ULL) return emitOpError("invalid word_immediate_12");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {4195ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue() << 8) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue() << 25) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue() << 31)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_blt : Op<Machine, "blt"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_4_1, UI64Attr:$word_immediate_10_5, UI64Attr:$word_immediate_11, UI64Attr:$word_immediate_12);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_4_1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue();
if (word_immediate_4_1 < 0ULL || word_immediate_4_1 > 15ULL || word_immediate_4_1 % 1ULL) return emitOpError("invalid word_immediate_4_1");
auto word_immediate_10_5 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue();
if (word_immediate_10_5 < 0ULL || word_immediate_10_5 > 63ULL || word_immediate_10_5 % 1ULL) return emitOpError("invalid word_immediate_10_5");
auto word_immediate_11 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue();
if (word_immediate_11 < 0ULL || word_immediate_11 > 1ULL || word_immediate_11 % 1ULL) return emitOpError("invalid word_immediate_11");
auto word_immediate_12 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue();
if (word_immediate_12 < 0ULL || word_immediate_12 > 1ULL || word_immediate_12 % 1ULL) return emitOpError("invalid word_immediate_12");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {16483ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue() << 8) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue() << 25) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue() << 31)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_bge : Op<Machine, "bge"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_4_1, UI64Attr:$word_immediate_10_5, UI64Attr:$word_immediate_11, UI64Attr:$word_immediate_12);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_4_1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue();
if (word_immediate_4_1 < 0ULL || word_immediate_4_1 > 15ULL || word_immediate_4_1 % 1ULL) return emitOpError("invalid word_immediate_4_1");
auto word_immediate_10_5 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue();
if (word_immediate_10_5 < 0ULL || word_immediate_10_5 > 63ULL || word_immediate_10_5 % 1ULL) return emitOpError("invalid word_immediate_10_5");
auto word_immediate_11 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue();
if (word_immediate_11 < 0ULL || word_immediate_11 > 1ULL || word_immediate_11 % 1ULL) return emitOpError("invalid word_immediate_11");
auto word_immediate_12 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue();
if (word_immediate_12 < 0ULL || word_immediate_12 > 1ULL || word_immediate_12 % 1ULL) return emitOpError("invalid word_immediate_12");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {20579ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue() << 8) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue() << 25) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue() << 31)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_bltu : Op<Machine, "bltu"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_4_1, UI64Attr:$word_immediate_10_5, UI64Attr:$word_immediate_11, UI64Attr:$word_immediate_12);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_4_1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue();
if (word_immediate_4_1 < 0ULL || word_immediate_4_1 > 15ULL || word_immediate_4_1 % 1ULL) return emitOpError("invalid word_immediate_4_1");
auto word_immediate_10_5 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue();
if (word_immediate_10_5 < 0ULL || word_immediate_10_5 > 63ULL || word_immediate_10_5 % 1ULL) return emitOpError("invalid word_immediate_10_5");
auto word_immediate_11 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue();
if (word_immediate_11 < 0ULL || word_immediate_11 > 1ULL || word_immediate_11 % 1ULL) return emitOpError("invalid word_immediate_11");
auto word_immediate_12 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue();
if (word_immediate_12 < 0ULL || word_immediate_12 > 1ULL || word_immediate_12 % 1ULL) return emitOpError("invalid word_immediate_12");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {24675ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue() << 8) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue() << 25) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue() << 31)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_bgeu : Op<Machine, "bgeu"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_4_1, UI64Attr:$word_immediate_10_5, UI64Attr:$word_immediate_11, UI64Attr:$word_immediate_12);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_4_1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue();
if (word_immediate_4_1 < 0ULL || word_immediate_4_1 > 15ULL || word_immediate_4_1 % 1ULL) return emitOpError("invalid word_immediate_4_1");
auto word_immediate_10_5 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue();
if (word_immediate_10_5 < 0ULL || word_immediate_10_5 > 63ULL || word_immediate_10_5 % 1ULL) return emitOpError("invalid word_immediate_10_5");
auto word_immediate_11 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue();
if (word_immediate_11 < 0ULL || word_immediate_11 > 1ULL || word_immediate_11 % 1ULL) return emitOpError("invalid word_immediate_11");
auto word_immediate_12 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue();
if (word_immediate_12 < 0ULL || word_immediate_12 > 1ULL || word_immediate_12 % 1ULL) return emitOpError("invalid word_immediate_12");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {28771ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_4_1").getValue().getZExtValue() << 8) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_5").getValue().getZExtValue() << 25) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_12").getValue().getZExtValue() << 31)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_jal : Op<Machine, "jal"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_immediate_10_1, UI64Attr:$word_immediate_11, UI64Attr:$word_immediate_19_12, UI64Attr:$word_immediate_20);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_immediate_10_1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_1").getValue().getZExtValue();
if (word_immediate_10_1 < 0ULL || word_immediate_10_1 > 1023ULL || word_immediate_10_1 % 1ULL) return emitOpError("invalid word_immediate_10_1");
auto word_immediate_11 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue();
if (word_immediate_11 < 0ULL || word_immediate_11 > 1ULL || word_immediate_11 % 1ULL) return emitOpError("invalid word_immediate_11");
auto word_immediate_19_12 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_19_12").getValue().getZExtValue();
if (word_immediate_19_12 < 0ULL || word_immediate_19_12 > 255ULL || word_immediate_19_12 % 1ULL) return emitOpError("invalid word_immediate_19_12");
auto word_immediate_20 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_20").getValue().getZExtValue();
if (word_immediate_20 < 0ULL || word_immediate_20 > 1ULL || word_immediate_20 % 1ULL) return emitOpError("invalid word_immediate_20");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {111ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_10_1").getValue().getZExtValue() << 21) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_11").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_19_12").getValue().getZExtValue() << 12) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_20").getValue().getZExtValue() << 31)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_jalr : Op<Machine, "jalr"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {103ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_delay : Op<Machine, "delay"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_cycles);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_cycles = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_cycles").getValue().getZExtValue();
if (word_cycles < 0ULL || word_cycles > 4095ULL || word_cycles % 1ULL) return emitOpError("invalid word_cycles");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {4199ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_cycles").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_lui : Op<Machine, "lui"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_upper_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_upper_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_upper_immediate").getValue().getZExtValue();
if (word_upper_immediate < 0ULL || word_upper_immediate > 1048575ULL || word_upper_immediate % 1ULL) return emitOpError("invalid word_upper_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {55ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_upper_immediate").getValue().getZExtValue() << 12)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_auipc : Op<Machine, "auipc"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_upper_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_upper_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_upper_immediate").getValue().getZExtValue();
if (word_upper_immediate < 0ULL || word_upper_immediate > 1048575ULL || word_upper_immediate % 1ULL) return emitOpError("invalid word_upper_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {23ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_upper_immediate").getValue().getZExtValue() << 12)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_csrrw : Op<Machine, "csrrw"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_csr);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_csr = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue();
if (word_csr < 0ULL || word_csr > 4095ULL || word_csr % 1ULL) return emitOpError("invalid word_csr");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {4211ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_csrrs : Op<Machine, "csrrs"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_csr);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_csr = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue();
if (word_csr < 0ULL || word_csr > 4095ULL || word_csr % 1ULL) return emitOpError("invalid word_csr");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {8307ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_csrrc : Op<Machine, "csrrc"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_csr);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_csr = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue();
if (word_csr < 0ULL || word_csr > 4095ULL || word_csr % 1ULL) return emitOpError("invalid word_csr");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {12403ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_csrrwi : Op<Machine, "csrrwi"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_immediate, UI64Attr:$word_csr);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 31ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
auto word_csr = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue();
if (word_csr < 0ULL || word_csr > 4095ULL || word_csr % 1ULL) return emitOpError("invalid word_csr");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {20595ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_csrrsi : Op<Machine, "csrrsi"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_immediate, UI64Attr:$word_csr);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 31ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
auto word_csr = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue();
if (word_csr < 0ULL || word_csr > 4095ULL || word_csr % 1ULL) return emitOpError("invalid word_csr");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {24691ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_csrrci : Op<Machine, "csrrci"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_immediate, UI64Attr:$word_csr);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 31ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
auto word_csr = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue();
if (word_csr < 0ULL || word_csr > 4095ULL || word_csr % 1ULL) return emitOpError("invalid word_csr");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {28787ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_csr").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_ecall : Op<Machine, "ecall"> {
  let arguments = (ins Optional<State>:$before);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {115ULL}; } }];
  let hasVerifier = 1;
}
def Op_Inst_ebreak : Op<Machine, "ebreak"> {
  let arguments = (ins Optional<State>:$before);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {1048691ULL}; } }];
  let hasVerifier = 1;
}
def Op_Inst_fence : Op<Machine, "fence"> {
  let arguments = (ins Optional<State>:$before);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {15ULL}; } }];
  let hasVerifier = 1;
}
def Op_Inst_lb : Op<Machine, "lb"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {3ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_lh : Op<Machine, "lh"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {4099ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_lw : Op<Machine, "lw"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {8195ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_lbu : Op<Machine, "lbu"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {16387ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_lhu : Op<Machine, "lhu"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rd, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rd = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue();
if (word_rd < 0ULL || word_rd > 31ULL || word_rd % 1ULL) return emitOpError("invalid word_rd");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {20483ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rd").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_seld : Op<Machine, "seld"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_scale_register, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_scale_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue();
if (word_scale_register < 0ULL || word_scale_register > 31ULL || word_scale_register % 1ULL) return emitOpError("invalid word_scale_register");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {24579ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_seli : Op<Machine, "seli"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_scale_register, UI64Attr:$word_scale_bits);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_scale_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue();
if (word_scale_register < 0ULL || word_scale_register > 31ULL || word_scale_register % 1ULL) return emitOpError("invalid word_scale_register");
auto word_scale_bits = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_bits").getValue().getZExtValue();
if (word_scale_bits < 0ULL || word_scale_bits > 255ULL || word_scale_bits % 1ULL) return emitOpError("invalid word_scale_bits");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {28675ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_bits").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_sb : Op<Machine, "sb"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_low, UI64Attr:$word_immediate_high);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_low = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_low").getValue().getZExtValue();
if (word_immediate_low < 0ULL || word_immediate_low > 31ULL || word_immediate_low % 1ULL) return emitOpError("invalid word_immediate_low");
auto word_immediate_high = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_high").getValue().getZExtValue();
if (word_immediate_high < 0ULL || word_immediate_high > 127ULL || word_immediate_high % 1ULL) return emitOpError("invalid word_immediate_high");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {35ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_low").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_high").getValue().getZExtValue() << 25)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_sh : Op<Machine, "sh"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_low, UI64Attr:$word_immediate_high);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_low = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_low").getValue().getZExtValue();
if (word_immediate_low < 0ULL || word_immediate_low > 31ULL || word_immediate_low % 1ULL) return emitOpError("invalid word_immediate_low");
auto word_immediate_high = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_high").getValue().getZExtValue();
if (word_immediate_high < 0ULL || word_immediate_high > 127ULL || word_immediate_high % 1ULL) return emitOpError("invalid word_immediate_high");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {4131ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_low").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_high").getValue().getZExtValue() << 25)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_sw : Op<Machine, "sw"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_rs1, UI64Attr:$word_rs2, UI64Attr:$word_immediate_low, UI64Attr:$word_immediate_high);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_rs2 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue();
if (word_rs2 < 0ULL || word_rs2 > 31ULL || word_rs2 % 1ULL) return emitOpError("invalid word_rs2");
auto word_immediate_low = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_low").getValue().getZExtValue();
if (word_immediate_low < 0ULL || word_immediate_low > 31ULL || word_immediate_low % 1ULL) return emitOpError("invalid word_immediate_low");
auto word_immediate_high = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_high").getValue().getZExtValue();
if (word_immediate_high < 0ULL || word_immediate_high > 127ULL || word_immediate_high % 1ULL) return emitOpError("invalid word_immediate_high");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {8227ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs2").getValue().getZExtValue() << 20) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_low").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate_high").getValue().getZExtValue() << 25)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vload : Op<Machine, "vload"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {7ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vstore : Op<Machine, "vstore"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_source, UI64Attr:$word_rs1, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
auto word_rs1 = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue();
if (word_rs1 < 0ULL || word_rs1 > 31ULL || word_rs1 % 1ULL) return emitOpError("invalid word_rs1");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 4095ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {8199ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rs1").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_dma_load_any : Op<Machine, "dma_load_any"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_local_address_register, UI64Attr:$word_channel, UI64Attr:$word_host_address_register, UI64Attr:$word_size_register);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_local_address_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_local_address_register").getValue().getZExtValue();
if (word_local_address_register < 0ULL || word_local_address_register > 31ULL || word_local_address_register % 1ULL) return emitOpError("invalid word_local_address_register");
auto word_channel = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_channel").getValue().getZExtValue();
if (word_channel < 0ULL || word_channel > 7ULL || word_channel % 1ULL) return emitOpError("invalid word_channel");
auto word_host_address_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_host_address_register").getValue().getZExtValue();
if (word_host_address_register < 0ULL || word_host_address_register > 31ULL || word_host_address_register % 1ULL) return emitOpError("invalid word_host_address_register");
auto word_size_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_size_register").getValue().getZExtValue();
if (word_size_register < 0ULL || word_size_register > 31ULL || word_size_register % 1ULL) return emitOpError("invalid word_size_register");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {123ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_local_address_register").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_channel").getValue().getZExtValue() << 12) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_host_address_register").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_size_register").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_dma_store_any : Op<Machine, "dma_store_any"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_host_address_register, UI64Attr:$word_channel, UI64Attr:$word_local_address_register, UI64Attr:$word_size_register);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_host_address_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_host_address_register").getValue().getZExtValue();
if (word_host_address_register < 0ULL || word_host_address_register > 31ULL || word_host_address_register % 1ULL) return emitOpError("invalid word_host_address_register");
auto word_channel = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_channel").getValue().getZExtValue();
if (word_channel < 0ULL || word_channel > 7ULL || word_channel % 1ULL) return emitOpError("invalid word_channel");
auto word_local_address_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_local_address_register").getValue().getZExtValue();
if (word_local_address_register < 0ULL || word_local_address_register > 31ULL || word_local_address_register % 1ULL) return emitOpError("invalid word_local_address_register");
auto word_size_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_size_register").getValue().getZExtValue();
if (word_size_register < 0ULL || word_size_register > 31ULL || word_size_register % 1ULL) return emitOpError("invalid word_size_register");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {33554555ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_host_address_register").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_channel").getValue().getZExtValue() << 12) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_local_address_register").getValue().getZExtValue() << 15) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_size_register").getValue().getZExtValue() << 20)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_dma_config_any : Op<Machine, "dma_config_any"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_channel, UI64Attr:$word_host_base_register);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_channel = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_channel").getValue().getZExtValue();
if (word_channel < 0ULL || word_channel > 7ULL || word_channel % 1ULL) return emitOpError("invalid word_channel");
auto word_host_base_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_host_base_register").getValue().getZExtValue();
if (word_host_base_register < 0ULL || word_host_base_register > 31ULL || word_host_base_register % 1ULL) return emitOpError("invalid word_host_base_register");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {127ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_channel").getValue().getZExtValue() << 12) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_host_base_register").getValue().getZExtValue() << 15)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_dma_wait_any : Op<Machine, "dma_wait_any"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_channel);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_channel = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_channel").getValue().getZExtValue();
if (word_channel < 0ULL || word_channel > 7ULL || word_channel % 1ULL) return emitOpError("invalid word_channel");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {33554559ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_channel").getValue().getZExtValue() << 12)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpush_w_mxu0 : Op<Machine, "vmatpush_w_mxu0"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_source, UI64Attr:$word_weight_slot);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
auto word_weight_slot = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue();
if (word_weight_slot < 0ULL || word_weight_slot > 1ULL || word_weight_slot % 1ULL) return emitOpError("invalid word_weight_slot");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {119ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue() << 7)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpush_afp8_mxu0 : Op<Machine, "vmatpush_afp8_mxu0"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_source, UI64Attr:$word_accumulator);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {67108983ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 7)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpush_abf16_mxu0 : Op<Machine, "vmatpush_abf16_mxu0"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_source, UI64Attr:$word_accumulator);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {134217847ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 7)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpop_fp8_mxu0 : Op<Machine, "vmatpop_fp8_mxu0"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_scale_register, UI64Attr:$word_accumulator);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_scale_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue();
if (word_scale_register < 0ULL || word_scale_register > 31ULL || word_scale_register % 1ULL) return emitOpError("invalid word_scale_register");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {201326711ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpop_bf16_mxu0 : Op<Machine, "vmatpop_bf16_mxu0"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_accumulator);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {268435575ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatmul_mxu0 : Op<Machine, "vmatmul_mxu0"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_activation, UI64Attr:$word_accumulator, UI64Attr:$word_weight_slot);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_activation = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_activation").getValue().getZExtValue();
if (word_activation < 0ULL || word_activation > 63ULL || word_activation % 1ULL) return emitOpError("invalid word_activation");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
auto word_weight_slot = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue();
if (word_weight_slot < 0ULL || word_weight_slot > 1ULL || word_weight_slot % 1ULL) return emitOpError("invalid word_weight_slot");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {335544439ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_activation").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatmul_acc_mxu0 : Op<Machine, "vmatmul_acc_mxu0"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_activation, UI64Attr:$word_accumulator, UI64Attr:$word_weight_slot);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_activation = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_activation").getValue().getZExtValue();
if (word_activation < 0ULL || word_activation > 63ULL || word_activation % 1ULL) return emitOpError("invalid word_activation");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
auto word_weight_slot = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue();
if (word_weight_slot < 0ULL || word_weight_slot > 1ULL || word_weight_slot % 1ULL) return emitOpError("invalid word_weight_slot");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {402653303ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_activation").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpush_w_mxu1 : Op<Machine, "vmatpush_w_mxu1"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_source, UI64Attr:$word_weight_slot);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
auto word_weight_slot = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue();
if (word_weight_slot < 0ULL || word_weight_slot > 1ULL || word_weight_slot % 1ULL) return emitOpError("invalid word_weight_slot");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {33554551ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue() << 7)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpush_afp8_mxu1 : Op<Machine, "vmatpush_afp8_mxu1"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_source, UI64Attr:$word_accumulator);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {100663415ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 7)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpush_abf16_mxu1 : Op<Machine, "vmatpush_abf16_mxu1"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_source, UI64Attr:$word_accumulator);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {167772279ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 7)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpop_fp8_mxu1 : Op<Machine, "vmatpop_fp8_mxu1"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_scale_register, UI64Attr:$word_accumulator);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_scale_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue();
if (word_scale_register < 0ULL || word_scale_register > 31ULL || word_scale_register % 1ULL) return emitOpError("invalid word_scale_register");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {234881143ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatpop_bf16_mxu1 : Op<Machine, "vmatpop_bf16_mxu1"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_accumulator);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {301990007ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatmul_mxu1 : Op<Machine, "vmatmul_mxu1"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_activation, UI64Attr:$word_accumulator, UI64Attr:$word_weight_slot);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_activation = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_activation").getValue().getZExtValue();
if (word_activation < 0ULL || word_activation > 63ULL || word_activation % 1ULL) return emitOpError("invalid word_activation");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
auto word_weight_slot = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue();
if (word_weight_slot < 0ULL || word_weight_slot > 1ULL || word_weight_slot % 1ULL) return emitOpError("invalid word_weight_slot");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {369098871ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_activation").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmatmul_acc_mxu1 : Op<Machine, "vmatmul_acc_mxu1"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_activation, UI64Attr:$word_accumulator, UI64Attr:$word_weight_slot);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_activation = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_activation").getValue().getZExtValue();
if (word_activation < 0ULL || word_activation > 63ULL || word_activation % 1ULL) return emitOpError("invalid word_activation");
auto word_accumulator = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue();
if (word_accumulator < 0ULL || word_accumulator > 1ULL || word_accumulator % 1ULL) return emitOpError("invalid word_accumulator");
auto word_weight_slot = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue();
if (word_weight_slot < 0ULL || word_weight_slot > 1ULL || word_weight_slot % 1ULL) return emitOpError("invalid word_weight_slot");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {436207735ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_activation").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_accumulator").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_weight_slot").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vadd_bf16 : Op<Machine, "vadd_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_lhs, UI64Attr:$word_rhs);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_lhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue();
if (word_lhs < 0ULL || word_lhs > 63ULL || word_lhs % 2ULL) return emitOpError("invalid word_lhs");
auto word_rhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue();
if (word_rhs < 0ULL || word_rhs > 63ULL || word_rhs % 2ULL) return emitOpError("invalid word_rhs");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {87ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vsub_bf16 : Op<Machine, "vsub_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_lhs, UI64Attr:$word_rhs);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_lhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue();
if (word_lhs < 0ULL || word_lhs > 63ULL || word_lhs % 2ULL) return emitOpError("invalid word_lhs");
auto word_rhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue();
if (word_rhs < 0ULL || word_rhs > 63ULL || word_rhs % 2ULL) return emitOpError("invalid word_rhs");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {67108951ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmul_bf16 : Op<Machine, "vmul_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_lhs, UI64Attr:$word_rhs);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_lhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue();
if (word_lhs < 0ULL || word_lhs > 63ULL || word_lhs % 2ULL) return emitOpError("invalid word_lhs");
auto word_rhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue();
if (word_rhs < 0ULL || word_rhs > 63ULL || word_rhs % 2ULL) return emitOpError("invalid word_rhs");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {100663383ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmin_bf16 : Op<Machine, "vmin_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_lhs, UI64Attr:$word_rhs);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_lhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue();
if (word_lhs < 0ULL || word_lhs > 63ULL || word_lhs % 2ULL) return emitOpError("invalid word_lhs");
auto word_rhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue();
if (word_rhs < 0ULL || word_rhs > 63ULL || word_rhs % 2ULL) return emitOpError("invalid word_rhs");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {134217815ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmax_bf16 : Op<Machine, "vmax_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_lhs, UI64Attr:$word_rhs);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_lhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue();
if (word_lhs < 0ULL || word_lhs > 63ULL || word_lhs % 2ULL) return emitOpError("invalid word_lhs");
auto word_rhs = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue();
if (word_rhs < 0ULL || word_rhs > 63ULL || word_rhs % 2ULL) return emitOpError("invalid word_rhs");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {201326679ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_lhs").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_rhs").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vredsum_bf16 : Op<Machine, "vredsum_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {33554519ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vredmin_bf16 : Op<Machine, "vredmin_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {167772247ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vredmax_bf16 : Op<Machine, "vredmax_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {234881111ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vredsum_row_bf16 : Op<Machine, "vredsum_row_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {1107296343ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vredmin_row_bf16 : Op<Machine, "vredmin_row_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {1207959639ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vredmax_row_bf16 : Op<Machine, "vredmax_row_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {1275068503ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vmov : Op<Machine, "vmov"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2147483735ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vrecip_bf16 : Op<Machine, "vrecip_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2181038167ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vexp : Op<Machine, "vexp"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2214592599ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vexp2 : Op<Machine, "vexp2"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2248147031ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vsquare_bf16 : Op<Machine, "vsquare_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2348810327ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vcube_bf16 : Op<Machine, "vcube_bf16"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2382364759ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vfp8pack : Op<Machine, "vfp8pack"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_scale_register, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_scale_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue();
if (word_scale_register < 0ULL || word_scale_register > 31ULL || word_scale_register % 1ULL) return emitOpError("invalid word_scale_register");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2281701463ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vfp8unpack : Op<Machine, "vfp8unpack"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_scale_register, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_scale_register = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue();
if (word_scale_register < 0ULL || word_scale_register > 31ULL || word_scale_register % 1ULL) return emitOpError("invalid word_scale_register");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2315255895ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_scale_register").getValue().getZExtValue() << 13) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 19)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vrelu : Op<Machine, "vrelu"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2415919191ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vsin : Op<Machine, "vsin"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2449473623ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vcos : Op<Machine, "vcos"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2483028055ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vtanh : Op<Machine, "vtanh"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2516582487ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vlog2 : Op<Machine, "vlog2"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2550136919ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vsqrt : Op<Machine, "vsqrt"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 2ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {2583691351ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vli_all : Op<Machine, "vli_all"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 65535ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {95ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 16)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vli_row : Op<Machine, "vli_row"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 2ULL) return emitOpError("invalid word_destination");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 65535ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {8287ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 16)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vli_col : Op<Machine, "vli_col"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 65535ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {16479ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 16)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vli_one : Op<Machine, "vli_one"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_immediate);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_immediate = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue();
if (word_immediate < 0ULL || word_immediate > 65535ULL || word_immediate % 1ULL) return emitOpError("invalid word_immediate");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {24671ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_immediate").getValue().getZExtValue() << 16)}; } }];
  let hasVerifier = 1;
}
def Op_Inst_vtrpose_xlu : Op<Machine, "vtrpose_xlu"> {
  let arguments = (ins Optional<State>:$before, UI64Attr:$word_destination, UI64Attr:$word_source);
  let results = (outs Optional<State>:$after);
  let extraClassDeclaration = [{ ::mlir::LogicalResult verifyFields(); llvm::SmallVector<uint64_t> encodeWords(); }];
  let extraClassDefinition = [{ ::mlir::LogicalResult $cppClass::verifyFields() {
auto word_destination = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue();
if (word_destination < 0ULL || word_destination > 63ULL || word_destination % 1ULL) return emitOpError("invalid word_destination");
auto word_source = (*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue();
if (word_source < 0ULL || word_source > 63ULL || word_source % 1ULL) return emitOpError("invalid word_source");
return ::mlir::success(); }
llvm::SmallVector<uint64_t> $cppClass::encodeWords() { return {107ULL | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_destination").getValue().getZExtValue() << 7) | ((*this)->getAttrOfType<::mlir::IntegerAttr>("word_source").getValue().getZExtValue() << 13)}; } }];
  let hasVerifier = 1;
}
