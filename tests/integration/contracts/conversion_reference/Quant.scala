package gemmini
object EmitQ extends App {
 import Arithmetic._
 def build: MxRequantizer[MxFloat] = {
  val c=GemminiMxFPConfigs.standaloneMxFPConfig
  val q=c.requantizer.get
  val sm=c.scale_mem.get
  val pe=MxFloat.peConfig(c.spatialArrayInputType,c.spatialArrayWeightType)
  val lut=c.lut.map(_.restrictedTo(pe.actFormats))
  println(s"widths: ${c.sp_width} ${c.sp_width_projected} ${c.sp_bank_entries} banks: ${c.sp_banks} scale: ${sm.ScaleMemWriteDataWidth} ${sm.ScaleMemWriteAddrWidth} ${sm.addrBits-1}")
  new MxRequantizer(sp_data_width=c.sp_width,sp_addr_width=chisel3.util.log2Ceil(c.sp_bank_entries),
    scaleMem_data_width=sm.ScaleMemWriteDataWidth,scaleMem_addr_width=sm.ScaleMemWriteAddrWidth,
    scaleMemActWriteAddrWidth=sm.addrBits-1, scaleSize=c.scaleSize,scaleMembasewrite=0,lutConfig=lut,
    sp_bank_entries=c.sp_bank_entries,sp_banks=c.sp_banks,sp_width=c.sp_width,
    sp_width_projected=c.sp_width_projected, iterator_bitwidth=16,meshColumns=c.meshColumns,
    tileColumns=c.tileColumns,accType=c.accType,weightStorageType=c.weightStorageType,config=q,
    flexScales=c.mx_flex_scales,fp6Direct=c.mx_fp6_direct)
 }
 val fir=circt.stage.ChiselStage.emitCHIRRTL(build)
 java.nio.file.Files.writeString(java.nio.file.Paths.get("MxRequantizer.fir"),fir)
}
