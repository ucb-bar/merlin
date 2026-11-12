# Generated for source-derived, registered-compiler gate32 K720; no flash/reset.
# Backup files remain on the OpenOCD host for recovery. Do not auto-retry a FAIL.
proc readhex {address} {
  set line [mdw $address 1]
  if {![regexp {:[[:space:]]*([0-9a-fA-F]+)} $line whole hex]} {
    error "could not parse mdw at $address: $line"
  }
  return [string tolower $hex]
}
proc checkhex {label actual expected} {
  if {$actual ne $expected} { error "$label mismatch: got $actual expected $expected" }
}
proc sha_file {path} {
  set line [exec sha256sum -- $path]
  if {![regexp {^([0-9a-f]{64})[[:space:]]} $line whole digest]} {
    error "could not parse sha256sum for $path: $line"
  }
  return $digest
}
proc check_asset {path bytes digest} {
  if {![file isfile $path] || [file size $path] != $bytes} {
    error "missing or wrong-size asset: $path"
  }
  set actual [sha_file $path]
  if {$actual ne $digest} { error "asset SHA-256 mismatch: $path got $actual expected $digest" }
}

set case_name "compiler_gate32_k720_profiled_bulk"
set asset_dir [file dirname [file normalize [info script]]]
set vmem_input [file join $asset_dir vmem-input.bin]
set vmem_expected [file join $asset_dir vmem-expected.bin]
set program [file join $asset_dir imem-program.bin]
set vmem_input_sha "46fe932895b955483751b0eb87949ba4eac2b3b1fafce2da43cbecae8cde38b9"
set vmem_expected_sha "ad67b3d7c7c74adb2150292f1ec9a9e40398d48442e9078bcae10eb358f249c8"
set program_sha "179c2211dc2782edfa8e6ed28cadf342aa62e5bb0ac3e0de47c3bea0c481f023"
set model_receipt_sha "65d7ea46f220647fb3857b8896e90da491cc6c4850643d51c4fc7f808d1d0fa7"
set model_cycles 3582
set model_instret 589
set profile_cycles 1
set vmem_guard_address 0x20083ffc
set vmem_input_address 0x20084000
set vmem_guard_after_address 0x20095c00
set vmem_save_bytes 72712
set vmem_payload_bytes 72704
set imem_address 0x00020000
set imem_bytes 2360
set run_dir ""
set vm_backup ""
set im_backup ""
set host_may_be_halted 0
set atlas_may_be_running 0
set vm_saved 0
set im_saved 0
set vm_touched 0
set im_touched 0

set result [catch {
  # Check exact compiler/source-derived assets before opening JTAG.
  check_asset $vmem_input $vmem_payload_bytes $vmem_input_sha
  check_asset $vmem_expected $vmem_payload_bytes $vmem_expected_sha
  check_asset $program $imem_bytes $program_sha
  echo "ASSETS_VERIFIED INPUT=$vmem_input_sha EXPECTED=$vmem_expected_sha PROGRAM=$program_sha MODEL_RECEIPT=$model_receipt_sha"
  if {[info exists ::env(ATLAS_RUN_SCRATCH_DIR)]} {
    set scratch_base $::env(ATLAS_RUN_SCRATCH_DIR)
    if {[string index $scratch_base 0] ne "/"} { error "scratch path must be absolute" }
  } else {
    set scratch_base [file join $asset_dir .tmp]
  }
  file mkdir $scratch_base
  set run_dir [file join $scratch_base "gate-k720-profiled-[clock seconds]-[pid]"]
  if {[file exists $run_dir]} { error "refusing to reuse run directory $run_dir" }
  file mkdir $run_dir
  set vm_backup [file join $run_dir vmem-before.bin]
  set im_backup [file join $run_dir imem-before.bin]
  echo "BACKUP_DIR=$run_dir"

  init
  set host_may_be_halted 1
  halt
  set misa_line [reg misa]
  if {![string match *0x800000000034112d* $misa_line]} {
    error "unexpected host MISA: $misa_line"
  }
  echo "HOST_MISA=$misa_line"
  mww 0x00040018 0
  checkhex EXEC_STOP [readhex 0x00040018] 00000000
  set prior_status [readhex 0x00040008]
  if {$prior_status ne "00000001" && $prior_status ne "00000005"} {
    error "unexpected prior Atlas halt status $prior_status"
  }
  echo "STATUS_BEFORE=$prior_status"
  mww 0x00040010 0
  mww 0x00040014 0
  mww 0x00040004 0
  checkhex DBG0_CLEARED [readhex 0x00040010] 00000000
  checkhex DBG1_CLEARED [readhex 0x00040014] 00000000
  checkhex INSTRET_CLEARED [readhex 0x00040004] 00000000

  set guard_before [readhex $vmem_guard_address]
  set guard_after [readhex $vmem_guard_after_address]
  dump_image $vm_backup $vmem_guard_address $vmem_save_bytes
  if {![file isfile $vm_backup] || [file size $vm_backup] != $vmem_save_bytes} {
    error "VMEM backup missing or truncated"
  }
  verify_image $vm_backup $vmem_guard_address bin
  set vm_saved 1
  echo "VMEM_SAVED_AND_VERIFIED=$vmem_save_bytes SHA256=[sha_file $vm_backup]"
  dump_image $im_backup $imem_address $imem_bytes
  if {![file isfile $im_backup] || [file size $im_backup] != $imem_bytes} {
    error "IMEM backup missing or truncated"
  }
  verify_image $im_backup $imem_address bin
  set im_saved 1
  echo "IMEM_SAVED_AND_VERIFIED=$imem_bytes SHA256=[sha_file $im_backup]"

  # Mark each memory dirty before its first bulk write, including partial failures.
  set vm_touched 1
  load_image $vmem_input $vmem_input_address bin
  verify_image $vmem_input $vmem_input_address bin
  echo "VMEM_INPUT_VERIFIED=$vmem_payload_bytes"
  set im_touched 1
  load_image $program $imem_address bin
  verify_image $program $imem_address bin
  echo "IMEM_PROGRAM_VERIFIED=$imem_bytes"

  set atlas_may_be_running 1
  mww 0x00040018 1
  set finished 0
  for {set attempt 0} {$attempt < 60} {incr attempt} {
    set status [readhex 0x00040008]
    if {$status eq "00000005"} { set finished 1; break }
    if {$status ne "00000000" && $status ne "00000001"} {
      error "unexpected Atlas status $status"
    }
  }
  if {!$finished} { error "$case_name did not ECALL within 60 bounded status reads" }
  checkhex STATUS_ECALL $status 00000005
  checkhex EXEC_AFTER_ECALL [readhex 0x00040018] 00000000
  checkhex PROFILE_COMPLETION_DBG0 [readhex 0x00040010] 00000001
  scan [readhex 0x00040004] %x retired
  echo "ATLAS_INSTRET_RAW=$retired MODEL_INSTRET=$model_instret"
  if {$retired != $model_instret} { error "retired instruction count $retired differs from model $model_instret" }
  if {$profile_cycles} {
    scan [readhex 0x00040014] %x cycles
    if {$cycles < 1 || $cycles > 1000000} { error "invalid in-program cycle delta $cycles" }
    echo "ATLAS_KERNEL_CYCLES=$cycles MODEL_PROFILE_DELTA_REFERENCE=3575 MODEL_TOTAL_CYCLES_REFERENCE=$model_cycles"
  } else {
    echo "BOARD_KERNEL_CYCLES=UNAVAILABLE MODEL_CYCLES_REFERENCE=$model_cycles"
  }
  verify_image $vmem_expected $vmem_input_address bin
  echo "TARGET_WINDOW_MATCHED=$vmem_payload_bytes EXPECTED_SHA256=$vmem_expected_sha"
  checkhex GUARD_BEFORE [readhex $vmem_guard_address] $guard_before
  checkhex GUARD_AFTER [readhex $vmem_guard_after_address] $guard_after
  echo "GUARDS_MATCHED=2 WORDS"
  mww 0x00040018 0
  checkhex EXEC_FINAL [readhex 0x00040018] 00000000
  set atlas_may_be_running 0
} failure]

set stop_rc 0
set stop_failure ""
if {$atlas_may_be_running} {
  set stop_rc [catch {
    mww 0x00040018 0
    checkhex EXEC_CLEANUP [readhex 0x00040018] 00000000
  } stop_failure]
  echo "ATLAS_STOP_CLEANUP_RC=$stop_rc $stop_failure"
}
set vm_restore_rc 0
set vm_restore_failure ""
if {$vm_touched} {
  if {$vm_saved && !$stop_rc} {
    set vm_restore_rc [catch {
      load_image $vm_backup $vmem_guard_address bin
      verify_image $vm_backup $vmem_guard_address bin
      echo "VMEM_RESTORED=$vmem_save_bytes BYTES SHA256=[sha_file $vm_backup]"
    } vm_restore_failure]
  } else {
    set vm_restore_rc 1
    set vm_restore_failure "VMEM dirty without verified backup or Atlas stop"
  }
}
set im_restore_rc 0
set im_restore_failure ""
if {$im_touched} {
  if {$im_saved && !$stop_rc} {
    set im_restore_rc [catch {
      load_image $im_backup $imem_address bin
      verify_image $im_backup $imem_address bin
      echo "IMEM_RESTORED=$imem_bytes BYTES SHA256=[sha_file $im_backup]"
    } im_restore_failure]
  } else {
    set im_restore_rc 1
    set im_restore_failure "IMEM dirty without verified backup or Atlas stop"
  }
}
set resume_rc 0
set resume_failure ""
if {$host_may_be_halted && !$stop_rc && !$vm_restore_rc && !$im_restore_rc} {
  set resume_rc [catch {resume} resume_failure]
  echo "HOST_RESUME_RC=$resume_rc $resume_failure"
} elseif {$host_may_be_halted} {
  echo "HOST_HELD_HALTED_FOR_RECOVERY=1 BACKUP_DIR=$run_dir"
}
if {$result || $stop_rc || $vm_restore_rc || $im_restore_rc || $resume_rc} {
  echo "RUN_RESULT=FAIL CASE=$case_name $failure $stop_failure $vm_restore_failure $im_restore_failure"
} else {
  echo "RUN_RESULT=PASS CASE=$case_name VMEM=$vmem_save_bytes IMEM=$imem_bytes BACKUP_DIR=$run_dir"
}
shutdown
