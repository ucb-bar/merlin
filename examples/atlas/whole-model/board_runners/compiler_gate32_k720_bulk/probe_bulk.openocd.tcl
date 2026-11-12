# Guarded 32-byte bulk OpenOCD transport probe. Writes back identical saved bytes.
# Run before the 72,712-byte K720 bulk runner on an unqualified USB/JTAG path.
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
set probe_address 0x20084000
set probe_bytes 32
set backup_path ""
set host_may_be_halted 0
set touched 0
set backup_verified 0
set original_words {}
set result [catch {
  set script_dir [file dirname [file normalize [info script]]]
  if {[info exists ::env(ATLAS_RUN_SCRATCH_DIR)]} {
    set scratch_base $::env(ATLAS_RUN_SCRATCH_DIR)
    if {[string index $scratch_base 0] ne "/"} { error "scratch path must be absolute" }
  } else {
    set scratch_base [file join $script_dir .tmp]
  }
  file mkdir $scratch_base
  set run_dir [file join $scratch_base "bulk-probe-[clock seconds]-[pid]"]
  if {[file exists $run_dir]} { error "refusing to reuse run directory $run_dir" }
  file mkdir $run_dir
  set backup_path [file join $run_dir probe-before.bin]
  echo "BACKUP_DIR=$run_dir"

  init
  set host_may_be_halted 1
  halt
  set misa_line [reg misa]
  if {![string match *0x800000000034112d* $misa_line]} { error "unexpected host MISA: $misa_line" }
  mww 0x00040018 0
  checkhex EXEC_STOP [readhex 0x00040018] 00000000
  set prior_status [readhex 0x00040008]
  if {$prior_status ne "00000001" && $prior_status ne "00000005"} {
    error "unexpected Atlas status $prior_status"
  }
  for {set i 0} {$i < 8} {incr i} {
    lappend original_words [readhex [expr {$probe_address + 4*$i}]]
  }
  dump_image $backup_path $probe_address $probe_bytes
  if {![file isfile $backup_path] || [file size $backup_path] != $probe_bytes} {
    error "probe backup missing or truncated"
  }
  verify_image $backup_path $probe_address bin
  set backup_verified 1
  echo "PROBE_BACKUP_VERIFIED=$probe_bytes BYTES"

  # This writes the exact saved bytes back to their original addresses.
  set touched 1
  load_image $backup_path $probe_address bin
  verify_image $backup_path $probe_address bin
  echo "BULK_TRANSPORT_VERIFIED=$probe_bytes BYTES"
} failure]

set stop_rc 0
set stop_failure ""
if {$host_may_be_halted} {
  set stop_rc [catch {
    mww 0x00040018 0
    checkhex EXEC_CLEANUP [readhex 0x00040018] 00000000
  } stop_failure]
}
set restore_rc 0
set restore_failure ""
set fallback_used 0
if {$touched} {
  if {$backup_verified && !$stop_rc} {
    set restore_rc [catch {
      load_image $backup_path $probe_address bin
      verify_image $backup_path $probe_address bin
    } restore_failure]
    if {$restore_rc} {
      set fallback_used 1
      set restore_rc [catch {
        for {set i 0} {$i < 8} {incr i} {
          mww [expr {$probe_address + 4*$i}] 0x[lindex $original_words $i]
        }
        for {set i 0} {$i < 8} {incr i} {
          checkhex RESTORE_WORD_$i [readhex [expr {$probe_address + 4*$i}]] [lindex $original_words $i]
        }
      } restore_failure]
    }
    if {!$restore_rc} { echo "PROBE_RESTORED=$probe_bytes BYTES FALLBACK=$fallback_used" }
  } else {
    set restore_rc 1
    set restore_failure "probe dirty without verified backup or stop"
  }
}
set resume_rc 0
set resume_failure ""
if {$host_may_be_halted && !$stop_rc && !$restore_rc} {
  set resume_rc [catch {resume} resume_failure]
  echo "HOST_RESUME_RC=$resume_rc $resume_failure"
} elseif {$host_may_be_halted} {
  echo "HOST_HELD_HALTED_FOR_RECOVERY=1 BACKUP=$backup_path"
}
if {$result || $stop_rc || $restore_rc || $resume_rc} {
  echo "RUN_RESULT=FAIL CASE=bulk_transport_probe $failure $stop_failure $restore_failure"
} else {
  echo "RUN_RESULT=PASS CASE=bulk_transport_probe BYTES=$probe_bytes"
}
shutdown
