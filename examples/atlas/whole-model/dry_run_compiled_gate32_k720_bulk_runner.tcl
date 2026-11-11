# Byte-level offline OpenOCD stub. Never opens USB or JTAG.
if {[llength $argv] != 2} { error "expected scenario and generated runner path" }
set scenario [lindex $argv 0]
set runner [lindex $argv 1]
if {$scenario ni {pass wrong_misa wrong_status counter_zero profile_zero profile_missing_completion output_corrupt timeout stage_partial backup_verify_failure stop_failure vm_restore_failure im_restore_failure}} {
  error "unknown scenario $scenario"
}
set ::env(ATLAS_RUN_SCRATCH_DIR) [file normalize [file join [file dirname $runner] dryrun-scratch]]
set ::vm_start 0x20083ffc
set ::vm_bytes 72712
set ::im_start 0x00020000
set ::im_bytes [file size [file join [file dirname $runner] imem-program.bin]]
set ::vm_original [string repeat [binary format H* "34125a9e"] [expr {$::vm_bytes / 4}]]
set ::im_original [string repeat [binary format H* "dbac7643"] [expr {$::im_bytes / 4}]]
set ::vm_data $::vm_original
set ::im_data $::im_original
set ::messages {}
set ::resumed 0
set ::started 0
set ::initialised 0
set ::vm_restore_attempted 0
set ::im_restore_attempted 0
array set ::mmio {}
set ::mmio(262152) 1 ;# 0x00040008 status
set ::mmio(262168) 0 ;# 0x00040018 exec
set ::mmio(262148) 0 ;# 0x00040004 instret
set ::mmio(262160) 0 ;# 0x00040010 DBG0
set ::mmio(262164) 0 ;# 0x00040014 DBG1

proc file_bytes {path} {
  set fd [open $path rb]
  fconfigure $fd -translation binary -encoding binary
  set result [read $fd]
  close $fd
  return $result
}
proc write_bytes {path bytes} {
  set fd [open $path wb]
  fconfigure $fd -translation binary -encoding binary
  puts -nonewline $fd $bytes
  close $fd
}
proc read_target {address count} {
  if {$address >= $::vm_start && $address + $count <= $::vm_start + $::vm_bytes} {
    set offset [expr {$address - $::vm_start}]
    return [string range $::vm_data $offset [expr {$offset + $count - 1}]]
  }
  if {$address >= $::im_start && $address + $count <= $::im_start + $::im_bytes} {
    set offset [expr {$address - $::im_start}]
    return [string range $::im_data $offset [expr {$offset + $count - 1}]]
  }
  error "unexpected target read [format 0x%08x $address] count=$count"
}
proc write_target {address bytes} {
  set count [string length $bytes]
  if {$address >= $::vm_start && $address + $count <= $::vm_start + $::vm_bytes} {
    set offset [expr {$address - $::vm_start}]
    set ::vm_data [string replace $::vm_data $offset [expr {$offset + $count - 1}] $bytes]
    return
  }
  if {$address >= $::im_start && $address + $count <= $::im_start + $::im_bytes} {
    set offset [expr {$address - $::im_start}]
    set ::im_data [string replace $::im_data $offset [expr {$offset + $count - 1}] $bytes]
    return
  }
  error "unexpected target write [format 0x%08x $address] count=$count"
}
proc init {} { set ::initialised 1 }
proc halt {} { if {!$::initialised} { error "halt before init" } }
proc resume {} { set ::resumed 1 }
proc shutdown {} {}
proc reg {name} {
  if {$name ne "misa"} { error "unexpected register $name" }
  if {$::scenario eq "wrong_misa"} { return "misa (/64): 0x0" }
  return "misa (/64): 0x800000000034112d"
}
proc mdw {address count} {
  if {$count != 1} { error "only word reads supported" }
  set number [expr {wide($address)}]
  if {[info exists ::mmio($number)]} {
    set value $::mmio($number)
  } else {
    binary scan [read_target $number 4] i value
  }
  return [format "0x%08x: %08x" $number [expr {$value & 0xffffffff}]]
}
proc mww {address value} {
  set number [expr {wide($address)}]
  set word [expr {wide($value) & 0xffffffff}]
  if {$number ni {262148 262160 262164 262168}} { error "unexpected MMIO write [format 0x%08x $number]" }
  if {$::started && $::scenario eq "stop_failure" && $number == 262168 && $word == 0} {
    error "simulated Atlas stop failure"
  }
  set ::mmio($number) $word
  if {$number != 262168} { return }
  if {$word == 0} {
    if {!$::started && $::scenario eq "wrong_status"} { set ::mmio(262152) 9; return }
    if {$::mmio(262152) != 5} { set ::mmio(262152) 1 }
    return
  }
  if {$word != 1} { error "unexpected Atlas exec control $word" }
  set ::started 1
  if {$::scenario eq "timeout"} { set ::mmio(262152) 1; return }
  set expected [file_bytes $::vmem_expected]
  write_target $::vmem_input_address $expected
  if {$::scenario eq "output_corrupt"} {
    set byte [binary format H* "00"]
    write_target [expr {$::vmem_input_address + $::vmem_payload_bytes - 1}] $byte
  }
  set ::mmio(262148) [expr {$::scenario eq "counter_zero" ? 0 : $::model_instret}]
  if {$::profile_cycles} {
    set ::mmio(262160) [expr {$::scenario eq "profile_missing_completion" ? 0 : 1}]
    set ::mmio(262164) [expr {$::scenario eq "profile_zero" ? 0 : 3575}]
  }
  set ::mmio(262152) 5
  set ::mmio(262168) 0
}
proc dump_image {path address count} {
  if {$address != $::vm_start && $address != $::im_start} { error "unexpected dump start" }
  if {$address == $::vm_start && $count != $::vm_bytes} { error "unexpected VMEM dump size" }
  if {$address == $::im_start && $count != $::im_bytes} { error "unexpected IMEM dump size" }
  write_bytes $path [read_target $address $count]
}
proc load_image {path address type} {
  if {$type ne "bin"} { error "load_image must be binary" }
  set bytes [file_bytes $path]
  if {[file tail $path] eq "vmem-before.bin"} { set ::vm_restore_attempted 1 }
  if {[file tail $path] eq "imem-before.bin"} { set ::im_restore_attempted 1 }
  if {$::scenario eq "vm_restore_failure" && [file tail $path] eq "vmem-before.bin"} {
    error "simulated VMEM restore failure"
  }
  if {$::scenario eq "im_restore_failure" && [file tail $path] eq "imem-before.bin"} {
    error "simulated IMEM restore failure"
  }
  if {$::scenario eq "stage_partial" && [file tail $path] eq "vmem-input.bin"} {
    write_target $address [string range $bytes 0 511]
    error "simulated partial VMEM staging failure"
  }
  write_target $address $bytes
}
proc verify_image {path address type} {
  if {$type ne "bin"} { error "verify_image must be binary" }
  if {$::scenario eq "backup_verify_failure" && [file tail $path] eq "vmem-before.bin"} {
    error "simulated prewrite backup verification failure"
  }
  set expected [file_bytes $path]
  set observed [read_target $address [string length $expected]]
  if {$observed ne $expected} { error "simulated binary verification mismatch in [file tail $path]" }
}
proc echo {message} {
  lappend ::messages $message
  if {[string match "RUN_RESULT=*" $message] || [string match "VMEM_RESTORED=*" $message] ||
      [string match "IMEM_RESTORED=*" $message] || [string match "HOST_RESUME_RC=*" $message] ||
      [string match "HOST_HELD_HALTED_FOR_RECOVERY=*" $message]} {
    puts $message
  }
}

source $runner
set expected_result [expr {$scenario eq "pass" ? "RUN_RESULT=PASS*" : "RUN_RESULT=FAIL*"}]
set result_lines [lsearch -all -inline -glob $::messages $expected_result]
if {[llength $result_lines] != 1} { error "unexpected result for $scenario: $result_lines" }
set result_line [lindex $result_lines 0]
foreach {scenario_name error_text} {
  wrong_misa "unexpected host MISA"
  wrong_status "unexpected prior Atlas halt status"
  counter_zero "retired instruction count 0"
  profile_zero "invalid in-program cycle delta 0"
  profile_missing_completion "PROFILE_COMPLETION_DBG0 mismatch"
  output_corrupt "verification mismatch"
  timeout "did not ECALL"
  stage_partial "partial VMEM staging failure"
  backup_verify_failure "prewrite backup verification failure"
  stop_failure "Atlas stop failure"
  vm_restore_failure "VMEM restore failure"
  im_restore_failure "IMEM restore failure"
} {
  if {$scenario eq $scenario_name && ![string match "*$error_text*" $result_line]} {
    error "$scenario did not reach expected check: $result_line"
  }
}
set safe [expr {$scenario ni {stop_failure vm_restore_failure im_restore_failure}}]
if {$safe} {
  if {!$::resumed} { error "safe cleanup did not resume host" }
  if {$::vm_data ne $::vm_original || $::im_data ne $::im_original} {
    error "safe cleanup failed to restore original target memory"
  }
} elseif {$::resumed || ![llength [lsearch -all -glob $::messages "HOST_HELD_HALTED_FOR_RECOVERY=1*"]]} {
  error "unsafe cleanup resumed host or failed to report recovery hold"
}
if {$scenario eq "stop_failure" && ($::vm_restore_attempted || $::im_restore_attempted)} {
  error "stop failure attempted unsafe memory restore"
}
if {$scenario eq "vm_restore_failure" && !$::im_restore_attempted} {
  error "VMEM restore failure skipped independent IMEM restore"
}
if {$scenario eq "im_restore_failure" && !$::vm_restore_attempted} {
  error "IMEM restore failure skipped independent VMEM restore"
}
if {$scenario in {wrong_misa wrong_status backup_verify_failure} && ($::vm_restore_attempted || $::im_restore_attempted)} {
  error "prewrite failure attempted unnecessary restore"
}
puts "DRY_RUN_PASS case=$::case_name scenario=$scenario vm_bytes=$::vm_bytes im_bytes=$::im_bytes"
