# In-memory 32-byte transport probe fault injection; no USB or JTAG.
if {[llength $argv] != 2} { error "expected scenario and probe path" }
set scenario [lindex $argv 0]
set probe [lindex $argv 1]
if {$scenario ni {pass wrong_misa backup_failure load_partial bulk_restore_failure fallback_failure}} {
  error "unknown scenario $scenario"
}
if {![info exists ::env(ATLAS_RUN_SCRATCH_DIR)]} {
  error "ATLAS_RUN_SCRATCH_DIR must point to the task .tmp for the dry-run"
}
if {[string index $::env(ATLAS_RUN_SCRATCH_DIR) 0] ne "/"} {
  error "dry-run scratch path must be absolute"
}
set ::address 0x20084000
set ::original [binary format H* "0123456789abcdef00112233445566778899aabbccddeeffdeadbeef5a5aa5a5"]
set ::memory $::original
set ::mmio_exec 0
set ::mmio_status 1
set ::resumed 0
set ::load_count 0
set ::messages {}
proc file_bytes {path} {
  set fd [open $path rb]
  fconfigure $fd -translation binary -encoding binary
  set bytes [read $fd]
  close $fd
  return $bytes
}
proc write_bytes {path bytes} {
  set fd [open $path wb]
  fconfigure $fd -translation binary -encoding binary
  puts -nonewline $fd $bytes
  close $fd
}
proc init {} {}
proc halt {} {}
proc resume {} { set ::resumed 1 }
proc shutdown {} {}
proc reg {name} {
  if {$name ne "misa"} { error "unexpected register $name" }
  if {$::scenario eq "wrong_misa"} { return "misa (/64): 0x0" }
  return "misa (/64): 0x800000000034112d"
}
proc mdw {address count} {
  if {$count != 1} { error "only word reads" }
  set n [expr {wide($address)}]
  if {$n == 0x00040018} { set value $::mmio_exec
  } elseif {$n == 0x00040008} { set value $::mmio_status
  } elseif {$n >= $::address && $n + 4 <= $::address + 32} {
    binary scan [string range $::memory [expr {$n - $::address}] [expr {$n - $::address + 3}]] i value
  } else { error "unexpected read address $n" }
  return [format "0x%08x: %08x" $n [expr {$value & 0xffffffff}]]
}
proc mww {address value} {
  set n [expr {wide($address)}]
  if {$n == 0x00040018} { set ::mmio_exec [expr {wide($value)}]; return }
  if {$n < $::address || $n + 4 > $::address + 32} { error "unexpected write address $n" }
  if {$::scenario eq "fallback_failure"} { error "simulated word fallback failure" }
  set raw [binary format i [expr {wide($value)}]]
  set offset [expr {$n - $::address}]
  set ::memory [string replace $::memory $offset [expr {$offset + 3}] $raw]
}
proc dump_image {path address count} {
  if {$address != $::address || $count != 32} { error "unexpected dump range" }
  if {$::scenario eq "backup_failure"} { error "simulated backup failure" }
  write_bytes $path $::memory
}
proc verify_image {path address type} {
  if {$address != $::address || $type ne "bin" || [file_bytes $path] ne $::memory} {
    error "simulated probe verification mismatch"
  }
}
proc load_image {path address type} {
  if {$address != $::address || $type ne "bin"} { error "unexpected bulk load" }
  incr ::load_count
  set bytes [file_bytes $path]
  if {$::scenario eq "load_partial" && $::load_count == 1} {
    set ::memory [string replace $::memory 0 3 [binary format H* "ffffffff"]]
    error "simulated partial bulk load failure"
  }
  if {$::scenario in {bulk_restore_failure fallback_failure} && $::load_count == 2} {
    error "simulated bulk restore failure"
  }
  set ::memory $bytes
}
proc echo {message} {
  lappend ::messages $message
  if {[string match "RUN_RESULT=*" $message] || [string match "PROBE_RESTORED=*" $message] ||
      [string match "HOST_RESUME_RC=*" $message] || [string match "HOST_HELD_HALTED_FOR_RECOVERY=*" $message]} {
    puts $message
  }
}
source $probe
set result [lindex [lsearch -all -inline -glob $::messages "RUN_RESULT=*"] end]
set expected [expr {$scenario in {pass bulk_restore_failure} ? "PASS" : "FAIL"}]
if {![string match "RUN_RESULT=$expected*" $result]} { error "unexpected result $result" }
if {$scenario eq "fallback_failure"} {
  if {$::resumed || ![llength [lsearch -all -glob $::messages "HOST_HELD_HALTED_FOR_RECOVERY=1*"]]} {
    error "unsafe fallback failure resumed host"
  }
} elseif {!$::resumed || $::memory ne $::original} {
  error "probe did not restore and resume safely"
}
if {$scenario eq "bulk_restore_failure" && ![llength [lsearch -all -glob $::messages "PROBE_RESTORED=32 BYTES FALLBACK=1"]]} {
  error "word fallback was not used"
}
puts "DRY_RUN_PASS case=bulk_transport_probe scenario=$scenario"
