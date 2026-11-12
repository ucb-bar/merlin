# Offline byte-level OpenOCD stub. It never opens USB or JTAG.
if {[llength $argv] != 5} { error "expected scenario runner expected-dir instret-list cycle-list" }
lassign $argv scenario runner expected_dir instret_list cycle_list
if {$scenario ni {pass wrong_misa timeout output_corrupt stage_partial vm_restore_failure im_restore_failure}} {
  error "unknown dry-run scenario $scenario"
}
set ::expected_dir $expected_dir
set ::instret_list [split $instret_list ,]
set ::cycle_list [split $cycle_list ,]
if {[llength $::instret_list] != [llength $::cycle_list]} { error "counter list lengths differ" }
set ::phase -1
set ::vm_start 0x20000000
set ::vm_bytes 1048576
set ::im_start 0x00020000
set ::im_bytes 65536
set ::vm_original [string repeat [binary format H* "34125a9e"] [expr {$::vm_bytes / 4}]]
set ::im_original [string repeat [binary format H* "dbac7643"] [expr {$::im_bytes / 4}]]
set ::vm_data $::vm_original
set ::im_data $::im_original
set ::messages {}
set ::resumed 0
set ::initialised 0
set ::vm_restore_attempted 0
set ::im_restore_attempted 0
array set ::mmio {262152 1 262168 0 262148 0 262160 0 262164 0}
set ::env(ATLAS_RUN_SCRATCH_DIR) [file normalize [file join [file dirname $runner] .tmp-dryrun]]

proc file_bytes {path} {
  set fd [open $path rb]
  fconfigure $fd -translation binary -encoding binary
  set data [read $fd]
  close $fd
  return $data
}
proc write_bytes {path data} {
  set fd [open $path wb]
  fconfigure $fd -translation binary -encoding binary
  puts -nonewline $fd $data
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
proc write_target {address data} {
  set count [string length $data]
  if {$address >= $::vm_start && $address + $count <= $::vm_start + $::vm_bytes} {
    set offset [expr {$address - $::vm_start}]
    set ::vm_data [string replace $::vm_data $offset [expr {$offset + $count - 1}] $data]
    return
  }
  if {$address >= $::im_start && $address + $count <= $::im_start + $::im_bytes} {
    set offset [expr {$address - $::im_start}]
    set ::im_data [string replace $::im_data $offset [expr {$offset + $count - 1}] $data]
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
  if {[info exists ::mmio($number)]} { set value $::mmio($number) } else {
    binary scan [read_target $number 4] i value
  }
  return [format "0x%08x: %08x" $number [expr {$value & 0xffffffff}]]
}
proc mww {address value} {
  set number [expr {wide($address)}]
  set word [expr {wide($value) & 0xffffffff}]
  if {$number ni {262148 262160 262164 262168}} { error "unexpected MMIO write" }
  set ::mmio($number) $word
  if {$number != 262168} { return }
  if {$word == 0} {
    if {$::mmio(262152) != 5} { set ::mmio(262152) 1 }
    return
  }
  incr ::phase
  if {$::scenario eq "timeout" && $::phase == 1} { set ::mmio(262152) 1; return }
  set expected_file [file join $::expected_dir [format "expected-%02d.bin" $::phase]]
  if {![file isfile $expected_file]} {
    set expected_file [file join $::expected_dir [format "expected-%03d.bin" $::phase]]
  }
  set expected [file_bytes $expected_file]
  if {[string length $expected] != $::vm_bytes} { error "stub expected image size differs" }
  set ::vm_data $expected
  if {$::scenario eq "output_corrupt" && $::phase == 1} {
    binary scan [string index $::vm_data 500000] c old
    set ::vm_data [string replace $::vm_data 500000 500000 [binary format c [expr {$old ^ 1}]]]
  }
  set ::mmio(262148) [lindex $::instret_list $::phase]
  set ::mmio(262160) 1
  set ::mmio(262164) [lindex $::cycle_list $::phase]
  set ::mmio(262152) 5
  set ::mmio(262168) 0
}
proc dump_image {path address count} { write_bytes $path [read_target $address $count] }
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
  if {$::scenario eq "stage_partial" && [file tail $path] in {"initial-vmem.bin" "upload-000-000.bin"}} {
    write_target $address [string range $bytes 0 511]
    error "simulated partial VMEM staging failure"
  }
  write_target $address $bytes
}
proc verify_image {path address type} {
  if {$type ne "bin"} { error "verify_image must be binary" }
  set expected [file_bytes $path]
  if {[read_target $address [string length $expected]] ne $expected} {
    error "binary verification mismatch in [file tail $path]"
  }
}
proc echo {message} {
  lappend ::messages $message
  puts $message
}

source $runner
set expected_result [expr {$scenario eq "pass" ? "RUN_RESULT=PASS*" : "RUN_RESULT=FAIL*"}]
set lines [lsearch -all -inline -glob $::messages $expected_result]
if {[llength $lines] != 1} { error "unexpected result for $scenario: $lines" }
set unsafe [expr {$scenario in {vm_restore_failure im_restore_failure}}]
if {$unsafe == $::resumed} { error "wrong host resume policy for $scenario" }
if {$scenario eq "pass" || !$unsafe} {
  if {$::vm_data ne $::vm_original || $::im_data ne $::im_original} {
    error "memory restoration failed in $scenario"
  }
}
puts "DRY_RUN_PASS scenario=$scenario phases=[expr {$::phase + 1}] restored=[expr {!$unsafe}]"
