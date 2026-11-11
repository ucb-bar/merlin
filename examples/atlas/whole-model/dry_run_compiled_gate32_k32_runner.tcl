# In-memory OpenOCD stub for the registered-compiler gate K32 image.
# Scenarios: pass, wrong_misa, wrong_status, counter_zero, cycle_zero, corrupt, timeout,
# stop_failure, vm_restore_failure, im_restore_failure. No USB or JTAG.
if {[llength $argv] != 2} { error "expected scenario and generated runner path" }
set scenario [lindex $argv 0]
set runner [lindex $argv 1]
if {$scenario ni {pass wrong_misa wrong_status counter_zero cycle_zero corrupt timeout stop_failure vm_restore_failure im_restore_failure}} {
  error "unknown dry-run scenario $scenario"
}
set messages {}
set resumed 0
set started 0
array set memory {}

proc original_value {address} {
  if {$address == 0x00040008} { return 1 }
  if {$address == 0x00040000 || $address == 0x00040004 || $address == 0x00040010 ||
      $address == 0x00040014 || $address == 0x00040018} { return 0 }
  return [expr {($address ^ 0x5a5a1234) & 0xffffffff}]
}
proc get_value {address} {
  set number [expr {wide($address)}]
  if {[info exists ::memory($number)]} { return $::memory($number) }
  return [original_value $number]
}
proc init {} {}
proc halt {} {}
proc resume {} { set ::resumed 1 }
proc shutdown {} {}
proc reg {name} {
  if {$name ne "misa"} { error "unexpected register read $name" }
  if {$::scenario eq "wrong_misa"} { return "misa (/64): 0x0000000000000000" }
  return "misa (/64): 0x800000000034112d"
}
proc mdw {address count} {
  if {$count != 1} { error "dry-run supports only single-word reads" }
  set number [expr {wide($address)}]
  return [format "0x%08x: %08x" $number [get_value $number]]
}
proc mww {address value} {
  set number [expr {wide($address)}]
  set word [expr {wide($value) & 0xffffffff}]
  if {$::started && $::scenario eq "stop_failure" && $number == 0x00040018 && $word == 0} {
    error "simulated Atlas stop failure"
  }
  if {$::started && $::scenario eq "vm_restore_failure" && $number == 0x20083ffc} {
    error "simulated VMEM restore failure"
  }
  if {$::started && $::scenario eq "im_restore_failure" && $number == 0x00020000} {
    error "simulated IMEM restore failure"
  }
  set vm_end [expr {0x20083ffc + 4*($::save_word_count - 1)}]
  set im_end [expr {0x00020000 + 4*([llength $::image_words] - 1)}]
  if {![expr {
    ($number >= 0x20083ffc && $number <= $vm_end) ||
    ($number >= 0x00020000 && $number <= $im_end) ||
    $number == 0x00040000 || $number == 0x00040004 || $number == 0x00040010 ||
    $number == 0x00040014 || $number == 0x00040018
  }]} {
    error "unexpected write address [format 0x%08x $number]"
  }
  set ::memory($number) $word
  if {$number != 0x00040018} { return }
  if {$word == 0} {
    if {!$::started && $::scenario eq "wrong_status"} {
      set ::memory([expr {0x00040008}]) 9
      return
    }
    if {[get_value 0x00040008] != 5} { set ::memory([expr {0x00040008}]) 1 }
    return
  }
  if {$word != 1} { error "unexpected Atlas execute value $word" }
  set ::started 1
  if {$::scenario eq "timeout"} {
    set ::memory([expr {0x00040008}]) 1
    return
  }
  for {set i 0} {$i < $::output_word_count} {incr i} {
    scan [lindex $::expected_words $i] %x expected_word
    set ::memory([expr {0x20084c00 + 4*$i}]) $expected_word
  }
  if {$::scenario eq "corrupt"} {
    set first_output [expr {0x20084c00}]
    set ::memory($first_output) [expr {$::memory($first_output) ^ 1}]
  }
  set ::memory([expr {0x00040004}]) [expr {$::scenario eq "counter_zero" ? 0 : $::model_instret_csr}]
  if {$::case_name eq "compiler_gate32_k32_profiled"} {
    set ::memory([expr {0x00040010}]) 1
    set ::memory([expr {0x00040014}]) [expr {$::scenario eq "cycle_zero" ? 0 : $::model_cycle_csr}]
  }
  set ::memory([expr {0x00040008}]) 5
  set ::memory([expr {0x00040018}]) 0
}
proc echo {message} {
  lappend ::messages $message
  if {[string match "RUN_RESULT=*" $message] ||
      [string match "VMEM_RESTORED=*" $message] ||
      [string match "IMEM_RESTORED=*" $message] ||
      [string match "HOST_RESUME_RC=*" $message] ||
      [string match "HOST_HELD_HALTED_FOR_RECOVERY=*" $message]} {
    puts $message
  }
}

source $runner
set expected_result [expr {$scenario eq "pass" ? "RUN_RESULT=PASS*" : "RUN_RESULT=FAIL*"}]
if {![llength [lsearch -all -glob $messages $expected_result]]} {
  error "runner did not report expected $scenario result"
}
set result_line [lindex [lsearch -all -inline -glob $messages "RUN_RESULT=*"] end]
if {$scenario eq "corrupt" && ![string match "*OUT_0 mismatch*" $result_line]} {
  error "corruption did not reach the output check"
}
if {$scenario eq "timeout" && ![string match "*did not ECALL*" $result_line]} {
  error "timeout did not reach the bounded poll check"
}
if {$scenario eq "counter_zero" && ![string match "*invalid instruction delta 0*" $result_line]} {
  error "zero retired-instruction count did not fail before output checks"
}
if {$scenario eq "cycle_zero" && ![string match "*invalid kernel cycle delta 0*" $result_line]} {
  error "zero kernel-cycle snapshot did not fail before output checks"
}
if {$scenario eq "wrong_misa" && ![string match "*unexpected host MISA*" $result_line]} {
  error "wrong MISA did not reach preflight identity check"
}
if {$scenario eq "wrong_status" && ![string match "*unexpected prior Atlas halt status*" $result_line]} {
  error "wrong status did not reach preflight halt check"
}
foreach {failure_mode failure_text} {
  stop_failure "simulated Atlas stop failure"
  vm_restore_failure "simulated VMEM restore failure"
  im_restore_failure "simulated IMEM restore failure"
} {
  if {$scenario eq $failure_mode && ![string match "*$failure_text*" $result_line]} {
    error "$failure_mode did not reach its injected failure"
  }
}
set safe_cleanup [expr {$scenario in {pass wrong_misa wrong_status counter_zero cycle_zero corrupt timeout}}]
if {$safe_cleanup} {
  if {$resumed != 1} { error "host did not resume after safe cleanup" }
  if {[get_value 0x00040018] != 0} { error "Atlas execution remained active" }
  set preflight [expr {$scenario in {wrong_misa wrong_status}}]
  if {$preflight} {
    if {[llength [lsearch -all -glob $messages "VMEM_RESTORED=*"]] ||
        [llength [lsearch -all -glob $messages "IMEM_RESTORED=*"]]} {
      error "preflight failure wrote VMEM or IMEM"
    }
  } elseif {![llength [lsearch -all -glob $messages "VMEM_RESTORED=*"]] ||
            ![llength [lsearch -all -glob $messages "IMEM_RESTORED=*"]]} {
    error "runner did not report both memory restorations"
  }
  for {set i 0} {$i < $save_word_count} {incr i} {
    set address [expr {0x20083ffc + 4*$i}]
    if {[get_value $address] != [original_value $address]} {
      error "VMEM was not restored at [format 0x%08x $address]"
    }
  }
  for {set i 0} {$i < [llength $image_words]} {incr i} {
    set address [expr {0x00020000 + 4*$i}]
    if {[get_value $address] != [original_value $address]} {
      error "IMEM was not restored at [format 0x%08x $address]"
    }
  }
} elseif {$resumed != 0 || ![llength [lsearch -all -glob $messages "HOST_HELD_HALTED_FOR_RECOVERY=1"]]} {
  error "unsafe cleanup resumed host or failed to report recovery hold"
}
if {$scenario eq "stop_failure" &&
    ([llength [lsearch -all -glob $messages "VMEM_RESTORED=*"]] ||
     [llength [lsearch -all -glob $messages "IMEM_RESTORED=*"]])} {
  error "stop failure attempted memory restoration"
}
if {$scenario eq "vm_restore_failure" &&
    (![llength [lsearch -all -glob $messages "IMEM_RESTORED=*"]] ||
     [llength [lsearch -all -glob $messages "VMEM_RESTORED=*"]])} {
  error "VMEM failure did not preserve independent IMEM restoration"
}
if {$scenario eq "im_restore_failure" &&
    (![llength [lsearch -all -glob $messages "VMEM_RESTORED=*"]] ||
     [llength [lsearch -all -glob $messages "IMEM_RESTORED=*"]])} {
  error "IMEM failure did not preserve independent VMEM restoration"
}
puts "DRY_RUN_PASS case=$case_name scenario=$scenario vm_words=$save_word_count im_words=[llength $image_words]"
