utl::set_metrics_stage "{}"

source $::env(SCRIPTS_DIR)/load.tcl

# Optional profiling: emit PSM DebugScopedTimer breakdowns into the PDNSim
# subprocess logs without changing default behavior.
if { [info exists ::env(PDNSIM_DEBUG_TIMERS)] && $::env(PDNSIM_DEBUG_TIMERS) != 0 } {
  set_debug_level PSM timer 1
}

if { ![info exists ::env(PDNSIM_ODB)] || $::env(PDNSIM_ODB) eq "" } {
  error "PDNSIM_ODB is required"
}
if { ![info exists ::env(PDNSIM_SDC)] || $::env(PDNSIM_SDC) eq "" } {
  error "PDNSIM_SDC is required"
}
if { ![info exists ::env(PDNSIM_NET)] || $::env(PDNSIM_NET) eq "" } {
  error "PDNSIM_NET is required"
}
if { ![info exists ::env(PDNSIM_VOLTAGE)] || $::env(PDNSIM_VOLTAGE) eq "" } {
  error "PDNSIM_VOLTAGE is required"
}

set spef_path ""
if { [info exists ::env(PDNSIM_SPEF)] && $::env(PDNSIM_SPEF) ne "" } {
  set spef_path $::env(PDNSIM_SPEF)
  if { ![file exists $spef_path] } {
    # Support passing a filename relative to RESULTS_DIR.
    set spef_alt [file join $::env(RESULTS_DIR) $spef_path]
    if { [file exists $spef_alt] } {
      set spef_path $spef_alt
    } elseif {
      [env_var_exists_and_non_empty PDNSIM_WAIT_FOR_SPEF] &&
      $::env(PDNSIM_WAIT_FOR_SPEF) != 0
    } {
      # Keep the resolved path; wait_for_pdnsim_spef will block until the parent
      # final_report atomically publishes the final SPEF.
      set spef_path $spef_alt
    } else {
      error "PDNSIM_SPEF '$::env(PDNSIM_SPEF)' does not exist"
    }
  }
}

set error_file ""
if { [info exists ::env(PDNSIM_ERROR_FILE)] && $::env(PDNSIM_ERROR_FILE) ne "" } {
  set error_file $::env(PDNSIM_ERROR_FILE)
}

proc wait_for_pdnsim_spef { path } {
  if {
    ![env_var_exists_and_non_empty PDNSIM_WAIT_FOR_SPEF] ||
    $::env(PDNSIM_WAIT_FOR_SPEF) == 0
  } {
    return
  }

  set timeout_s 900
  if { [env_var_exists_and_non_empty PDNSIM_WAIT_FOR_SPEF_TIMEOUT_S] } {
    set timeout_s $::env(PDNSIM_WAIT_FOR_SPEF_TIMEOUT_S)
  }
  if {
    ![string is integer -strict $timeout_s] ||
    $timeout_s <= 0
  } {
    error "PDNSIM_WAIT_FOR_SPEF_TIMEOUT_S must be a positive integer (got '$timeout_s')"
  }

  set deadline_ms [expr { [clock milliseconds] + ($timeout_s * 1000) }]
  while { ![file exists $path] } {
    if { [clock milliseconds] >= $deadline_ms } {
      error "Timed out waiting for PDNSIM_SPEF '$path' after ${timeout_s}s"
    }
    after 200
  }
}

load_design $::env(PDNSIM_ODB) $::env(PDNSIM_SDC)
set_propagated_clock [all_clocks]
global_connect

if { $spef_path ne "" } {
  wait_for_pdnsim_spef $spef_path
  log_cmd read_spef $spef_path
}

set pdnsim_net_voltages {}
if { [info exists ::env(PDNSIM_ALL_NET_VOLTAGES)] && $::env(PDNSIM_ALL_NET_VOLTAGES) ne "" } {
  foreach raw_spec $::env(PDNSIM_ALL_NET_VOLTAGES) {
    if { ![regexp {^([^=]+)=(.+)$} $raw_spec -> net_name net_voltage] } {
      error "Invalid PDNSIM_ALL_NET_VOLTAGES entry '$raw_spec' (expected NET=VOLTAGE)"
    }
    dict set pdnsim_net_voltages $net_name $net_voltage
  }
} else {
  dict set pdnsim_net_voltages $::env(PDNSIM_NET) $::env(PDNSIM_VOLTAGE)
}
if { ![dict exists $pdnsim_net_voltages $::env(PDNSIM_NET)] } {
  dict set pdnsim_net_voltages $::env(PDNSIM_NET) $::env(PDNSIM_VOLTAGE)
}
dict for {net_name net_voltage} $pdnsim_net_voltages {
  sta::check_positive_float "-pdnsim_voltage" $net_voltage
  set_pdnsim_net_voltage -net $net_name -voltage $net_voltage
}

set args [list -net $::env(PDNSIM_NET)]
if { $error_file ne "" } {
  lappend args -error_file $error_file
}
log_cmd analyze_power_grid {*}$args
