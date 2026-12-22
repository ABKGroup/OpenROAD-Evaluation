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
    } else {
      error "PDNSIM_SPEF '$::env(PDNSIM_SPEF)' does not exist"
    }
  }
}

set error_file ""
if { [info exists ::env(PDNSIM_ERROR_FILE)] && $::env(PDNSIM_ERROR_FILE) ne "" } {
  set error_file $::env(PDNSIM_ERROR_FILE)
}

load_design $::env(PDNSIM_ODB) $::env(PDNSIM_SDC)
set_propagated_clock [all_clocks]
global_connect

if { $spef_path ne "" } {
  log_cmd read_spef $spef_path
}

sta::check_positive_float "-pdnsim_voltage" $::env(PDNSIM_VOLTAGE)
set_pdnsim_net_voltage -net $::env(PDNSIM_NET) -voltage $::env(PDNSIM_VOLTAGE)

set args [list -net $::env(PDNSIM_NET)]
if { $error_file ne "" } {
  lappend args -error_file $error_file
}
log_cmd analyze_power_grid {*}$args
