utl::set_metrics_stage "{}"

source $::env(SCRIPTS_DIR)/load.tcl

foreach required_var {REPORT_CHECKS_ODB REPORT_CHECKS_SDC REPORT_CHECKS_SPEF REPORT_CHECKS_OUT_DIR} {
  if { ![info exists ::env($required_var)] || $::env($required_var) eq "" } {
    error "$required_var is required"
  }
}

set spef_path $::env(REPORT_CHECKS_SPEF)
if { ![file exists $spef_path] } {
  set spef_alt [file join $::env(RESULTS_DIR) $spef_path]
  if { [file exists $spef_alt] } {
    set spef_path $spef_alt
  } elseif {
    [env_var_exists_and_non_empty REPORT_CHECKS_WAIT_FOR_SPEF] &&
    $::env(REPORT_CHECKS_WAIT_FOR_SPEF) != 0
  } {
    # Keep the requested path; wait_for_report_checks_spef will block until the
    # parent publishes the final SPEF.
  } else {
    error "REPORT_CHECKS_SPEF '$::env(REPORT_CHECKS_SPEF)' does not exist"
  }
}

file mkdir $::env(REPORT_CHECKS_OUT_DIR)

proc report_checks_fragment_path { key } {
  return [file join $::env(REPORT_CHECKS_OUT_DIR) "${key}.rpt"]
}

proc write_report_checks_fragment { key args } {
  set out [report_checks_fragment_path $key]
  set tmp "${out}.tmp"
  if { [file exists $tmp] } {
    file delete -force $tmp
  }
  report_checks {*}$args > $tmp
  file rename -force $tmp $out
}

proc wait_for_report_checks_spef { path } {
  set wait_for_spef 0
  if { [env_var_exists_and_non_empty REPORT_CHECKS_WAIT_FOR_SPEF] } {
    set wait_for_spef [expr { $::env(REPORT_CHECKS_WAIT_FOR_SPEF) != 0 }]
  }
  if { !$wait_for_spef } {
    return
  }

  set timeout_s 900
  if { [env_var_exists_and_non_empty REPORT_CHECKS_WAIT_FOR_SPEF_TIMEOUT_S] } {
    set timeout_s $::env(REPORT_CHECKS_WAIT_FOR_SPEF_TIMEOUT_S)
  }
  if {
    ![string is integer -strict $timeout_s] ||
    $timeout_s <= 0
  } {
    error "REPORT_CHECKS_WAIT_FOR_SPEF_TIMEOUT_S must be a positive integer (got '$timeout_s')"
  }

  set deadline_ms [expr { [clock milliseconds] + ($timeout_s * 1000) }]
  while { ![file exists $path] } {
    if { [clock milliseconds] >= $deadline_ms } {
      error "Timed out waiting for REPORT_CHECKS_SPEF '$path' after ${timeout_s}s"
    }
    after 200
  }
}

load_design $::env(REPORT_CHECKS_ODB) $::env(REPORT_CHECKS_SDC)
set_propagated_clock [all_clocks]
global_connect
define_process_corner -ext_model_index 0 X
wait_for_report_checks_spef $spef_path
log_cmd read_spef $spef_path

write_report_checks_fragment path_delay_min \
  -path_delay min -fields {slew cap input net fanout} -format full_clock_expanded
write_report_checks_fragment path_delay_max \
  -path_delay max -fields {slew cap input net fanout} -format full_clock_expanded
write_report_checks_fragment unconstrained \
  -unconstrained -fields {slew cap input net fanout} -format full_clock_expanded

if { [llength [all_registers]] != 0 } {
  write_report_checks_fragment reg_to_reg_max \
    -path_delay max -from [all_registers] -to [all_registers] -format full_clock_expanded
  write_report_checks_fragment reg_to_reg_min \
    -path_delay min -from [all_registers] -to [all_registers] -format full_clock_expanded
}
