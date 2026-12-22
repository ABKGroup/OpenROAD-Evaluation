utl::set_metrics_stage "placeopt__{}"
source $::env(SCRIPTS_DIR)/load.tcl
erase_non_stage_variables place
load_design 3_3_place_gp.odb 2_floorplan.sdc

log_cmd estimate_parasitics -placement

set instance_count_before [sta::network_leaf_instance_count]
set pin_count_before [sta::network_leaf_pin_count]

set_dont_use $::env(DONT_USE_CELLS)

if { [env_var_exists_and_non_empty EARLY_SIZING_CAP_RATIO] } {
  log_cmd set_opt_config -set_early_sizing_cap_ratio $env(EARLY_SIZING_CAP_RATIO)
}

if { [env_var_exists_and_non_empty SWAP_ARITH_OPERATORS] } {
  # Enable sanity checker until replace_arith_modules becomes stable
  set_debug_level ODB replace_design_check_sanity 1
  replace_arith_modules
  global_placement -incremental
}

proc orfs_resize_negative_check_slack { label command } {
  if { [catch {set value [uplevel #0 $command]} err] } {
    puts "orfs_resize_fast_path_precheck_${label}: unavailable: $err"
    return 1
  }

  if { ![string is double -strict $value] } {
    puts "orfs_resize_fast_path_precheck_${label}: non_numeric_slack=$value"
    return 1
  }

  set has_violation [expr {double($value) < -1.0e-12}]
  puts "orfs_resize_fast_path_precheck_${label}: slack=$value has_violation=$has_violation"
  return $has_violation
}

proc orfs_resize_has_actionable_drv_violation { } {
  set has_slew_violation [orfs_resize_negative_check_slack max_slew {sta::max_slew_check_slack}]
  set has_cap_violation [orfs_resize_negative_check_slack max_capacitance {sta::max_capacitance_check_slack}]
  set has_fanout_violation [orfs_resize_negative_check_slack max_fanout {sta::max_fanout_check_slack}]
  return [expr {$has_slew_violation || $has_cap_violation || $has_fanout_violation}]
}

proc orfs_resize_no_actionable_drv_skip { mode_label } {
  if { [orfs_resize_has_actionable_drv_violation] } {
    puts "$mode_label: actionable violation found; using default repair_design_helper"
    repair_design_helper
  } else {
    puts "$mode_label: no actionable max_slew/max_cap/max_fanout violation; skipping repair_design_helper"
  }
}

set resize_fast_path "off"
set resize_fast_path_label "ORFS_RESIZE_FAST_PATH=off"

if { [info exists ::env(ORFS_RESIZE_FAST_PATH)] && $::env(ORFS_RESIZE_FAST_PATH) != "" } {
  set resize_fast_path $::env(ORFS_RESIZE_FAST_PATH)
  set resize_fast_path_label "ORFS_RESIZE_FAST_PATH=$resize_fast_path"
}

if { $resize_fast_path == "off" || $resize_fast_path == "default" || $resize_fast_path == "0" } {
  repair_design_helper
} elseif { $resize_fast_path == "no_actionable_drv_skip" } {
  orfs_resize_no_actionable_drv_skip $resize_fast_path_label
} else {
  error "Unknown ORFS_RESIZE_FAST_PATH '$resize_fast_path'"
}

# hold violations are not repaired until after CTS

# post report

puts "Floating nets: "
report_floating_nets

puts "Instance count before $instance_count_before, after [sta::network_leaf_instance_count]"
puts "Pin count before $pin_count_before, after [sta::network_leaf_pin_count]"

# Emit design area and instance counts into the stage metrics JSON so
# metadata-check can validate placeopt without requiring the separate report step.
report_design_area_metrics

orfs_write_db $::env(RESULTS_DIR)/3_4_place_resized.odb
