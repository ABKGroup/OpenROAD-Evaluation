proc report_puts { out } {
  upvar 1 when when
  upvar 1 filename filename
  set fileId [open $filename a]
  puts $fileId $out
  close $fileId
}

proc report_cat { src dst } {
  set in [open $src r]
  set data [read $in]
  close $in

  set out [open $dst a]
  puts -nonewline $out $data
  if { $data eq "" || [string index $data end] ne "\n" } {
    puts $out ""
  }
  close $out
}

proc wait_for_report_artifacts { label paths timeout_s } {
  set deadline_ms [expr { [clock milliseconds] + ($timeout_s * 1000) }]
  while { 1 } {
    set missing {}
    foreach path $paths {
      if { $path eq "" || ![file exists $path] } {
        lappend missing $path
      }
    }
    if { [llength $missing] == 0 } {
      return
    }
    if { [clock milliseconds] >= $deadline_ms } {
      error "Timed out waiting for $label after ${timeout_s}s: $missing"
    }
    after 200
  }
}

proc report_checks_external_or_run { use_external external_dir timeout_s key filename args } {
  if { $use_external } {
    set fragment [file join $external_dir "${key}.rpt"]
    wait_for_report_artifacts "external report_checks $key" [list $fragment] $timeout_s
    report_cat $fragment $filename
  } else {
    report_checks {*}$args >> $filename
  }
}

proc report_metrics { stage when { include_erc true } { include_clock_skew true } } {
  if { $::env(SKIP_REPORT_METRICS) } {
    return
  }
  # Some designs spend significant wall time dumping large timing-path reports
  # (especially `report_checks -format full_clock_expanded`). Provide a fast
  # mode that keeps the numeric metrics intact but reduces report verbosity.
  set fast_reports 0
  set fast_mode 0
  if { [info exists ::env(REPORT_METRICS_FAST)] && $::env(REPORT_METRICS_FAST) != "" } {
    set fast_mode $::env(REPORT_METRICS_FAST)
  }
  if { $fast_mode != -1 && $fast_mode != 0 && $fast_mode != 1 } {
    error "REPORT_METRICS_FAST must be -1 (auto), 0, or 1 (got '$fast_mode')"
  }
  if { $fast_mode == 1 } {
    set fast_reports 1
  } elseif { $fast_mode == -1 } {
    # Auto-mode heuristic: enable fast timing reports for large designs on
    # high-core hosts where report_checks verbosity can dominate wall time.
    set inst_count 0
    set pin_count 0
    catch { set inst_count [sta::network_leaf_instance_count] }
    catch { set pin_count [sta::network_leaf_pin_count] }

    if { [orfs_high_core_host] && ($inst_count >= 100000 || $pin_count >= 250000) } {
      set fast_reports 1
    }
  }
  if { $fast_reports } {
    puts "report_metrics: fast mode enabled (REPORT_METRICS_FAST=$fast_mode)"
  }

  set use_external_checks 0
  set external_checks_dir ""
  set external_checks_timeout_s 900
  if { [env_var_exists_and_non_empty REPORT_METRICS_EXTERNAL_CHECKS_DIR] } {
    if { $fast_reports } {
      puts "report_metrics: ignoring external report_checks fragments because fast mode is enabled"
    } else {
      set external_checks_dir $::env(REPORT_METRICS_EXTERNAL_CHECKS_DIR)
      set use_external_checks 1
      if { [env_var_exists_and_non_empty REPORT_METRICS_EXTERNAL_CHECKS_TIMEOUT_S] } {
        set external_checks_timeout_s $::env(REPORT_METRICS_EXTERNAL_CHECKS_TIMEOUT_S)
      }
      if {
        ![string is integer -strict $external_checks_timeout_s] ||
        $external_checks_timeout_s <= 0
      } {
        error "REPORT_METRICS_EXTERNAL_CHECKS_TIMEOUT_S must be a positive integer (got '$external_checks_timeout_s')"
      }
    }
  }

  puts "Report metrics stage $stage, $when..."
  set filename $::env(REPORTS_DIR)/${stage}_[string map {" " "_"} $when].rpt
  set fileId [open $filename w]
  close $fileId
  report_puts "\n=========================================================================="
  report_puts "$when report_tns"
  report_puts "--------------------------------------------------------------------------"
  report_tns >> $filename
  report_tns_metric
  report_tns_metric -hold

  report_puts "\n=========================================================================="
  report_puts "$when report_wns"
  report_puts "--------------------------------------------------------------------------"
  report_wns >> $filename

  report_puts "\n=========================================================================="
  report_puts "$when report_worst_slack"
  report_puts "--------------------------------------------------------------------------"
  report_worst_slack >> $filename
  report_worst_slack_metric
  report_worst_slack_metric -hold

  report_puts "\n=========================================================================="
  report_puts "$when report_clock_min_period"
  report_puts "--------------------------------------------------------------------------"
  report_clock_min_period -include_port_paths >> $filename
  report_fmax_metric

  if { $include_clock_skew && $::env(REPORT_CLOCK_SKEW) } {
    report_puts "\n=========================================================================="
    report_puts "$when report_clock_skew"
    report_puts "--------------------------------------------------------------------------"
    report_clock_skew >> $filename
    report_clock_skew_metric
    report_clock_skew_metric -hold
  }

  report_puts "\n=========================================================================="
  report_puts "$when report_checks -path_delay min"
  report_puts "--------------------------------------------------------------------------"
  if { $fast_reports } {
    report_checks -path_delay min -format summary -group_path_count 1 -endpoint_path_count 1 >> $filename
  } else {
    report_checks_external_or_run $use_external_checks $external_checks_dir $external_checks_timeout_s \
      path_delay_min $filename -path_delay min -fields {slew cap input net fanout} \
      -format full_clock_expanded
  }

  report_puts "\n=========================================================================="
  report_puts "$when report_checks -path_delay max"
  report_puts "--------------------------------------------------------------------------"
  if { $fast_reports } {
    report_checks -path_delay max -format summary -group_path_count 1 -endpoint_path_count 1 >> $filename
  } else {
    report_checks_external_or_run $use_external_checks $external_checks_dir $external_checks_timeout_s \
      path_delay_max $filename -path_delay max -fields {slew cap input net fanout} \
      -format full_clock_expanded
  }

  report_puts "\n=========================================================================="
  report_puts "$when report_checks -unconstrained"
  report_puts "--------------------------------------------------------------------------"
  if { $fast_reports } {
    report_checks -unconstrained -format summary -group_path_count 1 -endpoint_path_count 1 >> $filename
  } else {
    report_checks_external_or_run $use_external_checks $external_checks_dir $external_checks_timeout_s \
      unconstrained $filename -unconstrained -fields {slew cap input net fanout} \
      -format full_clock_expanded
  }

  if { $include_erc } {
    report_puts "\n=========================================================================="
    report_puts "$when report_check_types -max_slew -max_cap -max_fanout -violators"
    report_puts "--------------------------------------------------------------------------"
    report_check_types -max_slew -max_capacitance -max_fanout -violators >> $filename

    report_erc_metrics

    report_puts "\n=========================================================================="
    report_puts "$when max_slew_check_slack"
    report_puts "--------------------------------------------------------------------------"
    report_puts "[sta::max_slew_check_slack]"

    report_puts "\n=========================================================================="
    report_puts "$when max_slew_check_limit"
    report_puts "--------------------------------------------------------------------------"
    report_puts "[sta::max_slew_check_limit]"

    if { [sta::max_slew_check_limit] < 1e30 } {
      report_puts "\n=========================================================================="
      report_puts "$when max_slew_check_slack_limit"
      report_puts "--------------------------------------------------------------------------"
      report_puts [format "%.4f" [sta::max_slew_check_slack_limit]]
    }

    report_puts "\n=========================================================================="
    report_puts "$when max_fanout_check_slack"
    report_puts "--------------------------------------------------------------------------"
    report_puts "[sta::max_fanout_check_slack]"

    report_puts "\n=========================================================================="
    report_puts "$when max_fanout_check_limit"
    report_puts "--------------------------------------------------------------------------"
    report_puts "[sta::max_fanout_check_limit]"

    if { [sta::max_fanout_check_limit] < 1e30 } {
      report_puts "\n=========================================================================="
      report_puts "$when max_fanout_check_slack_limit"
      report_puts "--------------------------------------------------------------------------"
      report_puts [format "%.4f" [sta::max_fanout_check_slack_limit]]
    }

    report_puts "\n=========================================================================="
    report_puts "$when max_capacitance_check_slack"
    report_puts "--------------------------------------------------------------------------"
    report_puts "[sta::max_capacitance_check_slack]"

    report_puts "\n=========================================================================="
    report_puts "$when max_capacitance_check_limit"
    report_puts "--------------------------------------------------------------------------"
    report_puts "[sta::max_capacitance_check_limit]"

    if { [sta::max_capacitance_check_limit] < 1e30 } {
      report_puts "\n=========================================================================="
      report_puts "$when max_capacitance_check_slack_limit"
      report_puts "--------------------------------------------------------------------------"
      report_puts [format "%.4f" [sta::max_capacitance_check_slack_limit]]
    }

    report_puts "\n=========================================================================="
    report_puts "$when max_slew_violation_count"
    report_puts "--------------------------------------------------------------------------"
    report_puts "max slew violation count [sta::max_slew_violation_count]"

    report_puts "\n=========================================================================="
    report_puts "$when max_fanout_violation_count"
    report_puts "--------------------------------------------------------------------------"
    report_puts "max fanout violation count [sta::max_fanout_violation_count]"

    report_puts "\n=========================================================================="
    report_puts "$when max_cap_violation_count"
    report_puts "--------------------------------------------------------------------------"
    report_puts "max cap violation count [sta::max_capacitance_violation_count]"

    report_puts "\n=========================================================================="
    report_puts "$when setup_violation_count"
    report_puts "--------------------------------------------------------------------------"
    report_puts "setup violation count [sta::endpoint_violation_count max]"

    report_puts "\n=========================================================================="
    report_puts "$when hold_violation_count"
    report_puts "--------------------------------------------------------------------------"
    report_puts "hold violation count [sta::endpoint_violation_count min]"

    set critical_path [lindex [find_timing_paths -sort_by_slack] 0]
    if { $critical_path != "" } {
      set path_delay [sta::format_time [[$critical_path path] arrival] 4]
      set path_slack [sta::format_time [[$critical_path path] slack] 4]
    } else {
      set path_delay -1
      set path_slack 0
    }

    if { [llength [all_registers]] != 0 } {
      report_puts "\n=========================================================================="
      report_puts "$when report_checks -path_delay max reg to reg"
      report_puts "--------------------------------------------------------------------------"
      if { $fast_reports } {
        report_checks -path_delay max -from [all_registers] -to [all_registers] \
          -format summary -group_path_count 1 -endpoint_path_count 1 >> $filename
      } else {
        report_checks_external_or_run $use_external_checks $external_checks_dir $external_checks_timeout_s \
          reg_to_reg_max $filename -path_delay max -from [all_registers] -to [all_registers] \
          -format full_clock_expanded
      }
      report_puts "\n=========================================================================="
      report_puts "$when report_checks -path_delay min reg to reg"
      report_puts "--------------------------------------------------------------------------"
      if { $fast_reports } {
        report_checks -path_delay min -from [all_registers] -to [all_registers] \
          -format summary -group_path_count 1 -endpoint_path_count 1 >> $filename
      } else {
        report_checks_external_or_run $use_external_checks $external_checks_dir $external_checks_timeout_s \
          reg_to_reg_min $filename -path_delay min -from [all_registers] -to [all_registers] \
          -format full_clock_expanded
      }

      set inp_to_reg_critical_path \
        [lindex [find_timing_paths -path_delay max -from [all_inputs] -to [all_registers]] 0]
      if { $inp_to_reg_critical_path != "" } {
        set target_clock_latency_max \
          [sta::format_time [$inp_to_reg_critical_path target_clk_delay] 4]
      } else {
        set target_clock_latency_max 0
      }


      set inp_to_reg_critical_path [lindex \
        [find_timing_paths -path_delay min -from [all_inputs] -to [all_registers]] 0]
      if { $inp_to_reg_critical_path != "" } {
        set target_clock_latency_min \
          [sta::format_time [$inp_to_reg_critical_path target_clk_delay] 4]
        set source_clock_latency [sta::format_time [$inp_to_reg_critical_path source_clk_latency] 4]
      } else {
        set target_clock_latency_min 0
        set source_clock_latency 0
      }

      report_puts "\n=========================================================================="
      report_puts "$when critical path target clock latency max path"
      report_puts "--------------------------------------------------------------------------"
      report_puts "$target_clock_latency_max"

      report_puts "\n=========================================================================="
      report_puts "$when critical path target clock latency min path"
      report_puts "--------------------------------------------------------------------------"
      report_puts "$target_clock_latency_min"

      report_puts "\n=========================================================================="
      report_puts "$when critical path source clock latency min path"
      report_puts "--------------------------------------------------------------------------"
      report_puts "$source_clock_latency"
    } else {
      puts "No registers in design"
    }
    # end if all_registers

    report_puts "\n=========================================================================="
    report_puts "$when critical path delay"
    report_puts "--------------------------------------------------------------------------"
    report_puts "$path_delay"

    report_puts "\n=========================================================================="
    report_puts "$when critical path slack"
    report_puts "--------------------------------------------------------------------------"
    report_puts "$path_slack"

    report_puts "\n=========================================================================="
    report_puts "$when slack div critical path delay"
    report_puts "--------------------------------------------------------------------------"
    report_puts "[format "%4f" [expr $path_slack / $path_delay * 100]]"
  }

  set use_external_power 0
  set external_power_report ""
  set external_power_tcl ""
  set external_power_timeout_s 900
  if {
    [env_var_exists_and_non_empty REPORT_METRICS_EXTERNAL_POWER_REPORT] ||
    [env_var_exists_and_non_empty REPORT_METRICS_EXTERNAL_POWER_TCL]
  } {
    if {
      [env_var_exists_and_non_empty REPORT_METRICS_EXTERNAL_POWER_REPORT] &&
      [env_var_exists_and_non_empty REPORT_METRICS_EXTERNAL_POWER_TCL]
    } {
      set use_external_power 1
      set external_power_report $::env(REPORT_METRICS_EXTERNAL_POWER_REPORT)
      set external_power_tcl $::env(REPORT_METRICS_EXTERNAL_POWER_TCL)
      if { [env_var_exists_and_non_empty REPORT_METRICS_EXTERNAL_POWER_TIMEOUT_S] } {
        set external_power_timeout_s $::env(REPORT_METRICS_EXTERNAL_POWER_TIMEOUT_S)
      }
      if {
        ![string is integer -strict $external_power_timeout_s] ||
        $external_power_timeout_s <= 0
      } {
        error "REPORT_METRICS_EXTERNAL_POWER_TIMEOUT_S must be a positive integer (got '$external_power_timeout_s')"
      }
    } else {
      puts "report_metrics: incomplete external power configuration; falling back to in-process report_power"
    }
  }

  report_puts "\n=========================================================================="
  report_puts "$when report_power"
  report_puts "--------------------------------------------------------------------------"
  if { $use_external_power } {
    puts "report_metrics: waiting for external power report"
    wait_for_report_artifacts \
      "external power report" \
      [list $external_power_report $external_power_tcl] \
      $external_power_timeout_s
    report_cat $external_power_report $filename
    source $external_power_tcl
  } elseif { [env_var_exists_and_non_empty CORNERS] } {
    foreach corner $::env(CORNERS) {
      report_puts "Corner: $corner"
      report_power -corner $corner >> $filename
      report_power_metric -corner $corner
    }
    unset corner
  } else {
    report_power >> $filename
    report_power_metric
  }

  # TODO these only work to stdout, whereas we want to append to the $filename
  puts "\n=========================================================================="
  puts "$when report_design_area"
  puts "--------------------------------------------------------------------------"
  report_design_area
  report_design_area_metrics
}
