utl::set_metrics_stage "finish__{}"
source $::env(SCRIPTS_DIR)/load.tcl
erase_non_stage_variables final
load_design 6_1_fill.odb 6_1_fill.sdc

set_propagated_clock [all_clocks]

# Default: PDNSim did not run in this OpenROAD process (used by save_images.tcl
# to avoid IR-drop heatmap warnings/stale artifacts).
set ::orfs_pdnsim_heatmap_available 0

# When PDNSim is run asynchronously (parallel wrapper), this is used to wait
# for completion and load the resulting metrics later in the script.
set pdnsim_async_chan ""
set pdnsim_async_metrics_tcl ""
set pdnsim_async_log ""
set pdnsim_async_start_sec 0

# Optional: reuse PDNSim metrics computed earlier in the flow (e.g. started
# asynchronously during detailed routing) to keep PDNSim off the final-report
# critical path. When present, these metrics are sourced and PDNSim is skipped
# in this OpenROAD process.
set pdnsim_early_metrics_tcl [file join $::env(OBJECTS_DIR) "pdnsim_metrics_early.tcl"]
set pdnsim_early_done_file [file join $::env(OBJECTS_DIR) "pdnsim_metrics_early.done"]
set pdnsim_early_loaded 0
if { [file exists $pdnsim_early_done_file] && [file exists $pdnsim_early_metrics_tcl] } {
  utl::info FLW 25 "Using early PDNSim metrics from ${pdnsim_early_metrics_tcl}."
  source $pdnsim_early_metrics_tcl
  set pdnsim_early_loaded 1
}

# Optional async report_power wrapper. This lets the final-report timing work
# overlap a separate power-report OpenROAD subprocess on high-core hosts.
set power_async_chan ""
set power_async_metrics_tcl ""
set power_async_report ""
set power_async_log ""
set power_async_start_sec 0
set power_spef_path ""
set power_spef_tmp_path ""
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_REPORT) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_TCL) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_TIMEOUT_S) }
catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF) }
catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF_TIMEOUT_S) }

# Ensure all OR created (rsz/cts) instances are connected
global_connect

# Final artifact export runs in a separate step so GDS generation can overlap
# with extraction, STA, and reporting while metrics continue to use 6_1_fill.*.

# Run extraction and STA
if {
  [env_var_exists_and_non_empty RCX_RULES]
  && !$::env(SKIP_DETAILED_ROUTE)
} {
  # RCX section
  define_process_corner -ext_model_index 0 X

  # Allow tuning OpenRCX extraction from the flow without changing scripts.
  # Defaults preserve historical behavior by not passing the option through.
  set rcx_args [list -ext_model_file $::env(RCX_RULES)]
  if { [env_var_exists_and_non_empty RCX_VERSION] && $::env(RCX_VERSION) != -1 } {
    sta::check_positive_float "-version" $::env(RCX_VERSION)
    lappend rcx_args -version $::env(RCX_VERSION)
  }
  if { [env_var_exists_and_non_empty RCX_CC_MODEL] && $::env(RCX_CC_MODEL) != -1 } {
    sta::check_positive_integer "-cc_model" $::env(RCX_CC_MODEL)
    lappend rcx_args -cc_model $::env(RCX_CC_MODEL)
  }
  if { [env_var_exists_and_non_empty RCX_CONTEXT_DEPTH] && $::env(RCX_CONTEXT_DEPTH) != -1 } {
    sta::check_positive_integer "-context_depth" $::env(RCX_CONTEXT_DEPTH)
    lappend rcx_args -context_depth $::env(RCX_CONTEXT_DEPTH)
  }
  if { [env_var_exists_and_non_empty RCX_COUPLING_THRESHOLD_FF] && $::env(RCX_COUPLING_THRESHOLD_FF) != -1 } {
    sta::check_positive_float "-coupling_threshold" $::env(RCX_COUPLING_THRESHOLD_FF)
    lappend rcx_args -coupling_threshold $::env(RCX_COUPLING_THRESHOLD_FF)
  }

  # Static IR drop analysis
  #
  # If PDNSim is run via the parallel wrapper in async mode, start it as early
  # as possible to overlap with extraction and STA/reporting in this parent
  # OpenROAD process. If PDNSIM_PARALLEL_READ_SPEF=1 is set, PDNSim will start
  # after the SPEF is written.
  set pdnsim_nets {}
  if { [env_var_exists_and_non_empty PWR_NETS_VOLTAGES] } {
    dict for {pwrNetName pwrNetVoltage} $::env(PWR_NETS_VOLTAGES) {
      dict set pdnsim_nets $pwrNetName $pwrNetVoltage
    }
  }
  if { [env_var_exists_and_non_empty GND_NETS_VOLTAGES] } {
    dict for {gndNetName gndNetVoltage} $::env(GND_NETS_VOLTAGES) {
      dict set pdnsim_nets $gndNetName $gndNetVoltage
    }
  }

  set pdnsim_parallel_started 0
  set use_parallel_pdnsim 0
  set use_async_parallel_pdnsim 0

  if { [dict size $pdnsim_nets] == 0 } {
    puts "IR drop analysis is skipped because PWR_NETS_VOLTAGES and GND_NETS_VOLTAGES are undefined"
  } elseif { $pdnsim_early_loaded } {
    utl::info FLW 39 "PDNSim early metrics already loaded; skipping PDNSim in final_report."
  } else {
    auto_enable_pdnsim_cuda_cg

    if { [env_var_exists_and_non_empty OPENROAD_PSM_USE_CUDA_CG] && $::env(OPENROAD_PSM_USE_CUDA_CG) != 0 } {
      utl::info FLW 26 "PDNSim CUDA CG is enabled (OPENROAD_PSM_USE_CUDA_CG=$::env(OPENROAD_PSM_USE_CUDA_CG))."
    }

    # Optionally parallelize PDNSim by running each net analysis in a separate
    # OpenROAD process and then copying the resulting metrics back into this
    # stage. This keeps the solver/verification behavior per-net identical while
    # better utilizing high-core hosts.
    set pdnsim_parallel_mode -1
    if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_NETS] } {
      set pdnsim_parallel_mode $::env(PDNSIM_PARALLEL_NETS)
    }
    if { $pdnsim_parallel_mode != -1 && $pdnsim_parallel_mode != 0 && $pdnsim_parallel_mode != 1 } {
      utl::error FLW 19 "PDNSIM_PARALLEL_NETS must be -1 (auto), 0, or 1 (got '$pdnsim_parallel_mode')."
    }

    if { $pdnsim_parallel_mode == 1 } {
      set use_parallel_pdnsim 1
    } elseif { $pdnsim_parallel_mode == -1 } {
      if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 && [dict size $pdnsim_nets] >= 2 } {
        # Avoid for small designs where process startup dominates.
        set odb_bytes 0
        set odb_path [file join $::env(RESULTS_DIR) "6_1_fill.odb"]
        if { [file exists $odb_path] } {
          set odb_bytes [file size $odb_path]
        }

        set min_odb_bytes 200000000
        if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_MIN_ODB_BYTES] } {
          set min_odb_bytes $::env(PDNSIM_PARALLEL_MIN_ODB_BYTES)
        }
        if { ![string is integer -strict $min_odb_bytes] || $min_odb_bytes < 0 } {
          utl::error FLW 25 "PDNSIM_PARALLEL_MIN_ODB_BYTES must be an integer >= 0 (got '$min_odb_bytes')."
        }

        if { $odb_bytes >= $min_odb_bytes } {
          set use_parallel_pdnsim 1
        }
      }
    }

    # Ensure prerequisites exist. If they don't, fall back to in-process PDNSim.
    if { $use_parallel_pdnsim } {
      if { ![env_var_exists_and_non_empty PYTHON_EXE] || ![file executable $::env(PYTHON_EXE)] } {
        utl::warn FLW 20 "PDNSIM_PARALLEL_NETS enabled but PYTHON_EXE is not executable; falling back to in-process PDNSim."
        set use_parallel_pdnsim 0
      } elseif { ![env_var_exists_and_non_empty UTILS_DIR] || ![file isdirectory $::env(UTILS_DIR)] } {
        utl::warn FLW 21 "PDNSIM_PARALLEL_NETS enabled but UTILS_DIR is not set; falling back to in-process PDNSim."
        set use_parallel_pdnsim 0
      } elseif { ![env_var_exists_and_non_empty OPENROAD_EXE] || ![file executable $::env(OPENROAD_EXE)] } {
        utl::warn FLW 22 "PDNSIM_PARALLEL_NETS enabled but OPENROAD_EXE is not executable; falling back to in-process PDNSim."
        set use_parallel_pdnsim 0
      }
    }

    # When using the parallel PDNSim wrapper, optionally run it asynchronously
    # so we can overlap its wall time with report_metrics() below.
    #
    # Values:
    #   -1: auto (enable on high-core hosts)
    #    0: disable
    #    1: enable
    set pdnsim_parallel_async_mode -1
    if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_ASYNC] } {
      set pdnsim_parallel_async_mode $::env(PDNSIM_PARALLEL_ASYNC)
    }
    if { $pdnsim_parallel_async_mode != -1 && $pdnsim_parallel_async_mode != 0 && $pdnsim_parallel_async_mode != 1 } {
      utl::error FLW 27 "PDNSIM_PARALLEL_ASYNC must be -1 (auto), 0, or 1 (got '$pdnsim_parallel_async_mode')."
    }

    if { $use_parallel_pdnsim } {
      if { $pdnsim_parallel_async_mode == 1 } {
        set use_async_parallel_pdnsim 1
      } elseif { $pdnsim_parallel_async_mode == -1 } {
        if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 } {
          set use_async_parallel_pdnsim 1
        }
      }
    }

    if { $use_parallel_pdnsim } {
      set pdnsim_metrics_tcl [file join $::env(OBJECTS_DIR) "pdnsim_metrics.tcl"]
      if { [file exists $pdnsim_metrics_tcl] } {
        file delete -force $pdnsim_metrics_tcl
      }

      set pdnsim_parallel_script [file join $::env(UTILS_DIR) "pdnsim_parallel.py"]
      if { ![file exists $pdnsim_parallel_script] } {
        utl::warn FLW 23 "PDNSIM_PARALLEL_NETS enabled but pdnsim_parallel.py not found; falling back to in-process PDNSim."
        set use_parallel_pdnsim 0
      } else {
        set cmd [list $::env(PYTHON_EXE) $pdnsim_parallel_script \
          --odb 6_1_fill.odb \
          --sdc 6_1_fill.sdc \
          --emit-tcl $pdnsim_metrics_tcl]

        # PDNSim does not require SPEF; avoid redundant read_spef work in each
        # subprocess by default. Opt in via PDNSIM_PARALLEL_READ_SPEF=1.
        set pdnsim_read_spef 0
        if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_READ_SPEF] } {
          set pdnsim_read_spef [expr { $::env(PDNSIM_PARALLEL_READ_SPEF) != 0 }]
        }
        if { $pdnsim_read_spef } {
          lappend cmd --spef [file join $::env(RESULTS_DIR) "6_final.spef"]
        }

        if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_MAX_PROCS] } {
          sta::check_positive_integer "--max-procs" $::env(PDNSIM_PARALLEL_MAX_PROCS)
          lappend cmd --max-procs $::env(PDNSIM_PARALLEL_MAX_PROCS)
        }
        if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_THREADS] } {
          set t $::env(PDNSIM_PARALLEL_THREADS)
          if { $t != -1 } {
            sta::check_positive_integer "--threads-per-proc" $t
          }
          lappend cmd --threads-per-proc $t
        }

        dict for {netName netVoltage} $pdnsim_nets {
          lappend cmd --net "${netName}=${netVoltage}"
        }

        if { $use_async_parallel_pdnsim && !$pdnsim_read_spef } {
          # Redirect the orchestration script output to a log file to prevent
          # pipe backpressure while OpenROAD continues doing STA/reporting work.
          set pdnsim_async_log [file join $::env(LOG_DIR) "pdnsim_parallel.log"]
          if { [file exists $pdnsim_async_log] } {
            file delete -force $pdnsim_async_log
          }

          set cmd_str [join $cmd " "]
          set shell_cmd "${cmd_str} > ${pdnsim_async_log} 2>&1"
          puts "Starting PDNSim in parallel (async): $shell_cmd"
          set pdnsim_async_start_sec [clock seconds]
          set pdnsim_async_chan [open "|/bin/bash -lc \"$shell_cmd\"" r]
          set pdnsim_async_metrics_tcl $pdnsim_metrics_tcl
          set pdnsim_parallel_started 1
        }
      }
    }
  }

  set use_parallel_power 0
  set power_parallel_timeout_s 900
  set power_parallel_mode -1
  set power_spef_path [file join $::env(RESULTS_DIR) "6_final.spef"]
  set power_spef_tmp_path "${power_spef_path}.tmp"
  if { [env_var_exists_and_non_empty REPORT_POWER_PARALLEL] } {
    set power_parallel_mode $::env(REPORT_POWER_PARALLEL)
  }
  if {
    $power_parallel_mode != -1 &&
    $power_parallel_mode != 0 &&
    $power_parallel_mode != 1
  } {
    utl::error FLW 30 "REPORT_POWER_PARALLEL must be -1 (auto), 0, or 1 (got '$power_parallel_mode')."
  }
  if { [env_var_exists_and_non_empty REPORT_POWER_PARALLEL_TIMEOUT_S] } {
    set power_parallel_timeout_s $::env(REPORT_POWER_PARALLEL_TIMEOUT_S)
  }
  if {
    ![string is integer -strict $power_parallel_timeout_s] ||
    $power_parallel_timeout_s <= 0
  } {
    utl::error FLW 31 "REPORT_POWER_PARALLEL_TIMEOUT_S must be a positive integer (got '$power_parallel_timeout_s')."
  }

  set finish_odb_bytes 0
  set finish_odb_path [file join $::env(RESULTS_DIR) "6_1_fill.odb"]
  if { [file exists $finish_odb_path] } {
    set finish_odb_bytes [file size $finish_odb_path]
  }

  if { $power_parallel_mode == 1 } {
    set use_parallel_power 1
  } elseif { $power_parallel_mode == -1 } {
    if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 } {
      # JPEG-class ASAP7 designs (~80MB post-fill ODBs) still benefit from the
      # async report_power overlap, while smaller designs around 40MB show only
      # marginal gains. Lower the auto threshold enough to catch the former
      # without broadening to the latter by default.
      set min_odb_bytes 60000000
      if { [env_var_exists_and_non_empty REPORT_POWER_PARALLEL_MIN_ODB_BYTES] } {
        set min_odb_bytes $::env(REPORT_POWER_PARALLEL_MIN_ODB_BYTES)
      }
      if { ![string is integer -strict $min_odb_bytes] || $min_odb_bytes < 0 } {
        utl::error FLW 32 "REPORT_POWER_PARALLEL_MIN_ODB_BYTES must be an integer >= 0 (got '$min_odb_bytes')."
      }
      if { $finish_odb_bytes >= $min_odb_bytes } {
        set use_parallel_power 1
      }
    }
  }

  if { $use_parallel_power } {
    if { ![env_var_exists_and_non_empty PYTHON_EXE] || ![file executable $::env(PYTHON_EXE)] } {
      utl::warn FLW 33 "REPORT_POWER_PARALLEL enabled but PYTHON_EXE is not executable; falling back to in-process report_power."
      set use_parallel_power 0
    } elseif { ![env_var_exists_and_non_empty UTILS_DIR] || ![file isdirectory $::env(UTILS_DIR)] } {
      utl::warn FLW 34 "REPORT_POWER_PARALLEL enabled but UTILS_DIR is not set; falling back to in-process report_power."
      set use_parallel_power 0
    } elseif { ![env_var_exists_and_non_empty OPENROAD_EXE] || ![file executable $::env(OPENROAD_EXE)] } {
      utl::warn FLW 35 "REPORT_POWER_PARALLEL enabled but OPENROAD_EXE is not executable; falling back to in-process report_power."
      set use_parallel_power 0
    }
  }

  if { [file exists $power_spef_tmp_path] } {
    file delete -force $power_spef_tmp_path
  }

  if { $use_parallel_power } {
    set power_parallel_script [file join $::env(UTILS_DIR) "report_power_parallel.py"]
    if { ![file exists $power_parallel_script] } {
      utl::warn FLW 36 "REPORT_POWER_PARALLEL enabled but report_power_parallel.py not found; falling back to in-process report_power."
      set use_parallel_power 0
    } else {
      set power_async_report [file join $::env(OBJECTS_DIR) "report_power_parallel.rpt"]
      set power_async_metrics_tcl [file join $::env(OBJECTS_DIR) "report_power_parallel_metrics.tcl"]
      set power_async_log [file join $::env(LOG_DIR) "report_power_parallel.log"]
      foreach file [list $power_async_report $power_async_metrics_tcl $power_async_log $power_spef_path] {
        if { [file exists $file] } {
          file delete -force $file
        }
      }

      set power_cmd [list $::env(PYTHON_EXE) $power_parallel_script \
        --odb 6_1_fill.odb \
        --sdc 6_1_fill.sdc \
        --spef $power_spef_path \
        --emit-report $power_async_report \
        --emit-tcl $power_async_metrics_tcl]

      if { [env_var_exists_and_non_empty REPORT_POWER_PARALLEL_THREADS] } {
        set power_threads $::env(REPORT_POWER_PARALLEL_THREADS)
        if { $power_threads != -1 } {
          sta::check_positive_integer "--threads" $power_threads
        }
        lappend power_cmd --threads $power_threads
      }

      set ::env(REPORT_POWER_WAIT_FOR_SPEF) 1
      set ::env(REPORT_POWER_WAIT_FOR_SPEF_TIMEOUT_S) $power_parallel_timeout_s

      set power_cmd_str [join $power_cmd " "]
      set shell_cmd "${power_cmd_str} > ${power_async_log} 2>&1"
      puts "Starting report_power in parallel (async): $shell_cmd"
      set power_async_start_sec [clock seconds]
      if { [catch { open "|/bin/bash -lc \"$shell_cmd\"" r } power_async_chan] } {
        utl::warn FLW 37 "Failed to launch async report_power wrapper; falling back to in-process report_power. Error: ${power_async_chan}"
        set power_async_chan ""
        set use_parallel_power 0
        set power_async_report ""
        set power_async_metrics_tcl ""
        set power_async_log ""
        catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF) }
        catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF_TIMEOUT_S) }
      } else {
        set ::env(REPORT_METRICS_EXTERNAL_POWER_REPORT) $power_async_report
        set ::env(REPORT_METRICS_EXTERNAL_POWER_TCL) $power_async_metrics_tcl
        set ::env(REPORT_METRICS_EXTERNAL_POWER_TIMEOUT_S) $power_parallel_timeout_s
      }
    }
  }

  log_cmd extract_parasitics {*}$rcx_args

  # Write Spef to a temp path and atomically publish it so any async consumer
  # only ever sees a complete file.
  log_cmd write_spef $power_spef_tmp_path
  file rename -force $power_spef_tmp_path $power_spef_path
  file delete $::env(DESIGN_NAME).totCap

  # If PDNSim was configured for async parallel mode but did not start above
  # (e.g., because it needs the SPEF), start it now that 6_final.spef exists.
  if { $use_parallel_pdnsim && $use_async_parallel_pdnsim && !$pdnsim_parallel_started } {
    set pdnsim_async_log [file join $::env(LOG_DIR) "pdnsim_parallel.log"]
    if { [file exists $pdnsim_async_log] } {
      file delete -force $pdnsim_async_log
    }

    set cmd_str [join $cmd " "]
    set shell_cmd "${cmd_str} > ${pdnsim_async_log} 2>&1"
    puts "Starting PDNSim in parallel (async): $shell_cmd"
    set pdnsim_async_start_sec [clock seconds]
    set pdnsim_async_chan [open "|/bin/bash -lc \"$shell_cmd\"" r]
    set pdnsim_async_metrics_tcl $pdnsim_metrics_tcl
    set pdnsim_parallel_started 1
  }

  # Read Spef for OpenSTA
  log_cmd read_spef $power_spef_path

  # If PDNSim was not already launched asynchronously above, run it here (either
  # via the parallel wrapper synchronously or in-process). Skip if early PDNSim
  # metrics were already loaded.
  if { [dict size $pdnsim_nets] > 0 && !$pdnsim_early_loaded } {
    if { $use_parallel_pdnsim } {
      if { !$pdnsim_parallel_started } {
        set pdnsim_parallel_script [file join $::env(UTILS_DIR) "pdnsim_parallel.py"]
        if { ![file exists $pdnsim_parallel_script] } {
          utl::warn FLW 23 "PDNSIM_PARALLEL_NETS enabled but pdnsim_parallel.py not found; falling back to in-process PDNSim."
          set use_parallel_pdnsim 0
        } else {
          set pdnsim_metrics_tcl [file join $::env(OBJECTS_DIR) "pdnsim_metrics.tcl"]
          set cmd [list $::env(PYTHON_EXE) $pdnsim_parallel_script \
            --odb 6_1_fill.odb \
            --sdc 6_1_fill.sdc \
            --emit-tcl $pdnsim_metrics_tcl]

          # PDNSim does not require SPEF; avoid redundant read_spef work in each
          # subprocess by default. Opt in via PDNSIM_PARALLEL_READ_SPEF=1.
          set pdnsim_read_spef 0
          if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_READ_SPEF] } {
            set pdnsim_read_spef [expr { $::env(PDNSIM_PARALLEL_READ_SPEF) != 0 }]
          }
          if { $pdnsim_read_spef } {
            lappend cmd --spef [file join $::env(RESULTS_DIR) "6_final.spef"]
          }

          if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_MAX_PROCS] } {
            sta::check_positive_integer "--max-procs" $::env(PDNSIM_PARALLEL_MAX_PROCS)
            lappend cmd --max-procs $::env(PDNSIM_PARALLEL_MAX_PROCS)
          }
          if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_THREADS] } {
            set t $::env(PDNSIM_PARALLEL_THREADS)
            if { $t != -1 } {
              sta::check_positive_integer "--threads-per-proc" $t
            }
            lappend cmd --threads-per-proc $t
          }

          dict for {netName netVoltage} $pdnsim_nets {
            lappend cmd --net "${netName}=${netVoltage}"
          }

          log_cmd exec {*}$cmd
          if { [file exists $pdnsim_metrics_tcl] } {
            source $pdnsim_metrics_tcl
          } else {
            utl::warn FLW 24 "PDNSim parallel run did not produce metrics; falling back to in-process PDNSim."
            set use_parallel_pdnsim 0
          }
        } else {
          # Async parallel PDNSim already started above.
        }
      }
    }

    if { !$use_parallel_pdnsim } {
      if { [env_var_exists_and_non_empty PWR_NETS_VOLTAGES] } {
        dict for {pwrNetName pwrNetVoltage} $::env(PWR_NETS_VOLTAGES) {
          set_pdnsim_net_voltage -net ${pwrNetName} -voltage ${pwrNetVoltage}
          log_cmd analyze_power_grid -net ${pwrNetName} \
            -error_file $::env(REPORTS_DIR)/${pwrNetName}.rpt
        }
      } else {
        puts "IR drop analysis for power nets is skipped because PWR_NETS_VOLTAGES is undefined"
      }
      if { [env_var_exists_and_non_empty GND_NETS_VOLTAGES] } {
        dict for {gndNetName gndNetVoltage} $::env(GND_NETS_VOLTAGES) {
          set_pdnsim_net_voltage -net ${gndNetName} -voltage ${gndNetVoltage}
          log_cmd analyze_power_grid -net ${gndNetName} \
            -error_file $::env(REPORTS_DIR)/${gndNetName}.rpt
        }
      } else {
        puts "IR drop analysis for ground nets is skipped because GND_NETS_VOLTAGES is undefined"
      }
      set ::orfs_pdnsim_heatmap_available 1
    }
  }
} else {
  puts "OpenRCX is not enabled for this platform."
  puts "Falling back to global route-based estimates."
  log_cmd estimate_parasitics -global_routing
}

# If CTS ran equivalence checking asynchronously, wait for it here so the full
# flow still fails-fast on logical mismatches while allowing overlap with route.
await_equivalence_test

report_cell_usage

report_metrics 6 "finish"

catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_REPORT) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_TCL) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_TIMEOUT_S) }
catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF) }
catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF_TIMEOUT_S) }

if { $power_async_chan ne "" } {
  set wait_rc [catch { close $power_async_chan } wait_err]
  set dt [expr { [clock seconds] - $power_async_start_sec }]
  puts "Took ${dt} seconds: report_power parallel async"
  if { $wait_rc != 0 } {
    utl::error FLW 38 "report_power parallel async failed after ${dt}s. See ${power_async_log}. Error: ${wait_err}"
  }
}

# If PDNSim was launched asynchronously, wait for it here and then load its
# emitted metrics into this parent process.
if { $pdnsim_async_chan ne "" } {
  set wait_rc [catch { close $pdnsim_async_chan } wait_err]
  set dt [expr { [clock seconds] - $pdnsim_async_start_sec }]
  puts "Took ${dt} seconds: PDNSim parallel async"
  if { $wait_rc != 0 } {
    utl::error FLW 28 "PDNSim parallel async failed after ${dt}s. See ${pdnsim_async_log}. Error: ${wait_err}"
  }

  if { $pdnsim_async_metrics_tcl ne "" && [file exists $pdnsim_async_metrics_tcl] } {
    source $pdnsim_async_metrics_tcl
  } else {
    utl::warn FLW 29 "PDNSim parallel async completed but did not produce metrics at '${pdnsim_async_metrics_tcl}'."
  }
}

# Save a final image if openroad is compiled with the gui
if { [ord::openroad_gui_compiled] } {
  gui::show "source $::env(SCRIPTS_DIR)/save_images.tcl" false
}
