utl::set_metrics_stage "finish__{}"
source $::env(SCRIPTS_DIR)/load.tcl
erase_non_stage_variables final
load_design 6_1_fill.odb 6_1_fill.sdc
set high_core_host [orfs_high_core_host]
set gpu_accel_host [orfs_gpu_accel_host]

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
set pdnsim_async_wait_for_spef 0

# Optional: reuse PDNSim metrics computed earlier in the flow (e.g. started
# asynchronously during detailed routing) to keep PDNSim off the final-report
# critical path. When present, these metrics are sourced and PDNSim is skipped
# in this OpenROAD process.
set pdnsim_early_metrics_tcl [file join $::env(OBJECTS_DIR) "pdnsim_metrics_early.tcl"]
set pdnsim_early_done_file [file join $::env(OBJECTS_DIR) "pdnsim_metrics_early.done"]
set pdnsim_early_manifest_json [file join $::env(OBJECTS_DIR) "pdnsim_metrics_early.manifest.json"]
set pdnsim_early_loaded 0

proc validate_pdnsim_early_manifest { metrics_tcl manifest_json } {
  set require_manifest 0
  if {
    [env_var_exists_and_non_empty PDNSIM_EARLY_REQUIRE_MANIFEST] &&
    $::env(PDNSIM_EARLY_REQUIRE_MANIFEST) != 0
  } {
    set require_manifest 1
  }
  set require_portable_exact 0
  if {
    [env_var_exists_and_non_empty PDNSIM_EARLY_REQUIRE_PORTABLE_EXACT] &&
    $::env(PDNSIM_EARLY_REQUIRE_PORTABLE_EXACT) != 0
  } {
    set require_manifest 1
    set require_portable_exact 1
  }

  if { ![file exists $manifest_json] } {
    if { $require_manifest } {
      utl::error FLW 58 "PDNSim early metrics manifest is required but missing: ${manifest_json}"
    }
    return
  }

  if { ![env_var_exists_and_non_empty PYTHON_EXE] || ![file executable $::env(PYTHON_EXE)] } {
    utl::error FLW 59 "Cannot validate PDNSim early manifest because PYTHON_EXE is not executable."
  }
  if { ![env_var_exists_and_non_empty UTILS_DIR] || ![file isdirectory $::env(UTILS_DIR)] } {
    utl::error FLW 60 "Cannot validate PDNSim early manifest because UTILS_DIR is not set."
  }

  set validator [file join $::env(UTILS_DIR) "pdnsim_cache_manifest.py"]
  if { ![file exists $validator] } {
    utl::error FLW 61 "Cannot validate PDNSim early manifest because ${validator} is missing."
  }

  set orfs_root [file normalize [file join $::env(FLOW_HOME) ".."]]
  set cmd [list \
    $::env(PYTHON_EXE) $validator validate \
    --manifest $manifest_json \
    --metrics $metrics_tcl \
    --module "6_report" \
    --platform $::env(PLATFORM) \
    --design $::env(DESIGN_NICKNAME) \
    --results-dir $::env(RESULTS_DIR) \
    --orfs-root $orfs_root]
  if { [env_var_exists_and_non_empty FLOW_VARIANT] } {
    lappend cmd --variant $::env(FLOW_VARIANT)
  }
  if { $require_portable_exact } {
    lappend cmd --require-portable-exact
  }
  if { [catch { exec {*}$cmd } out] } {
    utl::error FLW 62 "PDNSim early manifest validation failed. ${out}"
  }
  puts $out
}

if {
  [file exists $pdnsim_early_done_file] &&
  ![file exists $pdnsim_early_metrics_tcl] &&
  [env_var_exists_and_non_empty PDNSIM_EARLY_REQUIRE_MANIFEST] &&
  $::env(PDNSIM_EARLY_REQUIRE_MANIFEST) != 0
} {
  utl::error FLW 63 "PDNSim early metrics done marker exists but metrics file is missing: ${pdnsim_early_metrics_tcl}"
}

if { [file exists $pdnsim_early_done_file] && [file exists $pdnsim_early_metrics_tcl] } {
  validate_pdnsim_early_manifest $pdnsim_early_metrics_tcl $pdnsim_early_manifest_json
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
set checks_async_chan ""
set checks_async_dir ""
set checks_async_log ""
set checks_async_start_sec 0
set power_spef_path ""
set power_spef_tmp_path ""
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_REPORT) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_TCL) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_TIMEOUT_S) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_CHECKS_DIR) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_CHECKS_TIMEOUT_S) }
catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF) }
catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF_TIMEOUT_S) }

proc orfs_report_parallel_auto_under_max { odb_bytes } {
  set max_odb_bytes 1000000000
  if { [env_var_exists_and_non_empty REPORT_PARALLEL_MAX_ODB_BYTES] } {
    set max_odb_bytes $::env(REPORT_PARALLEL_MAX_ODB_BYTES)
  }
  if { ![string is integer -strict $max_odb_bytes] || $max_odb_bytes < 0 } {
    utl::error FLW 54 "REPORT_PARALLEL_MAX_ODB_BYTES must be an integer >= 0 (got '$max_odb_bytes')."
  }
  return [expr { $max_odb_bytes == 0 || $odb_bytes <= $max_odb_bytes }]
}

proc maybe_start_report_checks_parallel {
  power_spef_path
  finish_odb_bytes
  high_core_host
  gpu_accel_host
  wait_for_spef
} {
  upvar checks_async_chan checks_async_chan
  upvar checks_async_dir checks_async_dir
  upvar checks_async_log checks_async_log
  upvar checks_async_start_sec checks_async_start_sec

  if { $checks_async_chan ne "" } {
    return
  }

  set checks_parallel_mode -1
  set checks_parallel_timeout_s 900
  if { [env_var_exists_and_non_empty REPORT_CHECKS_PARALLEL] } {
    set checks_parallel_mode $::env(REPORT_CHECKS_PARALLEL)
  }
  if {
    $checks_parallel_mode != -1 &&
    $checks_parallel_mode != 0 &&
    $checks_parallel_mode != 1
  } {
    utl::error FLW 42 "REPORT_CHECKS_PARALLEL must be -1, 0, or 1 (got '$checks_parallel_mode')."
  }
  if { [env_var_exists_and_non_empty REPORT_CHECKS_PARALLEL_TIMEOUT_S] } {
    set checks_parallel_timeout_s $::env(REPORT_CHECKS_PARALLEL_TIMEOUT_S)
  }
  if {
    ![string is integer -strict $checks_parallel_timeout_s] ||
    $checks_parallel_timeout_s <= 0
  } {
    utl::error FLW 43 "REPORT_CHECKS_PARALLEL_TIMEOUT_S must be a positive integer (got '$checks_parallel_timeout_s')."
  }

  set use_parallel_checks 0
  if { $checks_parallel_mode == 1 } {
    set use_parallel_checks 1
  } elseif { $checks_parallel_mode == -1 } {
    set checks_auto_platforms "asap7 nangate45"
    if { [env_var_exists_and_non_empty REPORT_CHECKS_PARALLEL_AUTO_PLATFORMS] } {
      set checks_auto_platforms $::env(REPORT_CHECKS_PARALLEL_AUTO_PLATFORMS)
    }

    set checks_min_default_odb_bytes 20000000
    set checks_min_odb_bytes $checks_min_default_odb_bytes
    if { [env_var_exists_and_non_empty REPORT_CHECKS_PARALLEL_MIN_ODB_BYTES] } {
      set checks_min_odb_bytes $::env(REPORT_CHECKS_PARALLEL_MIN_ODB_BYTES)
      if {
        [env_var_exists_and_non_empty PLATFORM] &&
        $::env(PLATFORM) eq "nangate45" &&
        $checks_min_odb_bytes == $checks_min_default_odb_bytes
      } {
        set checks_min_odb_bytes 10000000
      }
    } elseif {
      [env_var_exists_and_non_empty PLATFORM] &&
      $::env(PLATFORM) eq "nangate45"
    } {
      set checks_min_odb_bytes 10000000
    }
    if { ![string is integer -strict $checks_min_odb_bytes] || $checks_min_odb_bytes < 0 } {
      utl::error FLW 50 "REPORT_CHECKS_PARALLEL_MIN_ODB_BYTES must be an integer >= 0 (got '$checks_min_odb_bytes')."
    }

    set report_metrics_fast_mode 0
    if { [env_var_exists_and_non_empty REPORT_METRICS_FAST] } {
      set report_metrics_fast_mode $::env(REPORT_METRICS_FAST)
    }

    if {
      $report_metrics_fast_mode == 0 &&
      $high_core_host &&
      [env_var_exists_and_non_empty PLATFORM] &&
      [lsearch -exact $checks_auto_platforms $::env(PLATFORM)] != -1 &&
      [orfs_report_parallel_auto_under_max $finish_odb_bytes] &&
      $finish_odb_bytes >= $checks_min_odb_bytes
    } {
      set use_parallel_checks 1
      utl::info FLW 51 "Auto-selecting async report_checks fragments for ${::env(PLATFORM)} report (6_1_fill.odb=${finish_odb_bytes} bytes)."
    }
  }

  if { !$use_parallel_checks } {
    return
  }

  if { ![env_var_exists_and_non_empty PYTHON_EXE] || ![file executable $::env(PYTHON_EXE)] } {
    puts {[WARNING FLW-0044] REPORT_CHECKS_PARALLEL enabled but PYTHON_EXE is not executable; disabling external report_checks.}
  } elseif { ![env_var_exists_and_non_empty UTILS_DIR] || ![file isdirectory $::env(UTILS_DIR)] } {
    puts {[WARNING FLW-0045] REPORT_CHECKS_PARALLEL enabled but UTILS_DIR is not set; disabling external report_checks.}
  } elseif { ![env_var_exists_and_non_empty OPENROAD_EXE] || ![file executable $::env(OPENROAD_EXE)] } {
    puts {[WARNING FLW-0046] REPORT_CHECKS_PARALLEL enabled but OPENROAD_EXE is not executable; disabling external report_checks.}
  } else {
    set checks_parallel_script [file join $::env(UTILS_DIR) "report_checks_parallel.py"]
    if { ![file exists $checks_parallel_script] } {
      puts {[WARNING FLW-0047] REPORT_CHECKS_PARALLEL enabled but report_checks_parallel.py not found; disabling external report_checks.}
    } else {
      set checks_async_dir [file join $::env(OBJECTS_DIR) "report_checks_parallel"]
      set checks_async_log [file join $::env(LOG_DIR) "report_checks_parallel.log"]
      if { [file exists $checks_async_dir] } {
        file delete -force $checks_async_dir
      }
      if { [file exists $checks_async_log] } {
        file delete -force $checks_async_log
      }

      set checks_cmd [list $::env(PYTHON_EXE) $checks_parallel_script \
        --odb 6_1_fill.odb \
        --sdc 6_1_fill.sdc \
        --spef $power_spef_path \
        --out-dir $checks_async_dir]

      if { [env_var_exists_and_non_empty REPORT_CHECKS_PARALLEL_THREADS] } {
        set checks_threads $::env(REPORT_CHECKS_PARALLEL_THREADS)
        if { $checks_threads != -1 } {
          sta::check_positive_integer "--threads" $checks_threads
        }
        lappend checks_cmd --threads $checks_threads
      }

      set checks_cmd_str [join $checks_cmd " "]
      set wait_env ""
      if { $wait_for_spef } {
        set wait_env "REPORT_CHECKS_WAIT_FOR_SPEF=1 REPORT_CHECKS_WAIT_FOR_SPEF_TIMEOUT_S=${checks_parallel_timeout_s} "
      }
      set shell_cmd "${wait_env}${checks_cmd_str} > ${checks_async_log} 2>&1"
      puts "Starting report_checks in parallel (async): $shell_cmd"
      set checks_async_start_sec [clock seconds]
      if { [catch { open "|/bin/bash -lc \"$shell_cmd\"" r } checks_async_chan] } {
        puts [format {[WARNING FLW-0048] Failed to launch async report_checks wrapper; continuing in-process. Error: %s} $checks_async_chan]
        set checks_async_chan ""
        set checks_async_dir ""
        set checks_async_log ""
      } else {
        set ::env(REPORT_METRICS_EXTERNAL_CHECKS_DIR) $checks_async_dir
        set ::env(REPORT_METRICS_EXTERNAL_CHECKS_TIMEOUT_S) $checks_parallel_timeout_s
      }
    }
  }
}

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
  # If PDNSim is explicitly run via the parallel wrapper in async mode, start it
  # as early as possible to overlap with extraction and STA/reporting in this
  # parent OpenROAD process. By default the wrapper reads the final SPEF and
  # starts after it is written. Set PDNSIM_PARALLEL_READ_SPEF=0 to opt into the
  # earlier no-SPEF overlap.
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
    set pdnsim_parallel_cpu_preferred 0
    set pdnsim_odb_bytes 0
    set pdnsim_odb_path [file join $::env(RESULTS_DIR) "6_1_fill.odb"]
    if { [file exists $pdnsim_odb_path] } {
      set pdnsim_odb_bytes [file size $pdnsim_odb_path]
    }

    # On the largest validated ASAP7/Nangate45 report cases, exact per-net CPU
    # PDNSim workers beat the single-process path. Also prefer that exact CPU
    # fallback for medium reports when another process is already saturating the
    # visible CUDA device.
    if { $gpu_accel_host } {
      set cuda_cg_requested 0
      if {
        [env_var_exists_and_non_empty OPENROAD_PSM_USE_CUDA_CG] &&
        $::env(OPENROAD_PSM_USE_CUDA_CG) != 0
      } {
        set cuda_cg_requested 1
      }
      set cpu_can_override_cuda 1
      if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_CPU_OVERRIDE_CUDA_CG] } {
        set cpu_can_override_cuda [expr { $::env(PDNSIM_PARALLEL_CPU_OVERRIDE_CUDA_CG) != 0 }]
      }
      set parallel_cpu_platforms "asap7 nangate45"
      if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_CPU_AUTO_PLATFORMS] } {
        set parallel_cpu_platforms $::env(PDNSIM_PARALLEL_CPU_AUTO_PLATFORMS)
      }

      set parallel_cpu_min_default_odb_bytes 400000000
      set parallel_cpu_min_odb_bytes $parallel_cpu_min_default_odb_bytes
      set parallel_cpu_reason "very large"
      if {
        [env_var_exists_and_non_empty PLATFORM] &&
        $::env(PLATFORM) eq "asap7"
      } {
        set parallel_cpu_min_odb_bytes 50000000
        set parallel_cpu_reason "medium/large"
      } elseif {
        [env_var_exists_and_non_empty PLATFORM] &&
        $::env(PLATFORM) eq "nangate45"
      } {
        set parallel_cpu_min_odb_bytes 50000000
      }
      if { [orfs_cuda_device_busy_for_pdnsim] } {
        set parallel_cpu_min_odb_bytes 40000000
        set parallel_cpu_reason "busy CUDA device"
        if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_CPU_BUSY_GPU_MIN_ODB_BYTES] } {
          set parallel_cpu_min_odb_bytes $::env(PDNSIM_PARALLEL_CPU_BUSY_GPU_MIN_ODB_BYTES)
        }
      }
      if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_CPU_MIN_ODB_BYTES] } {
        set parallel_cpu_min_odb_bytes $::env(PDNSIM_PARALLEL_CPU_MIN_ODB_BYTES)
        if {
          [env_var_exists_and_non_empty PLATFORM] &&
          $::env(PLATFORM) eq "asap7" &&
          $parallel_cpu_min_odb_bytes == $parallel_cpu_min_default_odb_bytes
        } {
          set parallel_cpu_min_odb_bytes 50000000
        } elseif {
          [env_var_exists_and_non_empty PLATFORM] &&
          $::env(PLATFORM) eq "nangate45" &&
          $parallel_cpu_min_odb_bytes == $parallel_cpu_min_default_odb_bytes
        } {
          set parallel_cpu_min_odb_bytes 50000000
        }
      }
      if {
        ![string is integer -strict $parallel_cpu_min_odb_bytes] ||
        $parallel_cpu_min_odb_bytes < 0
      } {
        utl::error FLW 40 "PDNSIM_PARALLEL_CPU_MIN_ODB_BYTES must be an integer >= 0 (got '$parallel_cpu_min_odb_bytes')."
      }

      if {
        (!$cuda_cg_requested || $cpu_can_override_cuda) &&
        [env_var_exists_and_non_empty PLATFORM] &&
        [lsearch -exact $parallel_cpu_platforms $::env(PLATFORM)] != -1 &&
        [orfs_report_parallel_auto_under_max $pdnsim_odb_bytes] &&
        $pdnsim_odb_bytes >= $parallel_cpu_min_odb_bytes
      } {
        set pdnsim_parallel_cpu_preferred 1
        if { $cuda_cg_requested } {
          utl::info FLW 53 "Overriding OPENROAD_PSM_USE_CUDA_CG=1 with exact per-net CPU PDNSim auto for ${::env(PLATFORM)} report; set PDNSIM_PARALLEL_CPU_OVERRIDE_CUDA_CG=0 to keep CUDA."
        }
        set ::env(OPENROAD_PSM_USE_CUDA_CG) 0
        if {
          ![env_var_exists_and_non_empty PDNSIM_PARALLEL_THREADS] ||
          $::env(PDNSIM_PARALLEL_THREADS) == -1
        } {
          if {
            [env_var_exists_and_non_empty PLATFORM] &&
            $::env(PLATFORM) eq "asap7" &&
            $pdnsim_odb_bytes >= 450000000
          } {
            set pdnsim_threads 24
            set pdnsim_threads_max 24
          } else {
            set pdnsim_threads [expr { [normalized_num_cores] / 2 }]
            if { $pdnsim_threads < 1 } {
              set pdnsim_threads 1
            }
            set pdnsim_threads_max 20
          }
          if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_CPU_AUTO_MAX_THREADS] } {
            sta::check_positive_integer "PDNSIM_PARALLEL_CPU_AUTO_MAX_THREADS" \
              $::env(PDNSIM_PARALLEL_CPU_AUTO_MAX_THREADS)
            set pdnsim_threads_max $::env(PDNSIM_PARALLEL_CPU_AUTO_MAX_THREADS)
            if {
              [env_var_exists_and_non_empty PLATFORM] &&
              $::env(PLATFORM) eq "asap7" &&
              $pdnsim_odb_bytes >= 450000000 &&
              $pdnsim_threads_max == 20
            } {
              set pdnsim_threads_max 24
            }
          }
          if { $pdnsim_threads > $pdnsim_threads_max } {
            set pdnsim_threads $pdnsim_threads_max
          }
          set ::env(PDNSIM_PARALLEL_THREADS) $pdnsim_threads
        }
        utl::info FLW 40 "Auto-selecting per-net CPU PDNSim for ${parallel_cpu_reason} ${::env(PLATFORM)} report (6_1_fill.odb=${pdnsim_odb_bytes} bytes)."
      }
    }

    auto_enable_pdnsim_cuda_cg 6_1_fill.odb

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
      if { $pdnsim_parallel_cpu_preferred } {
        set use_parallel_pdnsim 1
      } elseif { $high_core_host && [dict size $pdnsim_nets] >= 2 } {
        # Avoid for small designs where process startup dominates.
        set min_odb_bytes 200000000
        if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_MIN_ODB_BYTES] } {
          set min_odb_bytes $::env(PDNSIM_PARALLEL_MIN_ODB_BYTES)
        }
        if { ![string is integer -strict $min_odb_bytes] || $min_odb_bytes < 0 } {
          utl::error FLW 25 "PDNSIM_PARALLEL_MIN_ODB_BYTES must be an integer >= 0 (got '$min_odb_bytes')."
        }

        if { $pdnsim_odb_bytes >= $min_odb_bytes } {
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
        if { $pdnsim_parallel_cpu_preferred } {
          set use_async_parallel_pdnsim 1
        } elseif { $high_core_host } {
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

        # Keep default semantics identical to the in-process path, which reads
        # SPEF before analyze_power_grid. Users can force the earlier no-SPEF
        # overlap with PDNSIM_PARALLEL_READ_SPEF=0 when they accept metric drift.
        set pdnsim_read_spef 1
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

        set pdnsim_early_launch_mode -1
        if { [env_var_exists_and_non_empty PDNSIM_PARALLEL_EARLY_LAUNCH] } {
          set pdnsim_early_launch_mode $::env(PDNSIM_PARALLEL_EARLY_LAUNCH)
        }
        if {
          $pdnsim_early_launch_mode != -1 &&
          $pdnsim_early_launch_mode != 0 &&
          $pdnsim_early_launch_mode != 1
        } {
          utl::error FLW 52 "PDNSIM_PARALLEL_EARLY_LAUNCH must be -1, 0, or 1 (got '$pdnsim_early_launch_mode')."
        }

        set launch_pdnsim_before_spef 0
        if { $use_async_parallel_pdnsim } {
          if { !$pdnsim_read_spef } {
            set launch_pdnsim_before_spef 1
          } elseif { $pdnsim_early_launch_mode == 1 } {
            set launch_pdnsim_before_spef 1
          } elseif { $pdnsim_early_launch_mode == -1 && $pdnsim_parallel_cpu_preferred } {
            set launch_pdnsim_before_spef 1
          }
        }

        if { $launch_pdnsim_before_spef } {
          # Redirect the orchestration script output to a log file to prevent
          # pipe backpressure while OpenROAD continues doing STA/reporting work.
          set pdnsim_async_log [file join $::env(LOG_DIR) "pdnsim_parallel.log"]
          if { [file exists $pdnsim_async_log] } {
            file delete -force $pdnsim_async_log
          }

          set cmd_str [join $cmd " "]
          set wait_env ""
          if { $pdnsim_read_spef } {
            set wait_env "PDNSIM_WAIT_FOR_SPEF=1 "
            if { [env_var_exists_and_non_empty PDNSIM_WAIT_FOR_SPEF_TIMEOUT_S] } {
              set wait_env "${wait_env}PDNSIM_WAIT_FOR_SPEF_TIMEOUT_S=$::env(PDNSIM_WAIT_FOR_SPEF_TIMEOUT_S) "
            }
            set pdnsim_async_wait_for_spef 1
          }
          set shell_cmd "${wait_env}${cmd_str} > ${pdnsim_async_log} 2>&1"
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

  if {
    $finish_odb_bytes >= 450000000 &&
    [env_var_exists_and_non_empty PLATFORM] &&
    $::env(PLATFORM) eq "asap7" &&
    (
      ![env_var_exists_and_non_empty REPORT_POWER_PARALLEL_THREADS] ||
      $::env(REPORT_POWER_PARALLEL_THREADS) == -1
    )
  } {
    set ::env(REPORT_POWER_PARALLEL_THREADS) 8
    utl::info FLW 41 "Auto-selecting REPORT_POWER_PARALLEL_THREADS=8 for large ASAP7 report (6_1_fill.odb=${finish_odb_bytes} bytes)."
  }

  if { $power_parallel_mode == 1 } {
    set use_parallel_power 1
  } elseif { $power_parallel_mode == -1 } {
    set power_auto_platforms "asap7 nangate45"
    if { [env_var_exists_and_non_empty REPORT_POWER_PARALLEL_AUTO_PLATFORMS] } {
      set power_auto_platforms $::env(REPORT_POWER_PARALLEL_AUTO_PLATFORMS)
    }
    if {
      ($high_core_host || $gpu_accel_host) &&
      [env_var_exists_and_non_empty PLATFORM] &&
      [lsearch -exact $power_auto_platforms $::env(PLATFORM)] != -1
    } {
      # GPU-host ASAP7 rows down to roughly 20MB still show small exact wins
      # from overlapping report_power with the rest of report_metrics. Below
      # that, subprocess startup is flat/noisy.
      set min_odb_bytes 60000000
      if { [env_var_exists_and_non_empty REPORT_POWER_PARALLEL_MIN_ODB_BYTES] } {
        set min_odb_bytes $::env(REPORT_POWER_PARALLEL_MIN_ODB_BYTES)
      }
      if { $gpu_accel_host && $min_odb_bytes == 60000000 } {
        if {
          [env_var_exists_and_non_empty PLATFORM] &&
          $::env(PLATFORM) eq "nangate45"
        } {
          set min_odb_bytes 10000000
        } else {
          set min_odb_bytes 20000000
        }
      }
      if { ![string is integer -strict $min_odb_bytes] || $min_odb_bytes < 0 } {
        utl::error FLW 32 "REPORT_POWER_PARALLEL_MIN_ODB_BYTES must be an integer >= 0 (got '$min_odb_bytes')."
      }
      if {
        [orfs_report_parallel_auto_under_max $finish_odb_bytes] &&
        $finish_odb_bytes >= $min_odb_bytes
      } {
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

  # Start external report_checks early, before extraction, so its subprocess can
  # load the design while the parent writes the final SPEF. The subprocess waits
  # for the atomically published SPEF before reading parasitics.
  maybe_start_report_checks_parallel $power_spef_path $finish_odb_bytes \
    $high_core_host $gpu_accel_host 1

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

  # If the early report_checks launch failed or was deferred, keep the previous
  # after-SPEF launch point as a fallback.
  maybe_start_report_checks_parallel $power_spef_path $finish_odb_bytes \
    $high_core_host $gpu_accel_host 0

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

          # Keep default semantics identical to the in-process path, which reads
          # SPEF before analyze_power_grid. Users can force the earlier no-SPEF
          # overlap with PDNSIM_PARALLEL_READ_SPEF=0 when they accept metric drift.
          set pdnsim_read_spef 1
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
        }
      } else {
        # Async parallel PDNSim already started above.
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

# If PDNSim was launched asynchronously, wait and source the emitted metrics
# before report_metrics so the final JSON keeps the same metric order as the
# in-process path while still allowing overlap with SPEF read/report work.
if { $pdnsim_async_chan ne "" } {
  set wait_rc [catch { close $pdnsim_async_chan } wait_err]
  set dt [expr { [clock seconds] - $pdnsim_async_start_sec }]
  puts "Took ${dt} seconds: PDNSim parallel async"
  if { $pdnsim_async_wait_for_spef } {
    puts "PDNSim parallel async was launched before SPEF publication and waited for final SPEF."
  }
  if { $wait_rc != 0 } {
    utl::error FLW 28 "PDNSim parallel async failed after ${dt}s. See ${pdnsim_async_log}. Error: ${wait_err}"
  }

  if { $pdnsim_async_metrics_tcl ne "" && [file exists $pdnsim_async_metrics_tcl] } {
    source $pdnsim_async_metrics_tcl
  } else {
    utl::warn FLW 29 "PDNSim parallel async completed but did not produce metrics at '${pdnsim_async_metrics_tcl}'."
  }
}

report_cell_usage

report_metrics 6 "finish"

catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_REPORT) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_TCL) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_POWER_TIMEOUT_S) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_CHECKS_DIR) }
catch { unset ::env(REPORT_METRICS_EXTERNAL_CHECKS_TIMEOUT_S) }
catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF) }
catch { unset ::env(REPORT_POWER_WAIT_FOR_SPEF_TIMEOUT_S) }

if { $checks_async_chan ne "" } {
  set wait_rc [catch { close $checks_async_chan } wait_err]
  set dt [expr { [clock seconds] - $checks_async_start_sec }]
  puts "Took ${dt} seconds: report_checks parallel async"
  if { $wait_rc != 0 } {
    utl::error FLW 49 "report_checks parallel async failed after ${dt}s. See ${checks_async_log}. Error: ${wait_err}"
  }
}

if { $power_async_chan ne "" } {
  set wait_rc [catch { close $power_async_chan } wait_err]
  set dt [expr { [clock seconds] - $power_async_start_sec }]
  puts "Took ${dt} seconds: report_power parallel async"
  if { $wait_rc != 0 } {
    utl::error FLW 38 "report_power parallel async failed after ${dt}s. See ${power_async_log}. Error: ${wait_err}"
  }
}

# Save a final image if openroad is compiled with the gui.
set orfs_skip_save_images 0
if {
  [env_var_exists_and_non_empty ORFS_SKIP_SAVE_IMAGES] &&
  $::env(ORFS_SKIP_SAVE_IMAGES) != 0
} {
  set orfs_skip_save_images 1
}
if { [ord::openroad_gui_compiled] && !$orfs_skip_save_images } {
  gui::show "source $::env(SCRIPTS_DIR)/save_images.tcl" false
}
