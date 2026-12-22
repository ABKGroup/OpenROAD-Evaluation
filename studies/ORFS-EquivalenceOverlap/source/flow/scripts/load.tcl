source $::env(SCRIPTS_DIR)/util.tcl

source $::env(SCRIPTS_DIR)/report_metrics.tcl

proc load_design { design_file sdc_file } {
  # Do not reload if design is already loaded
  set db [ord::get_db]
  if { [$db getChip] != "NULL" && [[$db getChip] getBlock] != "NULL" } {
    return
  }

  source_env_var_if_exists PLATFORM_TCL

  source $::env(SCRIPTS_DIR)/read_liberty.tcl

  # Read design files
  set ext [file extension $design_file]
  if { $ext == ".v" } {
    read_lef $::env(TECH_LEF)
    read_lef $::env(SC_LEF)
    if { [env_var_exists_and_non_empty ADDITIONAL_LEFS] } {
      foreach lef $::env(ADDITIONAL_LEFS) {
        read_lef $lef
      }
    }
    read_verilog $::env(RESULTS_DIR)/$design_file
    log_cmd link_design {*}[hier_options] $::env(DESIGN_NAME)
  } elseif { $ext == ".odb" } {
    log_cmd read_db {*}[hier_options] $::env(RESULTS_DIR)/$design_file
  } else {
    error "Unrecognized input file $design_file"
  }

  # Read SDC file
  read_sdc $::env(RESULTS_DIR)/$sdc_file

  if { [file exists $::env(PLATFORM_DIR)/derate.tcl] } {
    log_cmd source $::env(PLATFORM_DIR)/derate.tcl
  }

  if { [env_var_exists_and_non_empty LAYER_PARASITICS_FILE] } {
    log_cmd source $::env(LAYER_PARASITICS_FILE)
  } else {
    log_cmd source $::env(PLATFORM_DIR)/setRC.tcl
  }

  if { [env_var_equals LIB_MODEL CCS] } {
    puts "Using CCS delay calculation"
    set_delay_calculator prima
  }
}

#===========================================================================================
# Routines to run equivalence tests when they are enabled.

proc write_eqy_verilog { filename } {
  # Filter out cells with no verilog/not needed for equivalence such
  # as fillers and tap cells
  if { [env_var_exists_and_non_empty REMOVE_CELLS_FOR_EQY] } {
    write_verilog -remove_cells $::env(REMOVE_CELLS_FOR_EQY) $::env(RESULTS_DIR)/$filename
  } else {
    write_verilog $::env(RESULTS_DIR)/$filename
  }
}

proc write_eqy_script { eqy_file insbuf_mode } {
  set top_cell [current_design]
  set outfile [open $eqy_file w]

  # Eqy options. insbuf can dominate runtime on large designs by inserting a
  # buffer chain across many nets before partitioning.
  puts $outfile "\[options]"
  if { $insbuf_mode } {
    puts $outfile "insbuf on\n"
  } else {
    puts $outfile "insbuf off\n"
  }
  # Gold netlist
  puts $outfile "\[gold]\nread_liberty -ignore_miss_func $::env(LIB_FILES)\n"
  puts $outfile "read_verilog -sv $::env(RESULTS_DIR)/4_before_rsz.v\n"
  puts $outfile "prep -top $top_cell -flatten\nmemory_map\n\n"
  # Modified netlist
  puts $outfile "\[gate]\nread_liberty -ignore_miss_func $::env(LIB_FILES)\n"
  puts $outfile "read_verilog -sv $::env(RESULTS_DIR)/4_after_rsz.v\n"
  puts $outfile "prep -top $top_cell -flatten\nmemory_map\n\n"

  # Recommendation from eqy team on how to speed up a design
  puts $outfile "\[match *]\ngate-nomatch _*_.*"

  # See issue OpenROAD#6545 "Equivalence check failure due to non-unique resizer nets"
  puts $outfile "gate-nomatch net*"

  # Forbid matching on buffer instances or cloned instances to make it less
  # likely EQY will fail to prove equivalence because of its assuming structural
  # similarity between gold and gate netlists. This doesn't remove coverage.
  puts $outfile "gate-nomatch clone*"
  puts $outfile "gate-nomatch place*"
  puts $outfile "gate-nomatch rebuffer*"
  puts $outfile "gate-nomatch wire*"
  puts $outfile "gate-nomatch place*\n\n"

  # Equivalence check recipe 1
  puts $outfile "\[strategy basic]\nuse sat\ndepth 10\n\n"
  # Equivalence check recipe 2
  puts $outfile "\[strategy sby]\nuse sby\ndepth 10\nengine smtbmc bitwuzla\n\n"

  close $outfile
}

proc run_equivalence_test { } {
  write_eqy_verilog 4_after_rsz.v
  set eqy_cfg_file [file join $::env(OBJECTS_DIR) "4_eqy_test.eqy"]

  # Eqy insbuf option selection:
  # - 1: enable (legacy / more robust for some designs)
  # - 0: disable (often much faster)
  # - -1/other: auto (disable on high-core hosts)
  set insbuf_mode 1
  if { [env_var_exists_and_non_empty EQUIVALENCE_CHECK_INSB] } {
    if { $::env(EQUIVALENCE_CHECK_INSB) == 0 } {
      set insbuf_mode 0
    } elseif { $::env(EQUIVALENCE_CHECK_INSB) == 1 } {
      set insbuf_mode 1
    } else {
      if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 } {
        set insbuf_mode 0
      }
    }
  } else {
    if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 } {
      set insbuf_mode 0
    }
  }

  write_eqy_script $eqy_cfg_file $insbuf_mode

  set eqy_exe ""
  if { [info exists ::env(EQY_EXE)] } {
    set eqy_exe $::env(EQY_EXE)
  }
  if { $eqy_exe eq "" || ![file executable $eqy_exe] } {
    error "Equivalence check requires eqy, but EQY_EXE is not set to an executable (EQY_EXE='$eqy_exe')"
  }

  set eqy_async_mode 0
  if { [env_var_exists_and_non_empty EQUIVALENCE_CHECK_ASYNC] } {
    if { $::env(EQUIVALENCE_CHECK_ASYNC) == 0 } {
      set eqy_async_mode 0
    } elseif { $::env(EQUIVALENCE_CHECK_ASYNC) == 1 } {
      set eqy_async_mode 1
    } else {
      # Auto mode for any other value (e.g. -1).
      if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 } {
        set eqy_async_mode 1
      }
    }
  } else {
    # Default to async on high-core hosts to avoid blocking the flow on a
    # largely single-threaded equivalence run.
    if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 } {
      set eqy_async_mode 1
    }
  }

  set eqy_workdir [file join $::env(LOG_DIR) "4_eqy_output"]
  set eqy_logfile [file join $::env(LOG_DIR) "4_equivalence_check.log"]
  set eqy_pidfile [file join $::env(LOG_DIR) "4_equivalence_check.pid"]
  set eqy_workdir_file [file join $::env(LOG_DIR) "4_equivalence_check.workdir"]
  set eqy_insbuf_file [file join $::env(LOG_DIR) "4_equivalence_check.insbuf"]

  # Ensure a prior interrupted async run can't confuse a later synchronous run.
  if { [file exists $eqy_pidfile] } {
    file delete -force $eqy_pidfile
  }
  if { [file exists $eqy_workdir_file] } {
    file delete -force $eqy_workdir_file
  }
  if { [file exists $eqy_insbuf_file] } {
    file delete -force $eqy_insbuf_file
  }

  set f [open $eqy_insbuf_file w]
  puts $f [expr { $insbuf_mode ? "on" : "off" }]
  close $f

  # Eqy parallelism control. Eqy uses a Makefile-based flow; excessive -j can
  # increase scheduling/memory pressure without improving wall time, and can
  # also interfere with other concurrent stages (e.g. detailed routing).
  set eqy_jobs $::env(NUM_CORES)
  if { [env_var_exists_and_non_empty EQUIVALENCE_CHECK_JOBS] } {
    set mode $::env(EQUIVALENCE_CHECK_JOBS)
    if { $mode > 0 } {
      set eqy_jobs $mode
    } elseif { $mode == -1 } {
      set eqy_jobs [expr { min($eqy_jobs, 32) }]
    } else {
      utl::error FLW 18 "EQUIVALENCE_CHECK_JOBS must be -1 (auto) or a positive integer (got '$mode')."
    }
  } else {
    if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 } {
      set eqy_jobs [expr { min($eqy_jobs, 32) }]
    }
  }
  sta::check_positive_integer "--jobs" $eqy_jobs

  if { $eqy_async_mode } {
    # Optional tmpfs workdir for eqy to reduce filesystem overhead. This is
    # particularly helpful when overlapping eqy with routing on high-core hosts.
    set use_shm 0
    if { [env_var_exists_and_non_empty EQUIVALENCE_CHECK_USE_SHM] } {
      if { $::env(EQUIVALENCE_CHECK_USE_SHM) == 0 } {
        set use_shm 0
      } elseif { $::env(EQUIVALENCE_CHECK_USE_SHM) == 1 } {
        set use_shm 1
      } else {
        if { [file isdirectory "/dev/shm"] && [file writable "/dev/shm"] } {
          set use_shm 1
        }
      }
    } else {
      if { [file isdirectory "/dev/shm"] && [file writable "/dev/shm"] } {
        set use_shm 1
      }
    }

    if { $use_shm } {
      set platform_name ""
      if { [env_var_exists_and_non_empty PLATFORM] } {
        set platform_name $::env(PLATFORM)
      }
      set design_name ""
      if { [env_var_exists_and_non_empty DESIGN_NICKNAME] } {
        set design_name $::env(DESIGN_NICKNAME)
      } elseif { [env_var_exists_and_non_empty DESIGN_NAME] } {
        set design_name $::env(DESIGN_NAME)
      }
      set variant_name ""
      if { [env_var_exists_and_non_empty FLOW_VARIANT] } {
        set variant_name $::env(FLOW_VARIANT)
      }
      # Avoid empty path elements; fall back to pid-based uniqueness.
      if { $variant_name eq "" } {
        set variant_name "pid_[pid]"
      }
      set eqy_workdir [file join "/dev/shm" "orfs_eqy" $platform_name $design_name $variant_name "4_eqy_output"]
    }

    # Remove any stale state so downstream stages never read a PASS/FAIL file
    # from an earlier run of the same FLOW_VARIANT.
    if { [file exists $eqy_workdir] } {
      file delete -force $eqy_workdir
    }

    set eqy_cmd [list $::env(EQY_EXE) \
      -d $eqy_workdir \
      --force \
      --jobs $eqy_jobs \
      $eqy_cfg_file]
    if { [env_var_exists_and_non_empty EQUIVALENCE_CHECK_TASKSET] } {
      # Pin eqy to a CPU set to reduce interference with later stages (e.g.
      # detailed routing) on high-core NUMA hosts.
      set eqy_cmd [concat [list taskset -c $::env(EQUIVALENCE_CHECK_TASKSET)] $eqy_cmd]
    }

    # Spawn eqy in the background and defer PASS/FAIL checking to the finish
    # stage so routing can overlap with equivalence checking.
    # tclint-disable-next-line command-args
    set eqy_pids [eval exec $eqy_cmd > $eqy_logfile 2>@1 &]

    set outfile [open $eqy_pidfile w]
    puts $outfile $eqy_pids
    close $outfile

    set outfile [open $eqy_workdir_file w]
    puts $outfile $eqy_workdir
    close $outfile

    utl::info FLW 13 "Started equivalence check asynchronously (pid(s): $eqy_pids). Will wait for completion in finish."
    return
  }

  # Synchronous (legacy) mode.
  set eqy_cmd [list $::env(EQY_EXE) \
    -d $eqy_workdir \
    --force \
    --jobs $eqy_jobs \
    $eqy_cfg_file]
  if { [env_var_exists_and_non_empty EQUIVALENCE_CHECK_TASKSET] } {
    set eqy_cmd [concat [list taskset -c $::env(EQUIVALENCE_CHECK_TASKSET)] $eqy_cmd]
  }
  # tclint-disable-next-line command-args
  eval exec $eqy_cmd > $eqy_logfile
  set count \
    [exec grep -c "Successfully proved designs equivalent" $eqy_logfile]
  if { $count == 0 } {
    error "Repair timing output failed equivalence test"
  } else {
    puts "Repair timing output passed equivalence test"
  }
}

proc await_equivalence_test { } {
  if { ![env_var_exists_and_non_empty LOG_DIR] } {
    return
  }

  set eqy_workdir [file join $::env(LOG_DIR) "4_eqy_output"]
  set eqy_logfile [file join $::env(LOG_DIR) "4_equivalence_check.log"]
  set eqy_pidfile [file join $::env(LOG_DIR) "4_equivalence_check.pid"]
  set eqy_workdir_file [file join $::env(LOG_DIR) "4_equivalence_check.workdir"]
  set eqy_insbuf_file [file join $::env(LOG_DIR) "4_equivalence_check.insbuf"]

  if { [file exists $eqy_workdir_file] } {
    set f [open $eqy_workdir_file r]
    set eqy_workdir [string trim [read $f]]
    close $f
  }

  if { ![file exists $eqy_pidfile] } {
    return
  }

  utl::info FLW 13 "Waiting for asynchronous equivalence check to complete..."

  set start_s [clock seconds]
  set timeout_s 7200
  if { [env_var_exists_and_non_empty EQUIVALENCE_CHECK_ASYNC_TIMEOUT_S] } {
    set timeout_s $::env(EQUIVALENCE_CHECK_ASYNC_TIMEOUT_S)
  }

  set insbuf_mode "on"
  if { [file exists $eqy_insbuf_file] } {
    set f [open $eqy_insbuf_file r]
    set insbuf_mode [string trim [read $f]]
    close $f
  }

  while { 1 } {
    foreach status {PASS FAIL UNKNOWN ERROR TIMEOUT} {
      if { [file exists [file join $eqy_workdir $status]] } {
        if { $status ne "PASS" } {
          # If insbuf was disabled and eqy didn't reach PASS (e.g., due to
          # UNKNOWN/TIMEOUT/ERROR), retry with the legacy insbuf mode to avoid
          # failing a logically-correct design due to solver heuristics.
          set allow_fallback 1
          if { [env_var_exists_and_non_empty EQUIVALENCE_CHECK_INSB_FALLBACK] } {
            set allow_fallback [expr { $::env(EQUIVALENCE_CHECK_INSB_FALLBACK) != 0 }]
          }
          if { $allow_fallback && $insbuf_mode eq "off" && $status ne "FAIL" } {
            utl::warn FLW 18 "Equivalence check ended with status=$status using insbuf off; retrying with insbuf on."

            set retry_cfg [file join $::env(OBJECTS_DIR) "4_eqy_test_retry.eqy"]
            write_eqy_script $retry_cfg 1

            set retry_workdir "${eqy_workdir}_retry"
            set retry_log [file join $::env(LOG_DIR) "4_equivalence_check_retry.log"]

            # tclint-disable-next-line command-args
            eval exec $::env(EQY_EXE) -d $retry_workdir \
              --force \
              --jobs $::env(NUM_CORES) \
              $retry_cfg \
              > $retry_log

            set retry_count [exec grep -c "Successfully proved designs equivalent" $retry_log]
            if { $retry_count == 0 } {
              error "Repair timing output failed equivalence test (status=$status; retry also failed). See $eqy_logfile and $retry_log"
            }

            puts "Repair timing output passed equivalence test"

            file delete -force $eqy_pidfile
            if { [file exists $eqy_workdir_file] } {
              file delete -force $eqy_workdir_file
            }
            if { [file exists $eqy_insbuf_file] } {
              file delete -force $eqy_insbuf_file
            }
            if { [string match /dev/shm/* [file normalize $eqy_workdir]] } {
              file delete -force $eqy_workdir
            }
            if { [string match /dev/shm/* [file normalize $retry_workdir]] } {
              file delete -force $retry_workdir
            }
            return
          }

          error "Repair timing output failed equivalence test (status=$status). See $eqy_logfile"
        }
        puts "Repair timing output passed equivalence test"
        file delete -force $eqy_pidfile
        if { [file exists $eqy_workdir_file] } {
          file delete -force $eqy_workdir_file
        }
        if { [file exists $eqy_insbuf_file] } {
          file delete -force $eqy_insbuf_file
        }
        if { [string match /dev/shm/* [file normalize $eqy_workdir]] } {
          file delete -force $eqy_workdir
        }
        return
      }
    }

    if { ([clock seconds] - $start_s) > $timeout_s } {
      error "Timed out waiting for asynchronous equivalence check after ${timeout_s}s. See $eqy_logfile"
    }
    exec sleep 1
  }
}
