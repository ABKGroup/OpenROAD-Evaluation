utl::set_metrics_stage "detailedroute__{}"
source $::env(SCRIPTS_DIR)/load.tcl
load_design 5_1_grt.odb 5_1_grt.sdc
if { ![grt::have_routes] } {
  error "Global routing failed, run `make gui_grt` and load $::global_route_congestion_report \
        in DRC viewer to view congestion"
}

if { $::env(SKIP_DETAILED_ROUTE) } {
  orfs_write_db $::env(RESULTS_DIR)/5_2_route.odb
  exit
}

erase_non_stage_variables route
set_propagated_clock [all_clocks]

# Optional local distributed routing to better utilize high-core hosts.
# This uses OpenROAD's built-in DRT distributed mode (leader + load balancer +
# N workers) but runs everything on localhost.
set use_distributed_drt 0
set drt_distributed_forced 0
set dist_mode -1
if { [env_var_exists_and_non_empty DETAILED_ROUTE_DISTRIBUTED] } {
  set dist_mode $::env(DETAILED_ROUTE_DISTRIBUTED)
}

if { $dist_mode == 1 } {
  set drt_distributed_forced 1
  set use_distributed_drt 1
} elseif { $dist_mode == 0 } {
  set drt_distributed_forced 1
  set use_distributed_drt 0
} elseif { $dist_mode == -1 } {
  # Auto-enable on high-core hosts to work around DRT scaling plateaus in the
  # single-process OpenMP execution model. Force-disable with
  # DETAILED_ROUTE_DISTRIBUTED=0.
  if { [env_var_exists_and_non_empty NUM_CORES] && $::env(NUM_CORES) >= 48 } {
    set use_distributed_drt 1
  }
} else {
  utl::error FLW 11 "DETAILED_ROUTE_DISTRIBUTED must be -1 (auto), 0, or 1 (got '$dist_mode')."
}

set drt_dist_worker_pids {}
set drt_dist_balancer_pid ""
set drt_dist_remote_host ""
set drt_dist_remote_port ""
set drt_dist_cloud_size ""
set drt_dist_shared_volume ""
set drt_dist_shared_volume_autocreated 0

set drt_dist_allow_pin_access 0
if { [env_var_exists_and_non_empty DETAILED_ROUTE_DISTRIBUTED_ALLOW_PIN_ACCESS] } {
  set drt_dist_allow_pin_access [expr { $::env(DETAILED_ROUTE_DISTRIBUTED_ALLOW_PIN_ACCESS) != 0 }]
}

if { $use_distributed_drt } {
  if { !$drt_distributed_forced } {
    utl::info FLW 12 "Auto-enabling distributed detailed routing (set DETAILED_ROUTE_DISTRIBUTED=0 to disable)."
  }
  set drt_dist_remote_host "127.0.0.1"
  if { [env_var_exists_and_non_empty DETAILED_ROUTE_REMOTE_HOST] } {
    set drt_dist_remote_host $::env(DETAILED_ROUTE_REMOTE_HOST)
  }

  # Preflight: ensure this environment allows socket operations before we
  # attempt distributed DRT. In restricted sandboxes (no socket permissions),
  # worker startup will otherwise burn the full startup timeout and then fall
  # back to non-distributed routing.
  proc drt_dist_preflight_accept { sock addr port } {
    catch { close $sock }
  }
  if { [catch { set _drt_dist_preflight [socket -server drt_dist_preflight_accept 0] } preflight_err] } {
    if { $drt_distributed_forced } {
      utl::error FLW 40 "DETAILED_ROUTE_DISTRIBUTED=1 requested but this environment cannot open sockets: ${preflight_err}"
    } else {
      utl::warn FLW 40 "Distributed DRT is unavailable (cannot open sockets: ${preflight_err}); running non-distributed detailed routing."
      set use_distributed_drt 0
    }
  } else {
    catch { close $_drt_dist_preflight }
  }

  # DRT distributed mode runs pin-access and some setup work on the leader and
  # distributes routing work to N workers.
  set num_cores 1
  if { [env_var_exists_and_non_empty NUM_CORES] } {
    set num_cores $::env(NUM_CORES)
  }

  set odb_bytes 0
  set odb_path [file join $::env(RESULTS_DIR) "5_1_grt.odb"]
  if { [file exists $odb_path] } {
    set odb_bytes [file size $odb_path]
  }

  # Default to a modest number of workers to avoid leader/worker IPC overhead
  # dominating on medium-sized designs. Override explicitly via
  # DETAILED_ROUTE_CLOUD_SIZE.
  set drt_dist_cloud_size [expr { min($num_cores, 8) }]
  # Heuristic: very large designs can run faster with fewer workers because
  # per-worker initialization and leader/worker message dispatch start to
  # dominate. Keep the threshold conservative to avoid regressing medium
  # designs.
  if { $odb_bytes >= 150000000 } {
    if { $num_cores >= 96 } {
      # For huge designs on high-core hosts, using fewer workers with larger
      # per-worker thread pools reduces IPC/message-dispatch overhead and keeps
      # CPU oversubscription under control.
      #
      # Prefer a single worker (no load balancer) by default: it avoids extra
      # leader/balancer dispatch overhead while preserving determinism for the
      # common localhost case.
      set drt_dist_cloud_size [expr { min($drt_dist_cloud_size, 1) }]
    } elseif { $num_cores >= 48 } {
      set drt_dist_cloud_size [expr { min($drt_dist_cloud_size, 4) }]
    }
  }
  if { [env_var_exists_and_non_empty DETAILED_ROUTE_CLOUD_SIZE] } {
    set value $::env(DETAILED_ROUTE_CLOUD_SIZE)
    if { $value != -1 } {
      set drt_dist_cloud_size $value
    }
  }
  sta::check_positive_integer "-cloud_size" $drt_dist_cloud_size

  # By default the leader runs with the OpenROAD thread count (NUM_CORES).
  # Users may override to experiment with CPU allocation.
  set leader_threads $num_cores
  if { $odb_bytes >= 150000000 && $num_cores >= 96 && $drt_dist_cloud_size == 1 } {
    # Huge designs: cloud_size=1 runs all worker batches through a single
    # multi-threaded worker process. Empirically, allocating ~half the cores to
    # the leader reduces queue/dispatch bottlenecks.
    set leader_threads 48
  } elseif { $odb_bytes >= 150000000 && $num_cores >= 96 } {
    # Large designs with multiple workers: keep the leader thread pool modest
    # to avoid CPU oversubscription.
    set leader_threads 32
  }
  if { [env_var_exists_and_non_empty DETAILED_ROUTE_LEADER_THREADS] } {
    set value $::env(DETAILED_ROUTE_LEADER_THREADS)
    if { $value != -1 } {
      set leader_threads $value
    }
  }
  if { $leader_threads != $num_cores } {
    sta::check_positive_integer "-leader_threads" $leader_threads
    if { $leader_threads > $num_cores } {
      set leader_threads $num_cores
    }
    set_thread_count $leader_threads
  }

  # Default worker threads:
  # For high-core hosts and large designs, use multi-threaded workers to
  # increase CPU utilization without cranking cloud_size to the point where IPC
  # and message dispatch dominates.
  set worker_threads 1
  set worker_threads_override -1
  if { [env_var_exists_and_non_empty DETAILED_ROUTE_WORKER_THREADS] } {
    set worker_threads_override $::env(DETAILED_ROUTE_WORKER_THREADS)
  }
  if { $worker_threads_override != -1 } {
    set worker_threads $worker_threads_override
    # Keep explicit overrides sane: don't exceed available cores.
    # (Users can still oversubscribe via cloud_size/leader threads if desired.)
    if { $worker_threads > $num_cores } {
      set worker_threads $num_cores
    }
  } elseif { $odb_bytes >= 150000000 && $num_cores >= 96 && $drt_dist_cloud_size == 1 } {
    # Huge designs: balance leader/worker CPU budgets to reduce leader-side
    # scheduling overhead without starving the worker.
    set worker_threads 48
  } elseif { $odb_bytes >= 150000000 && $num_cores >= 96 && $drt_dist_cloud_size <= 2 } {
    # Very large designs: prefer fewer workers with larger thread pools.
    set worker_threads 32
  } elseif { $num_cores >= 48 } {
    # Empirically, multi-threaded workers help `asap7/jpeg` (and similar-sized
    # designs) while very small designs may regress due to overhead.
    if { $odb_bytes >= 30000000 && $drt_dist_cloud_size > 0 } {
      set worker_threads [expr { max(1, int($num_cores / $drt_dist_cloud_size)) }]

      # On very high-core hosts, the default integer division often produces
      # ~12 threads/worker (eg 96 cores, cloud_size 8). Bumping to 16 improves
      # utilization and reduces wall time on large designs, despite some
      # oversubscription (workers do not consistently saturate their thread
      # pools).
      if { $num_cores >= 96 && $drt_dist_cloud_size <= 8 } {
        set worker_threads 16
      }
    }
  }
  # Avoid extreme worker thread counts in auto mode; users can still override
  # explicitly (useful for exploring fewer workers with larger thread pools).
  set max_auto_worker_threads 16
  if { $odb_bytes >= 150000000 && $num_cores >= 96 && $drt_dist_cloud_size == 1 } {
    set max_auto_worker_threads 48
  } elseif { $odb_bytes >= 150000000 && $num_cores >= 96 && $drt_dist_cloud_size <= 2 } {
    set max_auto_worker_threads 32
  }
  if { $worker_threads_override == -1 && $worker_threads > $max_auto_worker_threads } {
    set worker_threads $max_auto_worker_threads
  }
  sta::check_positive_integer "-worker_threads" $worker_threads

  # Localhost "prefork" mode: run distributed DRT workers by fork()ing from the
  # leader process (copy-on-write sharing), instead of spawning N independent
  # OpenROAD processes each loading a full design copy.
  set use_prefork_drt 0
  set prefork_mode -1
  if { [env_var_exists_and_non_empty DETAILED_ROUTE_DISTRIBUTED_PREFORK] } {
    set prefork_mode $::env(DETAILED_ROUTE_DISTRIBUTED_PREFORK)
  }
  if { $prefork_mode != -1 && $prefork_mode != 0 && $prefork_mode != 1 } {
    utl::error FLW 47 "DETAILED_ROUTE_DISTRIBUTED_PREFORK must be -1 (auto), 0, or 1 (got '$prefork_mode')."
  }

  set drt_dist_is_loopback [expr { $drt_dist_remote_host eq "127.0.0.1" || $drt_dist_remote_host eq "::1" }]
  if { $prefork_mode == 1 } {
    if { !$drt_dist_is_loopback } {
      utl::error FLW 48 "DETAILED_ROUTE_DISTRIBUTED_PREFORK=1 requires DETAILED_ROUTE_REMOTE_HOST to be loopback (got '$drt_dist_remote_host')."
    }
    set use_prefork_drt 1
  } elseif { $prefork_mode == -1 } {
    if { $drt_dist_is_loopback && $drt_dist_cloud_size >= 16 && $odb_bytes >= 30000000 } {
      set use_prefork_drt 1
    }
  }

  if { $use_prefork_drt } {
    set ::env(OPENROAD_DRT_DISTRIBUTED_LOCAL_PREFORK) 1
    set ::env(OPENROAD_DRT_DISTRIBUTED_PREFORK_WORKER_THREADS) $worker_threads
    # These send threads are mostly I/O bound (waiting on worker results).
    # In prefork mode we expect large cloud_size values; ensure we can keep all
    # workers busy even when leader_threads < cloud_size.
    set ::env(OPENROAD_DRT_DIST_SEND_THREADS) $drt_dist_cloud_size
    set ::env(OPENROAD_DRT_DIST_BCAST_THREADS) [expr { min($drt_dist_cloud_size, 64) }]
    utl::info FLW 47 "Distributed DRT prefork enabled (OPENROAD_DRT_DISTRIBUTED_LOCAL_PREFORK=1, OPENROAD_DRT_DISTRIBUTED_PREFORK_WORKER_THREADS=$worker_threads)."
  }

  # Pick an ephemeral port range derived from the leader pid unless overridden.
  set base_port [expr { 20000 + ([pid] % 20000) }]
  if { [env_var_exists_and_non_empty DETAILED_ROUTE_DIST_BASE_PORT] } {
    set base_port $::env(DETAILED_ROUTE_DIST_BASE_PORT)
  }
  sta::check_positive_integer "-dist_base_port" $base_port

  if { $use_prefork_drt } {
    # Prefork mode uses -remote_port as the base worker port and sends jobs
    # directly to ports [base_port..base_port+cloud_size-1]. No load balancer.
    set drt_dist_remote_port $base_port
    if { [env_var_exists_and_non_empty DETAILED_ROUTE_REMOTE_PORT] } {
      set drt_dist_remote_port $::env(DETAILED_ROUTE_REMOTE_PORT)
      set base_port $drt_dist_remote_port
    }
  } else {
    set drt_dist_remote_port [expr { $base_port + $drt_dist_cloud_size + 10 }]
    if { [env_var_exists_and_non_empty DETAILED_ROUTE_REMOTE_PORT] } {
      set drt_dist_remote_port $::env(DETAILED_ROUTE_REMOTE_PORT)
    }
    # Special case: with a single worker, skip the load balancer and send jobs
    # directly to the worker port. Keep base_port aligned with the selected
    # remote port so the worker listens where the leader sends.
    if { $drt_dist_cloud_size == 1 } {
      if { [env_var_exists_and_non_empty DETAILED_ROUTE_REMOTE_PORT] } {
        set base_port $drt_dist_remote_port
      } else {
        set drt_dist_remote_port $base_port
      }
    }
  }
  sta::check_positive_integer "-remote_port" $drt_dist_remote_port

  # Shared volume for leader/worker IPC. Using tmpfs can significantly reduce
  # filesystem overhead on very large designs.
  if { [env_var_exists_and_non_empty DETAILED_ROUTE_SHARED_VOLUME] } {
    set drt_dist_shared_volume $::env(DETAILED_ROUTE_SHARED_VOLUME)
  } else {
    # Auto-mode default: prefer tmpfs for large designs to reduce filesystem
    # overhead and keep disk growth slow for iterative workflows.
    set use_shm -1
    if { [env_var_exists_and_non_empty DETAILED_ROUTE_DIST_USE_SHM] } {
      set mode $::env(DETAILED_ROUTE_DIST_USE_SHM)
      if { $mode == 1 } {
        set use_shm 1
      } elseif { $mode == 0 } {
        set use_shm 0
      } elseif { $mode == -1 } {
        set use_shm -1
      } else {
        utl::error FLW 18 "DETAILED_ROUTE_DIST_USE_SHM must be -1 (auto), 0, or 1 (got '$mode')."
      }
    }

    if { $use_shm == -1 } {
      set can_use_shm 0
      if { [file isdirectory "/dev/shm"] && [file writable "/dev/shm"] } {
        set can_use_shm 1
      }

      # Heuristic: only bother for larger designs; small designs are dominated
      # by process startup and routing itself.
      if { $can_use_shm && $odb_bytes >= 30000000 } {
        set use_shm 1
      } else {
        set use_shm 0
      }
    }

    if { $use_shm } {
      set drt_dist_shared_volume [file join "/dev/shm" "orfs_drt_dist" $::env(PLATFORM) $::env(DESIGN_NICKNAME) $::env(FLOW_VARIANT)]
      set drt_dist_shared_volume_autocreated 1
    } else {
      set drt_dist_shared_volume [file join $::env(OBJECTS_DIR) "drt_dist"]
    }
  }
  file mkdir $drt_dist_shared_volume

  # For localhost distributed DRT, use shared-volume file transport for the
  # distributed worker payloads/results to reduce socket serialization overhead.
  #
  # Empirically, this helps not only huge designs but also mid-sized designs
  # (e.g., `asap7/jpeg`). Keep the threshold aligned with other "medium design"
  # heuristics (worker thread pools, tmpfs shared volumes) to avoid adding work
  # to tiny designs where process startup dominates.
  #
  # Users can disable by explicitly exporting the env vars as 0. Users can also
  # override the auto threshold by setting DETAILED_ROUTE_DIST_FILE_TRANSPORT_MIN_ODB_BYTES.
  set drt_dist_file_transport_min_odb_bytes 30000000
  if { [env_var_exists_and_non_empty DETAILED_ROUTE_DIST_FILE_TRANSPORT_MIN_ODB_BYTES] } {
    set drt_dist_file_transport_min_odb_bytes $::env(DETAILED_ROUTE_DIST_FILE_TRANSPORT_MIN_ODB_BYTES)
    if { ![string is integer -strict $drt_dist_file_transport_min_odb_bytes] || $drt_dist_file_transport_min_odb_bytes < 0 } {
      utl::error FLW 41 "DETAILED_ROUTE_DIST_FILE_TRANSPORT_MIN_ODB_BYTES must be a non-negative integer (got '$drt_dist_file_transport_min_odb_bytes')."
    }
  }

  if { $drt_dist_is_loopback && $odb_bytes >= $drt_dist_file_transport_min_odb_bytes } {
    if { ![info exists ::env(OPENROAD_DRT_DISTRIBUTED_WORKER_FILES)] } {
      set ::env(OPENROAD_DRT_DISTRIBUTED_WORKER_FILES) 1
    }
    if { ![info exists ::env(OPENROAD_DRT_DISTRIBUTED_RESULT_FILES)] } {
      set ::env(OPENROAD_DRT_DISTRIBUTED_RESULT_FILES) 1
    }
    utl::info FLW 19 "Distributed DRT file transport enabled (min_odb_bytes=${drt_dist_file_transport_min_odb_bytes}; OPENROAD_DRT_DISTRIBUTED_WORKER_FILES=1, OPENROAD_DRT_DISTRIBUTED_RESULT_FILES=1)."
  }

  if { !$use_prefork_drt } {
    if { ![env_var_exists_and_non_empty OPENROAD_EXE] } {
      utl::error DRT 9998 "DETAILED_ROUTE_DISTRIBUTED=1 requires OPENROAD_EXE to be set."
    }
    set or_exe $::env(OPENROAD_EXE)

    set drt_cuda_bfs_visible_devices 0
    set drt_cuda_bfs_assign_devices 0
    if {
      $drt_dist_cloud_size > 1
      && [ord::openroad_gpu_compiled]
      && [env_var_exists_and_non_empty OPENROAD_DRT_CUDA_BFS_BOUND]
      && $::env(OPENROAD_DRT_CUDA_BFS_BOUND) != 0
      && ![env_var_exists_and_non_empty OPENROAD_DRT_CUDA_BFS_DEVICE]
    } {
      set drt_cuda_bfs_visible_devices [visible_cuda_device_count]
      if { $drt_cuda_bfs_visible_devices > 1 } {
        set drt_cuda_bfs_assign_devices 1
        utl::info FLW 41 "Distributed DRT CUDA BFS workers will round-robin across ${drt_cuda_bfs_visible_devices} visible GPU(s)."
      }
    }

    # Write worker scripts and spawn workers.
    for {set i 0} {$i < $drt_dist_cloud_size} {incr i} {
      set port [expr { $base_port + $i }]
      set worker_tcl [file join $drt_dist_shared_volume "worker_${i}.tcl"]
      set f [open $worker_tcl w]
      puts $f "set_thread_count $worker_threads"
      puts $f "run_worker -host $drt_dist_remote_host -port $port"
      close $f

      set worker_log [file join $::env(LOG_DIR) "drt_worker_${i}.log"]
      set worker_cmd [list $or_exe -no_init -threads $worker_threads -exit $worker_tcl]
      if { $drt_cuda_bfs_assign_devices } {
        set worker_gpu [expr { $i % $drt_cuda_bfs_visible_devices }]
        set worker_cmd [concat [list env "OPENROAD_DRT_CUDA_BFS_DEVICE=$worker_gpu"] $worker_cmd]
      }
      set pid [exec {*}$worker_cmd > $worker_log 2>@1 &]
      lappend drt_dist_worker_pids $pid
    }

    # Write and spawn the load balancer (only needed when cloud_size > 1).
    if { $drt_dist_cloud_size > 1 } {
      set balancer_tcl [file join $drt_dist_shared_volume "balancer.tcl"]
      set f [open $balancer_tcl w]
      for {set i 0} {$i < $drt_dist_cloud_size} {incr i} {
        set port [expr { $base_port + $i }]
        puts $f "add_worker_address -host $drt_dist_remote_host -port $port"
      }
      puts $f "run_load_balancer -host $drt_dist_remote_host -port $drt_dist_remote_port"
      close $f

      set balancer_log [file join $::env(LOG_DIR) "drt_balancer.log"]
      set drt_dist_balancer_pid [exec $or_exe -no_init -threads 1 -exit $balancer_tcl > $balancer_log 2>@1 &]
    }

    proc drt_dist_wait_for_ports { host ports timeout_ms } {
      set deadline_ms [expr { [clock milliseconds] + $timeout_ms }]
      set remaining_ports $ports
      while { [llength $remaining_ports] > 0 && [clock milliseconds] < $deadline_ms } {
        # If any worker/balancer process has already exited, there is no point in
        # waiting for sockets to come up. This avoids burning the full startup
        # timeout in restricted environments where socket creation is blocked.
        if { [info exists ::drt_dist_startup_pids] } {
          foreach pid $::drt_dist_startup_pids {
            if { $pid eq "" } {
              continue
            }
            if { [catch { exec kill -0 $pid } err] } {
              set ::drt_dist_startup_failure "process_exit"
              set ::drt_dist_startup_failure_detail $err
              return 0
            }
          }
        }

        set next_remaining {}
        foreach p $remaining_ports {
          if { [catch { set s [socket $host $p] } err] } {
            lappend next_remaining $p
          } else {
            catch { close $s }
          }
        }
        set remaining_ports $next_remaining
        if { [llength $remaining_ports] > 0 } {
          after 100
        }
      }
      if { [llength $remaining_ports] == 0 } {
        return 1
      }
      set ::drt_dist_startup_failure "timeout"
      return 0
    }

    # Communicate startup failure mode from drt_dist_wait_for_ports.
    set ::drt_dist_startup_failure ""
    set ::drt_dist_startup_failure_detail ""

    set startup_timeout_ms 30000
    if { [env_var_exists_and_non_empty DETAILED_ROUTE_DIST_STARTUP_TIMEOUT_MS] } {
      set startup_timeout_ms $::env(DETAILED_ROUTE_DIST_STARTUP_TIMEOUT_MS)
    } else {
      # Auto: large cloud_size values take longer to spawn and bind sockets.
      # Scale timeout gently so small designs do not pay extra latency on failure.
      set startup_timeout_ms [expr { max($startup_timeout_ms, 20000 + (1000 * $drt_dist_cloud_size)) }]
    }
    sta::check_positive_integer "-dist_startup_timeout_ms" $startup_timeout_ms

    set worker_ports {}
    for {set i 0} {$i < $drt_dist_cloud_size} {incr i} {
      lappend worker_ports [expr { $base_port + $i }]
    }
    set all_ports [concat $worker_ports [list $drt_dist_remote_port]]
    set ::drt_dist_startup_pids $drt_dist_worker_pids
    if { $drt_dist_balancer_pid != "" } {
      lappend ::drt_dist_startup_pids $drt_dist_balancer_pid
    }
    if { ![drt_dist_wait_for_ports $drt_dist_remote_host $all_ports $startup_timeout_ms] } {
      if { $::drt_dist_startup_failure eq "process_exit" } {
        utl::warn FLW 16 "Distributed DRT worker startup failed (a process exited early); falling back to non-distributed detailed routing."
      } else {
        utl::warn FLW 16 "Distributed DRT worker startup timed out after ${startup_timeout_ms}ms; falling back to non-distributed detailed routing."
      }
      foreach pid $drt_dist_worker_pids {
        catch { exec kill $pid }
      }
      set drt_dist_worker_pids {}
      if { $drt_dist_balancer_pid != "" } {
        catch { exec kill $drt_dist_balancer_pid }
        set drt_dist_balancer_pid ""
      }
      if { $drt_dist_shared_volume_autocreated } {
        catch { file delete -force $drt_dist_shared_volume }
      }
      set use_distributed_drt 0
    }
  }
}

set additional_args ""
append_env_var additional_args dbProcessNode -db_process_node 1
append_env_var additional_args OR_SEED -or_seed 1
append_env_var additional_args OR_K -or_k 1
append_env_var additional_args VIA_IN_PIN_MIN_LAYER -via_in_pin_bottom_layer 1
append_env_var additional_args VIA_IN_PIN_MAX_LAYER -via_in_pin_top_layer 1
append_env_var additional_args DISABLE_VIA_GEN -disable_via_gen 0
append_env_var additional_args REPAIR_PDN_VIA_LAYER -repair_pdn_vias 1
append_env_var additional_args DETAILED_ROUTE_END_ITERATION -droute_end_iter 1

append additional_args " -verbose 1"

# DETAILED_ROUTE_ARGS is used when debugging detailed, route, e.g. append
# "-droute_end_iter 5" to look at routing violations after only 5 iterations,
# speeding up iterations on a problem where detailed routing doesn't converge
# or converges slower than expected.
#
# If DETAILED_ROUTE_ARGS is not specified, save out progress report a
# few iterations after the first two iterations. The first couple of
# iterations would produce very large .drc reports without interesting
# information for the user.
#
# The idea is to have a policy that gives progress information soon without
# having to go spelunking in Tcl or modify configuration scripts, while
# not having to wait too long or generating large useless reports.

set arguments [expr {
  [env_var_exists_and_non_empty DETAILED_ROUTE_ARGS] ? $::env(DETAILED_ROUTE_ARGS) :
  [concat $additional_args {-drc_report_iter_step 5}]
}]

set all_args [concat [list \
  -output_drc $::env(REPORTS_DIR)/5_route_drc.rpt \
  -output_maze $::env(RESULTS_DIR)/maze.log] \
  $arguments]

# Optionally reuse pin-access points computed earlier in the flow (e.g., during
# global_route) to avoid rerunning the (often expensive) pin access generation
# inside detailed_route.
set reuse_pin_access 0
if { [info exists ::env(DETAILED_ROUTE_NO_PIN_ACCESS)] } {
  set mode $::env(DETAILED_ROUTE_NO_PIN_ACCESS)
  if { $mode == 1 } {
    set reuse_pin_access 1
  } elseif { $mode == 0 } {
    set reuse_pin_access 0
  } elseif { $mode == -1 } {
    # Auto mode: reuse if global_route computed pin access in this flow run.
    if { [info exists ::env(GLOBAL_ROUTE_RUN_PIN_ACCESS)] && $::env(GLOBAL_ROUTE_RUN_PIN_ACCESS) != 0 } {
      set reuse_pin_access 1
    }
  } else {
    utl::error FLW 17 "DETAILED_ROUTE_NO_PIN_ACCESS must be -1 (auto), 0, or 1 (got '$mode')."
  }
}

if { $reuse_pin_access } {
  set all_args [concat $all_args [list -no_pin_access]]
  utl::info FLW 14 "Detailed route will reuse pin-access from global_route (-no_pin_access)."
}

# NOTE: Distributed DRT can also distribute pin-access, but that can add
# overhead and has historically been less stable. Default to a "safe" mode that
# runs pin-access locally on the leader (to preserve baseline behavior) while
# still distributing the routing work. Override with
# DETAILED_ROUTE_DISTRIBUTED_ALLOW_PIN_ACCESS=1 to enable fully distributed
# pin-access.
if { $use_distributed_drt && !$drt_dist_allow_pin_access } {
  # Enable OpenROAD's env-gated mode to run pin-access only on the leader while
  # distributing routing.
  set ::env(OPENROAD_DRT_DISTRIBUTED_LOCAL_PIN_ACCESS) 1
  utl::info FLW 13 "Distributed DRT enabled with leader-only pin-access (OPENROAD_DRT_DISTRIBUTED_LOCAL_PIN_ACCESS=1)."
}

if { $use_distributed_drt } {
  set all_args [concat $all_args [list \
    -distributed \
    -remote_host $drt_dist_remote_host \
    -remote_port $drt_dist_remote_port \
    -cloud_size $drt_dist_cloud_size \
    -shared_volume $drt_dist_shared_volume]]
}

try {
  maybe_start_pdnsim_early_async 5_1_grt.odb 5_1_grt.sdc

  log_cmd detailed_route {*}$all_args

  if {
    !$::env(SKIP_ANTENNA_REPAIR_POST_DRT) &&
    [env_var_exists_and_non_empty MAX_REPAIR_ANTENNAS_ITER_DRT]
  } {
    set repair_antennas_iters 1
    if { [repair_antennas] } {
      detailed_route {*}$all_args
    }
    while { [check_antennas] && $repair_antennas_iters < $::env(MAX_REPAIR_ANTENNAS_ITER_DRT) } {
      repair_antennas
      detailed_route {*}$all_args
      incr repair_antennas_iters
    }
  } else {
    utl::metric_int "antenna_diodes_count" -1
  }

  source_env_var_if_exists POST_DETAIL_ROUTE_TCL

  check_antennas -report_file $env(REPORTS_DIR)/drt_antennas.log

  if { ![design_is_routed] } {
    error "Design has unrouted nets."
  }

  # Don't report metrics as we have not extracted parasitics, which will happen
  # in final so there is no need to repeat it here.

  orfs_write_db $::env(RESULTS_DIR)/5_2_route.odb
} finally {
  if { $use_distributed_drt } {
    foreach pid $drt_dist_worker_pids {
      catch { exec kill $pid }
    }
    if { $drt_dist_balancer_pid != "" } {
      catch { exec kill $drt_dist_balancer_pid }
    }
    if { $drt_dist_shared_volume_autocreated } {
      catch { file delete -force $drt_dist_shared_volume }
    }
  }
}
