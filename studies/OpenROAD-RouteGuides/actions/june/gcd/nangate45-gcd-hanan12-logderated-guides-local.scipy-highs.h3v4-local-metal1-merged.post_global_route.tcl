puts "gpu-boyd m2grt h3v4-merged: loading rounded GRT guides"
read_guides ./benchmarks/m2-grt-apply/nangate45-gcd-hanan12-logderated-guides-local.scipy-highs.h3v4-local-metal1-merged.guide
write_guides $::env(RESULTS_DIR)/route.guide
