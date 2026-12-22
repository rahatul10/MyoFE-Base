#!/bin/bash
# LAD cases, buffered spatial output.  sim_output must be empty for each case.
base=/mnt/gpfs2_4m/scratch/ris237/perfusion_coupling/lad
for p in 80 60 40 20 1; do
    out=$base/p$p/sim_output
    mkdir -p "$out"
    if [ -n "$(ls -A "$out")" ]; then
        echo "p$p: sim_output is not empty, NOT submitted"
        continue
    fi
    sbatch job_perf_coup_lad_p$p.sh
done
