#!/bin/bash

SCRIPT="/disks/shear16/herle/code/VoidIA/gnat_sampling_particle_xivm_covariance.py"   # adjust path if needed
BOX_SIZE=2800
N_CORES=80

for window_length in $(seq 1001 100 1901); do
    echo "========================================"
    echo "Running window_length=${window_length}"
    echo "========================================"
    python "${SCRIPT}" \
        -box_size   ${BOX_SIZE} \
        -window_length ${window_length} \
        -n_cores    ${N_CORES}
done

echo "All window lengths done."