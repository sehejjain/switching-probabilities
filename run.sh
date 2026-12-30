#!/bin/sh
# Run with either bash run.sh or zsh -f run.sh. No installation or downloads.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
interpreter=${PYTHON:-python3}
for program in switching.py check_design.py check_boundary.py check_bounds.py check_switches.py certify_quadratic.py
do
    printf '%s\n' "$program"
    (ulimit -t 120; "$interpreter" -E -B "$program")
done
printf '%s\n' 'All switching checks passed.'
