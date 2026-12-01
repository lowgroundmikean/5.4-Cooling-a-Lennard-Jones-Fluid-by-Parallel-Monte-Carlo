#!/usr/bin/env bash
#SBATCH --job-name=ljq_512
#SBATCH --output=ljq_512_%j.out
#SBATCH --error=ljq_512_%j.err
#SBATCH --partition=short-96core
#SBATCH --ntasks=512
#SBATCH --time=00:30:00

# ---------------------------------------------------------------------------
# AMS 530 Project 5, Problem 5.4  -- the P = 512 point of Task 3.
# Michael Guerrero
#
# 512 cores is six 96-core nodes or thirteen 40-core nodes. Submit this
# early and in parallel with the 64-core job, because if it never schedules
# the rest of the study is unaffected.
#
# No --nodes line: letting Slurm scatter the ranks schedules far faster, and
# the only communication is one Allreduce of 3N doubles per sub-step.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
. ./mpienv.sh
load_mpi || exit 1
set -e

echo "host: $(hostname)   job: $SLURM_JOB_ID   part: $SLURM_JOB_PARTITION"
echo "date: $(date)"
mpicc --version | head -1
mpicc -O3 -std=c99 -o ljquench ljquench.c -lm
echo "build OK"; echo

# A launcher that starts ranks without wiring up PMI leaves each as rank 0
# of its own world. That does not error, it silently produces P copies of a
# one-rank result. Probe with 2 ranks and check the reported P.
probe () {
    local p
    p=$($1 2 ./ljquench 343 8.4 1 1 0 3 2>/dev/null | awk -F, 'NR==2{print $2}')
    [ "$p" = "2" ]
}
LAUNCH=""
for cand in "mpirun -n" "srun --mpi=pmi2 -n" "srun -n"; do
    probe "$cand" && { LAUNCH="$cand"; break; }
    echo "rejected launcher: $cand"
done
[ -n "$LAUNCH" ] || { echo "ERROR: no working launcher" >&2; exit 1; }
echo "launcher: $LAUNCH"; echo

N=8000; LBOX=24; SWEEPS=100; NCS=8
OUT="ljq_${SLURM_JOB_ID}.csv"

N=8000; LBOX=24; SWEEPS=100; NCS=8
OUT="ljq512_${SLURM_JOB_ID}.csv"

echo "### Task 3: 8-color scheme at P = 512 ($(date +%H:%M:%S))"
# With 8x8x8 = 512 cells and 512 ranks, each rank owns exactly one cell and
# therefore one color, so only 64 of the 512 ranks have work in any
# sub-step. Efficiency is capped near 64/512 = 12.5% by the decomposition
# itself. Measuring that ceiling is the point of this run.
$LAUNCH 512 ./ljquench $N $LBOX $SWEEPS 1 1 $NCS > "$OUT"

echo; echo "wrote $OUT ($(wc -l < "$OUT") lines)"; echo "done: $(date)"
