#!/usr/bin/env bash
#SBATCH --job-name=ljq_tiny
#SBATCH --output=ljq_tiny_%j.out
#SBATCH --error=ljq_tiny_%j.err
#SBATCH --partition=short-40core,short-96core,short-40core-shared,short-96core-shared,debug-40core
#SBATCH --ntasks=8
#SBATCH --time=00:30:00

# ---------------------------------------------------------------------------
# AMS 530 Project 5, Problem 5.4  -- serial reference plus P = 8 and 64.
# Michael Guerrero
#
# Eight cores only. This is the insurance job: it schedules almost anywhere
# and secures Tasks 1 and 2 in full plus the P = 8 point of Task 3, so the
# report is writable even if neither the 64 nor the 512 job ever starts.
#
# No --nodes line: letting Slurm scatter the ranks schedules far faster, and
# the only communication is one Allreduce of 3N doubles per sub-step.
# ---------------------------------------------------------------------------
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
. ./mpienv54.sh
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
OUT="ljqtiny_${SLURM_JOB_ID}.csv"

echo "### Task 2 reference: Deng's 343-particle check (-2.5 -> about -3.5)"
$LAUNCH 1 ./ljquench 343 8.4 60 1 0 3 > "check343_${SLURM_JOB_ID}.csv"
tail -2 "check343_${SLURM_JOB_ID}.csv"
echo

echo "### Task 2: serial, 100 sweeps, three seeds"
$LAUNCH 1 ./ljquench $N $LBOX $SWEEPS 1 0 $NCS            >  "$OUT"
for sd in 2 3; do
  $LAUNCH 1 ./ljquench $N $LBOX $SWEEPS $sd 0 $NCS | tail -n +2 >> "$OUT"
done

echo "### Task 3: 8-color scheme at P = 8"
for P in 8; do
  echo ">>> P=$P  ($(date +%H:%M:%S))"
  $LAUNCH $P ./ljquench $N $LBOX $SWEEPS 1 1 $NCS | tail -n +2 >> "$OUT"
done

echo; echo "wrote $OUT ($(wc -l < "$OUT") lines)"; echo "done: $(date)"
