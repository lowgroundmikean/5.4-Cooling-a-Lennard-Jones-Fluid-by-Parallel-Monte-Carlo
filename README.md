# Cooling a Lennard-Jones Fluid by Parallel Monte Carlo
 
**Michael Guerrero** · AMS 530: Principles of Parallel Computing · Project 5, Problem 5.4
Department of Applied Mathematics and Statistics, Stony Brook University
 
An MPI study of zero-temperature Monte Carlo quenching, of a conflict-free cell
coloring that makes concurrent trial moves provably independent, and of why that
decomposition stops supplying parallelism long before the core count runs out.
 
---
 
## Results at a glance
 
- **8000 particles**, periodic box of side 24, 100 sweeps, run at P = 1, 8, 64 and
  512 cores on SeaWulf Milan nodes.
- The quench takes **E₀/N = −2.514 → −3.778**, reproducible to 0.008 across three
  independent random streams. The N = 343 benchmark quoted in the assignment
  (≈ −2.5 → ≈ −3.5 in 60 sweeps) reproduces as **−2.5000 → −3.5987**.
- Incremental energy agrees with a direct recomputation to within
  **5 × 10⁻¹⁴ per particle** in every run. Serial runs reproduce bit for bit on
  unrelated hardware with a different compiler.
| P | s / sweep | speedup | efficiency | Karp–Flatt e | final E/N |
|---|---|---|---|---|---|
| 1 | 0.111430 | 1.00 | — | — | −3.779428 |
| 8 | 0.016743 | 6.66 | 83.2% | 0.0289 | −3.802197 |
| **64** | **0.004844** | **23.00** | **35.9%** | **0.0283** | **−3.807635** |
| 512 | 0.014722 | 7.57 | 1.5% | 0.1304 | −3.812543 |
 
*Medians over 100 sweeps. See "Median, not mean" below.*
 
**Two findings worth the detour:**
 
1. **The collapse at P = 512 is structural, not accumulated overhead.** The
   Karp–Flatt serial fraction is flat across P = 8 and P = 64 (0.0289, 0.0283)
   and then jumps 4.6× to 0.1304. A constant `e` is Amdahl's law behaving
   normally; a jump means the problem's structure changed. Efficiency alone
   declines monotonically and hides the distinction.
2. **P = 64 and P = 512 have the same critical path, so the same ceiling.**
   Counting every rank's work per sub-step from the quenched configuration and
   the ownership map gives a critical path of **195 particles at both core
   counts**, hence a best possible speedup of **41.0** at both. The extra 448
   ranks add no concurrency whatsoever, only synchronization and a larger
   collective, which is why the measured speedup *falls* rather than flattening.
| P | cells / rank | ranks active per sub-step | idle | critical path | best possible | measured | achieved |
|---|---|---|---|---|---|---|---|
| 8 | 64 | 8 | 0% | 1117 | 7.16 | 6.66 | 93% |
| 64 | 8 | 64 | 0% | 195 | 41.03 | 23.00 | 56% |
| 512 | 1 | **64** | **87.5%** | 195 | 41.03 | 7.57 | 18% |
 
---
 
## The problem
 
Particles interact through
 
```
V(r) = r^-12 - 2 r^-6     for r < rc = 2.5,   0 otherwise
```
 
with its minimum `V(1) = -1`. Separations use the minimum image convention. A trial
move displaces one particle by a vector drawn uniformly from `[-0.1, 0.1]³` and is
kept only if the energy decreases, which is Metropolis in the limit `T → 0`. One
sweep is N attempted moves.
 
The five tasks: the initial energy of a random configuration (1), the serial
quench over 100 sweeps (2), the parallel speedup and why the energy curves are not
identical (3), per-core load and particle migration (4), and what goes wrong if
cores move interacting particles simultaneously (5).
 
---
 
## The coloring
 
The box is cut into 8 × 8 × 8 = 512 cells of side 3. Cell `(a,b,c)` takes the color
`(a mod 2, b mod 2, c mod 2)`, giving eight colors of 64 cells each, and a sweep
runs as eight sub-steps that move particles only in cells of the active color.
 
Two distinct cells of the same color differ by an even number of cells along some
axis, so their nearest points are **3** apart. Two particles interact only within
`rc = 2.5`, and each may move 0.1 per component, so the greatest distance at which
two moved particles can influence each other is `2.5 + 2(0.1) = 2.7`. Since
`3 > 2.7`, concurrent moves in different active cells are exactly independent.
 
**The coloring does not make moves within a single cell independent.** Particles
sharing a cell are routinely inside the cutoff, so their moves are applied
sequentially. An early version treated a whole cell as simultaneous and the
incremental energy drifted from the direct evaluation by 7 × 10⁻² per particle,
against 10⁻¹⁴ once the moves were sequenced.
 
---
 
## Repository contents
 
| File | Purpose |
|---|---|
| `ljquench.c` | MPI program. Serial and 8-color modes, one configuration per invocation. |
| `mpienv54.sh` | Toolchain discovery, sourced by every batch job. |
| `run54c.slurm` | 8 cores. Submit first: smallest job, clears the queue fastest. |
| `run54a.slurm` | 64 cores. The best configuration measured. |
| `run54b.slurm` | 512 cores. Longest queue wait; submit last. |
| `data/ljqtiny_2473020.csv` | P = 8 run. |
| `data/ljq_2473023.csv` | P = 1 (three streams) and P = 64 runs. |
| `data/ljq512_2473024.csv` | P = 512 run. |
| `data/check343.csv` | N = 343 validation against the assignment's stated figures. |
| `data/figs.py` | Builds the five report figures from the CSVs. |
| `data/figs_slides.py` | Slide-sized versions of the same plots, larger type. |
| `data/fig_color.py` | The cell-coloring diagram. |
| `build_report.py` | Generates the report PDF from the CSVs and figures. |
| `deck.js` | Generates the presentation (`pptxgenjs`). |
| `AMS530_Project5_Problem5.4.pdf` | The report. |
| `AMS530_Project5_Problem5.4.pptx` | The presentation. |
 
---
 
## Running it
 
```bash
mpicc -O3 -march=native -o ljquench ljquench.c -lm
mpirun -n <P> ./ljquench <N> <L> <sweeps> <seed> <mode> [cells_per_side]
```
 
`mode` is 0 for serial and 1 for the 8-color scheme. `cells_per_side` defaults to 8
and must satisfy three conditions, all checked at startup: cell side ≥ `rc` so the
27-cell neighborhood is sufficient, at least 3 cells per side so periodic images are
not double-counted, and an even cell count so the parity coloring closes across the
boundary.
 
On SeaWulf:
 
```bash
sbatch run54c.slurm        # 8 cores,   submit first
sbatch run54a.slurm        # 64 cores
sbatch run54b.slurm        # 512 cores, submit last
python3 data/figs.py       # needs matplotlib
python3 build_report.py    # needs matplotlib + reportlab
node deck.js               # needs pptxgenjs
```
 
Submit smallest first. A pending 512-core job will otherwise block your own smaller
jobs behind it at `(Priority)`.
 
---
 
## Four implementation notes
 
**The launcher probe uses more than one rank.** A probe that runs `srun -n 1`
passes even when PMI is broken, because a single process needs no peers. The
earlier version of this harness did exactly that and produced a run in which every
rank was rank 0 of its own world, which looked like a successful job and silently
yielded 135,013 output rows instead of 3,481. The probe here launches 2 ranks and
checks the P the program itself reports.
 
**Reconciliation is one Allreduce and a subtraction.** Positions are replicated,
so work is partitioned and data is not. After each sub-step the displacement array
is summed across ranks; because every particle is owned by exactly one rank, the
sum equals that owner's displacement, and subtracting a rank's own contribution
leaves precisely the moves made elsewhere, which it has not yet applied:
 
```
for color c in 0 .. 7:
    for each cell of color c that I own:
        snapshot the cell's occupant list
        for each particle i in the snapshot:
            propose i + kick; keep iff dE < 0; apply now; record in dx
    Allreduce(dx) over all ranks
    apply dx_sum - dx, then re-bin
```
 
The snapshot is taken because an accepted move can migrate its own particle and
rebuild the list being traversed. *Apply now* is what keeps moves within a cell
sequential.
 
**Migration is free here, and that is the trade.** Because every rank holds
identical coordinates after the Allreduce, each re-bins from the same data and
necessarily arrives at the same ownership map. No particle is ever sent anywhere.
At N = 8000 the whole configuration is 192 kB, so replication costs less in memory
and in effort than ghost regions. The bill comes due at P = 512, where the
Allreduce carries 3N = 24,000 doubles per sub-step regardless of P while the useful
work per rank falls as 1/P.
 
**Stream independence is not a formality.** Seeding with `seed + rank` produces
correlated streams, because most generators map nearby seeds to nearby states. The
failure is silent: the energy curve looks right while every per-rank statistic in
the load-balance section is biased. Streams here are generated by xoshiro256++
seeded through SplitMix64 from a hash of the stream index and the rank.
 
---
 
## Median, not mean
 
The P = 64 run contains a contiguous band of sweeps, numbers 35 through 54, running
roughly three times slower than the sweeps on either side, after which the timings
return to their former value. Nothing in the algorithm changes at sweep 35; the band
is external interference on a shared node. Including it inflates the mean sweep time
from 0.00484 s to 0.00686 s, which would report the speedup as 16.6 rather than 23.0.
Medians are used throughout and both are recoverable from the raw CSVs.
 
---
 
## Why 512 cores cannot be fixed
 
Useful concurrency is the number of cells *per color*, not the number of cells. To
supply P = 512 at useful efficiency the mesh would need 512 cells of one color,
hence 4096 cells overall, hence cells of side 1.5 at L = 24. That is below
`rc = 2.5`, which breaks both the 27-cell neighbor search and the separation
argument that makes the scheme correct in the first place.
 
The performance ceiling and the correctness condition turn out to be the same
inequality viewed from two directions. Reaching higher core counts requires a
larger box or a coloring with more than eight classes, not a better Allreduce.
