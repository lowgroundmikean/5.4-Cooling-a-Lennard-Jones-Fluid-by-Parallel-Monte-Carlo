/*
 * Cooling a Lennard-Jones fluid by parallel zero-temperature Monte Carlo.
 *
 * AMS 530 Principles of Parallel Computing, Project 5, Problem 5.4
 * Michael Guerrero
 *
 *   V(r) = r^-12 - 2 r^-6   for r < rc = 2.5,   0 otherwise,
 *
 * whose minimum is V(1) = -1. N = 8000 particles in a periodic box of side
 * L = 24, placed at random subject to a minimum separation of 0.9. A move
 * kicks one particle by a vector drawn uniformly from [-0.1, 0.1]^3 and is
 * kept only if the total energy decreases. One sweep is N attempted moves.
 *
 * PARALLEL SCHEME. The box is cut into 8 x 8 x 8 cells of side 3 and each
 * cell is colored by (a mod 2, b mod 2, c mod 2), giving 8 colors. A sweep
 * proceeds in 8 sub-steps; during each, every core moves only particles
 * lying in cells of the active color. Two cells sharing a color are at
 * least 3 apart, which exceeds rc + 2 x 0.1 = 2.7, the furthest two
 * particles can be and still interact after both are kicked. Simultaneous
 * moves in same-colored cells therefore cannot influence one another, and
 * the parallel sweep computes exactly the energy changes a serial sweep
 * would for the same set of moves.
 *
 * DATA LAYOUT. Positions are replicated on every rank; at N = 8000 the
 * whole configuration is 192 kB, so replication is cheaper than tracking
 * ghost regions. Work is partitioned, not data: each rank owns a block of
 * cells and proposes moves only for particles inside them. After each
 * sub-step the displacement array is summed across ranks with one
 * Allreduce, which reconciles every rank's copy. This makes particle
 * migration between cells free: every rank re-bins from identical
 * positions and reaches the identical ownership map without exchanging
 * anything (see report Task 4).
 *
 * Usage:
 *   mpirun -n <P> ./ljquench <N> <L> <sweeps> <seed> <mode>
 *     mode 0 = serial reference (random order, P must be 1)
 *     mode 1 = 8-color parallel scheme
 * Output: CSV on stdout from rank 0.
 */

#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define R_CUT      2.5
#define KICK       0.1
#define MIN_INIT   0.9
#define N_COLORS   8

/* ------------------------------------------------------------------ */
/* Random numbers: SplitMix64-seeded xoshiro256++                      */
/* ------------------------------------------------------------------ */

typedef struct { uint64_t s[4]; } rng_t;

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void rng_init(rng_t *r, uint64_t seed, int stream)
{
    uint64_t key = (seed + 1) * 0x9E3779B97F4A7C15ULL
                 ^ ((uint64_t)(stream + 1)) * 0xBF58476D1CE4E5B9ULL;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&key);
}

static inline uint64_t rotl64(uint64_t x, int k)
{
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(rng_t *r)
{
    uint64_t *s = r->s;
    uint64_t res = rotl64(s[0] + s[3], 23) + s[0];
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    s[2] ^= t;    s[3] = rotl64(s[3], 45);
    return res;
}

static inline double rng_u01(rng_t *r)
{
    return (double)(rng_next(r) >> 11) * 0x1.0p-53;
}

/* ------------------------------------------------------------------ */
/* Globals describing the system                                       */
/* ------------------------------------------------------------------ */

static int    N;            /* particle count                          */
static double L;            /* box side                                */
static double cell_side;    /* L / CELLS_PER_SIDE                      */
static double rc2;          /* squared cutoff                          */
static int    CELLS_PER_SIDE;   /* cells per box side, 8 for the L=24 run  */

static double *px, *py, *pz;        /* replicated positions            */
static int    *cell_of;             /* particle -> linear cell index   */
static int    *cell_head, *cell_next;   /* linked-list cell occupancy  */

/* Minimum image, following r = d - L*round(d/L) exactly as specified. */
static inline double min_image(double d)
{
    return d - L * round(d / L);
}

/* V(r) = r^-12 - 2 r^-6, taking r^2 to avoid a square root. */
static inline double pair_v(double r2)
{
    double inv6 = 1.0 / (r2 * r2 * r2);
    return inv6 * (inv6 - 2.0);
}

static inline int cell_index(double x, double y, double z)
{
    int a = (int)(x / cell_side);
    int b = (int)(y / cell_side);
    int c = (int)(z / cell_side);
    if (a >= CELLS_PER_SIDE) a = CELLS_PER_SIDE - 1;
    if (b >= CELLS_PER_SIDE) b = CELLS_PER_SIDE - 1;
    if (c >= CELLS_PER_SIDE) c = CELLS_PER_SIDE - 1;
    if (a < 0) a = 0;
    if (b < 0) b = 0;
    if (c < 0) c = 0;
    return (a * CELLS_PER_SIDE + b) * CELLS_PER_SIDE + c;
}

static inline int cell_color(int a, int b, int c)
{
    return (a & 1) | ((b & 1) << 1) | ((c & 1) << 2);
}

/* Rebuild the cell occupancy lists from current positions. O(N). */
static void rebin(void)
{
    int ncell = CELLS_PER_SIDE * CELLS_PER_SIDE * CELLS_PER_SIDE;
    for (int c = 0; c < ncell; c++) cell_head[c] = -1;
    for (int i = 0; i < N; i++) {
        int c = cell_index(px[i], py[i], pz[i]);
        cell_of[i] = c;
        cell_next[i] = cell_head[c];
        cell_head[c] = i;
    }
}

/*
 * Energy of particle i, placed at (xi,yi,zi), against all others.
 *
 * Cells have side 3 > rc = 2.5, so every interacting partner lies in the
 * 27-cell neighborhood. At this density that is roughly 420 candidates
 * instead of 8000, a twentyfold saving per trial move.
 */
static double energy_one_at(int i, double xi, double yi, double zi)
{
    int a0 = (int)(xi / cell_side);
    int b0 = (int)(yi / cell_side);
    int c0 = (int)(zi / cell_side);
    double e = 0.0;

    for (int da = -1; da <= 1; da++)
    for (int db = -1; db <= 1; db++)
    for (int dc = -1; dc <= 1; dc++) {
        int a = (a0 + da + CELLS_PER_SIDE) % CELLS_PER_SIDE;
        int b = (b0 + db + CELLS_PER_SIDE) % CELLS_PER_SIDE;
        int c = (c0 + dc + CELLS_PER_SIDE) % CELLS_PER_SIDE;
        int cid = (a * CELLS_PER_SIDE + b) * CELLS_PER_SIDE + c;

        for (int j = cell_head[cid]; j >= 0; j = cell_next[j]) {
            if (j == i) continue;
            double dx = min_image(xi - px[j]);
            double dy = min_image(yi - py[j]);
            double dz = min_image(zi - pz[j]);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 < rc2) e += pair_v(r2);
        }
    }
    return e;
}

/* Total energy, each pair counted once. */
static double energy_total(void)
{
    double e = 0.0;
    for (int i = 0; i < N; i++) {
        e += energy_one_at(i, px[i], py[i], pz[i]);
    }
    return 0.5 * e;
}

/*
 * Random initial configuration, rejecting any candidate within MIN_INIT of
 * an existing particle. Generated identically on every rank from the same
 * seed, so no broadcast is needed and all ranks start from the same state.
 */
static void init_random(uint64_t seed)
{
    rng_t r;
    rng_init(&r, seed, 0);

    int ncell = CELLS_PER_SIDE * CELLS_PER_SIDE * CELLS_PER_SIDE;
    for (int c = 0; c < ncell; c++) cell_head[c] = -1;

    double min2 = MIN_INIT * MIN_INIT;
    int placed = 0;
    long attempts = 0;

    while (placed < N) {
        double x = rng_u01(&r) * L;
        double y = rng_u01(&r) * L;
        double z = rng_u01(&r) * L;
        attempts++;

        /* The exclusion radius 0.9 is below the cell side, so a candidate
         * can only conflict with particles in the 27 neighboring cells. */
        int a0 = (int)(x / cell_side);
        int b0 = (int)(y / cell_side);
        int c0 = (int)(z / cell_side);
        int ok = 1;

        for (int da = -1; da <= 1 && ok; da++)
        for (int db = -1; db <= 1 && ok; db++)
        for (int dc = -1; dc <= 1 && ok; dc++) {
            int a = (a0 + da + CELLS_PER_SIDE) % CELLS_PER_SIDE;
            int b = (b0 + db + CELLS_PER_SIDE) % CELLS_PER_SIDE;
            int c = (c0 + dc + CELLS_PER_SIDE) % CELLS_PER_SIDE;
            int cid = (a * CELLS_PER_SIDE + b) * CELLS_PER_SIDE + c;
            for (int j = cell_head[cid]; j >= 0; j = cell_next[j]) {
                double dx = min_image(x - px[j]);
                double dy = min_image(y - py[j]);
                double dz = min_image(z - pz[j]);
                if (dx * dx + dy * dy + dz * dz < min2) { ok = 0; break; }
            }
        }
        if (!ok) continue;

        px[placed] = x; py[placed] = y; pz[placed] = z;
        int cid = cell_index(x, y, z);
        cell_of[placed] = cid;
        cell_next[placed] = cell_head[cid];
        cell_head[cid] = placed;
        placed++;
    }

    if (attempts > 0) { /* silence unused warning in non-verbose builds */ }
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    int rank, nproc;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);

    if (argc < 6) {
        if (rank == 0) {
            fprintf(stderr, "usage: %s <N> <L> <sweeps> <seed> <mode>\n"
                            "  mode 0 = serial reference, 1 = 8-color\n"
                            "  optional 6th arg: cells per side (default 8)\n",
                    argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    N            = atoi(argv[1]);
    L            = atof(argv[2]);
    int sweeps   = atoi(argv[3]);
    uint64_t sd  = (uint64_t)atoll(argv[4]);
    int mode     = atoi(argv[5]);
    CELLS_PER_SIDE = (argc > 6) ? atoi(argv[6]) : 8;

    cell_side = L / CELLS_PER_SIDE;
    rc2 = R_CUT * R_CUT;

    /* The 27-cell neighborhood is only correct when a cell is at least
     * the cutoff wide (no interaction is missed) and there are at least
     * three cells per side (no cell is visited twice through the periodic
     * wrap). The L = 24 run uses 8 cells of side 3, satisfying both. */
    if (cell_side < R_CUT || CELLS_PER_SIDE < 3) {
        if (rank == 0) {
            fprintf(stderr, "error: %d cells of side %.3f violates "
                    "cell_side >= rc = %.2f and cells >= 3.\n",
                    CELLS_PER_SIDE, cell_side, R_CUT);
        }
        MPI_Finalize();
        return 1;
    }
    /* Two-coloring by parity needs an even number of cells per side, or
     * cells 0 and ncs-1 share a color while touching across the boundary. */
    if (mode == 1 && (CELLS_PER_SIDE & 1)) {
        if (rank == 0) {
            fprintf(stderr, "error: the 8-color scheme needs an even cell "
                    "count per side; got %d.\n", CELLS_PER_SIDE);
        }
        MPI_Finalize();
        return 1;
    }

    /* The core grid must be a perfect cube dividing the 8 cells per side. */
    int pd = (int)(cbrt((double)nproc) + 0.5);
    if (mode == 1 && (pd * pd * pd != nproc
                      || CELLS_PER_SIDE % pd != 0)) {
        if (rank == 0) {
            fprintf(stderr, "error: P = %d must be a cube dividing %d^3.\n",
                    nproc, CELLS_PER_SIDE);
        }
        MPI_Finalize();
        return 1;
    }

    int ncell = CELLS_PER_SIDE * CELLS_PER_SIDE * CELLS_PER_SIDE;
    px = malloc(N * sizeof(double));
    py = malloc(N * sizeof(double));
    pz = malloc(N * sizeof(double));
    cell_of   = malloc(N * sizeof(int));
    cell_next = malloc(N * sizeof(int));
    cell_head = malloc(ncell * sizeof(int));
    double *dx_buf = calloc(3 * N, sizeof(double));
    double *dx_sum = calloc(3 * N, sizeof(double));
    int    *clist  = malloc(N * sizeof(int));

    init_random(sd);
    rebin();

    double e0 = energy_total();
    if (rank == 0) {
        printf("mode,P,N,L,sweeps,sweep_idx,e_per_n,accepted,"
               "t_sweep,t_max,t_mean,imbalance\n");
        printf("%s,%d,%d,%.4f,%d,0,%.6f,0,0.0,0.0,0.0,0.0\n",
               mode ? "parallel" : "serial", nproc, N, L, sweeps, e0 / N);
        fflush(stdout);
    }

    /* Each rank owns a pd x pd x pd block of cells. For P = 64 that block
     * is 2 x 2 x 2 and therefore holds exactly one cell of each color, so
     * every rank has work in every sub-step. For P = 512 each rank owns a
     * single cell and thus one color only, leaving seven eighths of the
     * ranks idle in each sub-step. That is a property of the decomposition,
     * not of the implementation, and it caps the attainable speedup. */
    int cpd = CELLS_PER_SIDE / (pd > 0 ? pd : 1);
    int my_a0 = 0, my_b0 = 0, my_c0 = 0;
    if (mode == 1) {
        my_a0 = (rank / (pd * pd)) * cpd;
        my_b0 = ((rank / pd) % pd) * cpd;
        my_c0 = (rank % pd) * cpd;
    }

    rng_t rng;
    rng_init(&rng, sd, rank + 1);

    double e = e0;
    long total_accepted = 0;
    double t_total = 0.0;
    long my_accepted = 0;      /* this rank only, for I(P,N) */
    double my_time = 0.0;

    for (int s = 1; s <= sweeps; s++) {

        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        long accepted = 0;
        double de_local = 0.0;

        if (mode == 0) {
            /* Serial reference: N moves, particle chosen at random. */
            for (int step = 0; step < N; step++) {
                int i = (int)(rng_u01(&rng) * N);
                if (i >= N) i = N - 1;

                double xo = px[i], yo = py[i], zo = pz[i];
                double xn = xo + KICK * (2.0 * rng_u01(&rng) - 1.0);
                double yn = yo + KICK * (2.0 * rng_u01(&rng) - 1.0);
                double zn = zo + KICK * (2.0 * rng_u01(&rng) - 1.0);
                xn -= L * floor(xn / L);
                yn -= L * floor(yn / L);
                zn -= L * floor(zn / L);

                double de = energy_one_at(i, xn, yn, zn)
                          - energy_one_at(i, xo, yo, zo);

                if (de < 0.0) {
                    int c_old = cell_of[i];
                    px[i] = xn; py[i] = yn; pz[i] = zn;
                    e += de;
                    accepted++;
                    /* A 0.1 kick almost never crosses a cell boundary of
                     * width 3, so rebuild the lists only when the particle
                     * actually migrates. */
                    if (cell_index(xn, yn, zn) != c_old) rebin();
                }
            }
        } else {
            /* Eight-color sweep. Every particle is offered one move. */
            memset(dx_buf, 0, 3 * N * sizeof(double));

            for (int color = 0; color < N_COLORS; color++) {

                for (int a = my_a0; a < my_a0 + cpd; a++)
                for (int b = my_b0; b < my_b0 + cpd; b++)
                for (int c = my_c0; c < my_c0 + cpd; c++) {
                    if (cell_color(a, b, c) != color) continue;
                    int cid = (a * CELLS_PER_SIDE + b) * CELLS_PER_SIDE + c;

                    /* Snapshot the occupants before moving any of them: an
                     * accepted move can migrate a particle and rebuild the
                     * lists, which would corrupt a live traversal. */
                    int nlist = 0;
                    for (int i = cell_head[cid]; i >= 0; i = cell_next[i]) {
                        if (nlist < N) clist[nlist++] = i;
                    }

                    for (int t = 0; t < nlist; t++) {
                        int i = clist[t];
                        double xo = px[i], yo = py[i], zo = pz[i];
                        double kx = KICK * (2.0 * rng_u01(&rng) - 1.0);
                        double ky = KICK * (2.0 * rng_u01(&rng) - 1.0);
                        double kz = KICK * (2.0 * rng_u01(&rng) - 1.0);
                        double xn = xo + kx, yn = yo + ky, zn = zo + kz;
                        xn -= L * floor(xn / L);
                        yn -= L * floor(yn / L);
                        zn -= L * floor(zn / L);

                        double de = energy_one_at(i, xn, yn, zn)
                                  - energy_one_at(i, xo, yo, zo);

                        if (de < 0.0) {
                            /* Apply at once. Particles sharing a cell are
                             * within the cutoff of each other, so a later
                             * move in this same cell must see the updated
                             * position. Only moves in DIFFERENT cells of
                             * the same color are guaranteed independent,
                             * and those live on other ranks. */
                            int c_old = cell_of[i];
                            px[i] = xn; py[i] = yn; pz[i] = zn;
                            dx_buf[3 * i    ] = kx;
                            dx_buf[3 * i + 1] = ky;
                            dx_buf[3 * i + 2] = kz;
                            de_local += de;
                            accepted++;
                            if (cell_index(xn, yn, zn) != c_old) rebin();
                        }
                    }
                }

                /* Reconcile. Because same-colored cells cannot interact,
                 * every rank's displacements are independent and summing
                 * them is exact rather than an approximation. */
                MPI_Allreduce(dx_buf, dx_sum, 3 * N, MPI_DOUBLE, MPI_SUM,
                              MPI_COMM_WORLD);

                /* Each particle is owned by exactly one rank, so the sum
                 * equals that owner's displacement. Subtracting our own
                 * contribution leaves only the other ranks' moves, which we
                 * have not yet applied. */
                for (int i = 0; i < N; i++) {
                    double ax = dx_sum[3 * i    ] - dx_buf[3 * i    ];
                    double ay = dx_sum[3 * i + 1] - dx_buf[3 * i + 1];
                    double az = dx_sum[3 * i + 2] - dx_buf[3 * i + 2];
                    if (ax != 0.0 || ay != 0.0 || az != 0.0) {
                        px[i] += ax; py[i] += ay; pz[i] += az;
                        px[i] -= L * floor(px[i] / L);
                        py[i] -= L * floor(py[i] / L);
                        pz[i] -= L * floor(pz[i] / L);
                    }
                }
                memset(dx_buf, 0, 3 * N * sizeof(double));

                /* Migration: positions are identical on every rank, so
                 * re-binning reproduces the same ownership map everywhere
                 * with no communication at all. */
                rebin();
            }
        }

        double t1 = MPI_Wtime();
        double t_local = t1 - t0;

        /* Energy and acceptance are global sums; the wall time of a sweep
         * is set by the slowest rank, so that is a max, not a mean. */
        double t_max = t_local, t_sum = t_local;
        long acc_sum = accepted;
        double de_sum = de_local;

        if (mode == 1) {
            MPI_Allreduce(MPI_IN_PLACE, &t_max,  1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &t_sum,  1, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &acc_sum, 1, MPI_LONG, MPI_SUM,
                          MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &de_sum, 1, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
            e += de_sum;
        }

        double t_mean = t_sum / nproc;
        /* Load imbalance: how far the slowest rank runs beyond the average.
         * Zero is perfect; with P = 512 only one color's worth of ranks has
         * work per sub-step, so this should be large. */
        double imb = (t_mean > 0.0) ? (t_max - t_mean) / t_mean : 0.0;

        total_accepted += acc_sum;
        t_total += t_max;
        my_accepted += accepted;
        my_time += t_local;

        if (rank == 0) {
            printf("%s,%d,%d,%.4f,%d,%d,%.6f,%ld,%.6f,%.6f,%.6f,%.4f\n",
                   mode ? "parallel" : "serial", nproc, N, L, sweeps, s,
                   e / N, acc_sum, t_max, t_max, t_mean, imb);
            fflush(stdout);
        }
    }

    /* Task 4: per-core accepted moves and elapsed time, plus the load
     * imbalance I(P,N) built from them. */
    {
        double mine[2] = {(double)my_accepted, my_time};
        double *all = (rank == 0) ? malloc(2 * nproc * sizeof(double)) : NULL;
        MPI_Gather(mine, 2, MPI_DOUBLE, all, 2, MPI_DOUBLE, 0,
                   MPI_COMM_WORLD);
        if (rank == 0) {
            double tmax = 0.0, tsum = 0.0, amax = 0.0, asum = 0.0;
            for (int q = 0; q < nproc; q++) {
                double a = all[2 * q], t = all[2 * q + 1];
                if (t > tmax) tmax = t;
                if (a > amax) amax = a;
                tsum += t; asum += a;
            }
            double tmean = tsum / nproc, amean = asum / nproc;
            printf("#percore,P,N,rank,accepted,seconds\n");
            for (int q = 0; q < nproc; q++) {
                printf("#percore,%d,%d,%d,%.0f,%.6f\n",
                       nproc, N, q, all[2 * q], all[2 * q + 1]);
            }
            printf("#summary,P,N,t_max,t_mean,I_time,acc_max,acc_mean,"
                   "I_acc,t_per_sweep\n");
            printf("#summary,%d,%d,%.6f,%.6f,%.4f,%.0f,%.1f,%.4f,%.6f\n",
                   nproc, N, tmax, tmean,
                   tmean > 0 ? (tmax - tmean) / tmean : 0.0,
                   amax, amean,
                   amean > 0 ? (amax - amean) / amean : 0.0,
                   t_total / sweeps);
            fflush(stdout);
            free(all);
        }
    }

    /* Recompute from scratch: incremental energy accumulated over 100
     * sweeps must agree with a direct evaluation, or the bookkeeping is
     * wrong somewhere. */
    double e_check = energy_total();
    if (rank == 0) {
        fprintf(stderr, "# P=%d incremental E/N=%.8f  direct E/N=%.8f  "
                "drift=%.3e  accepted=%ld  total_t=%.3f s  t/sweep=%.5f s\n",
                nproc, e / N, e_check / N, fabs(e - e_check) / N,
                total_accepted, t_total, t_total / sweeps);
    }

    free(px); free(py); free(pz);
    free(cell_of); free(cell_next); free(cell_head);
    free(dx_buf); free(dx_sum); free(clist);
    MPI_Finalize();
    return 0;
}
