/* transport_omp.c — 2D ADI (Peaceman–Rachford) solver for the
 * advection–diffusion–reaction equation, OpenMP parallel version.
 *
 * Equation:
 *   dC/dt + Vx*dC/dx + Vy*dC/dy = Dx*d2C/dx2 + Dy*d2C/dy2 - lambda*C + S(x,y)
 *
 * Discretisation follows the sequential Python prototype:
 *   half step 1 (x implicit): (I - dt/2 Lx) C*    = (I + dt/2 Ly) C^n + dt/2 R(C^n)
 *   half step 2 (y implicit): (I - dt/2 Ly) C^n+1 = (I + dt/2 Lx) C*  + dt/2 R(C*)
 *
 * Parallelism: the tridiagonal systems of one half step are independent
 * (one system per grid line), so each thread solves a subset of lines.
 *
 * Build (MinGW-w64 / w64devkit):
 *   gcc -O2 -fopenmp -shared -o transport_omp.dll transport_omp.c
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#ifdef _OPENMP
#define NOW() omp_get_wtime()
#else
#define NOW() 0.0
#endif

/* ------------------------------------------------------------------ */
/* Configuration passed from Python (must match the ctypes Structure)  */
/* ------------------------------------------------------------------ */
typedef struct {
    int    nx, ny;
    double x_min, x_max, y_min, y_max;
    double t_start, t_end, dt;
    int    adaptive_dt;
    double cfl_target;
    int    vel_type;        /* 0 uniform, 1 poiseuille                */
    double vx, vy;
    double Dx, Dy;
    double decay_rate;
    int    source_enabled;
    int    source_type;     /* 0 none, 1 gaussian, 2 constant         */
    double src_x0, src_y0, src_amp, src_sigma;
    int    ic_type;         /* 0 gaussian, 1 uniform, 2 zero, 3 step  */
    double ic_x0, ic_y0, ic_amp, ic_sx, ic_sy;
    int    bc_type;         /* 0 dirichlet, 1 neumann                 */
    double bc_left, bc_right, bc_bottom, bc_top;
    int    save_interval;
} params_t;

/* internal grid context */
typedef struct {
    int nx, ny;
    double dx, dy;
    double *x, *y;
    double *Vx, *Vy;        /* layout A: idx = j*nx + i  (x contiguous) */
    double *VyT;            /* layout B: idx = i*ny + j  (y contiguous) */
    double *S;              /* source term S(x,y), time independent    */
    double vx_max, vy_max;
    double rdx2, rdy2;      /* Dx/dx^2, Dy/dy^2                       */
} grid_t;

/* ------------------------------------------------------------------ */
/* Small helpers                                                      */
/* ------------------------------------------------------------------ */
static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) { fprintf(stderr, "transport_omp: out of memory\n"); exit(1); }
    return p;
}

/* Thomas algorithm for one tridiagonal system: a*x = d */
static void thomas(int n, const double *a, const double *b,
                   const double *c, const double *d, double *x,
                   double *cp)
{
    int i;
    cp[0] = c[0] / b[0];
    x[0]  = d[0] / b[0];
    for (i = 1; i < n; ++i) {
        double m = b[i] - a[i] * cp[i - 1];
        cp[i] = c[i] / m;
        x[i]  = (d[i] - a[i] * x[i - 1]) / m;
    }
    for (i = n - 2; i >= 0; --i)
        x[i] -= cp[i] * x[i + 1];
}

/* ------------------------------------------------------------------ */
/* Grid and fields initialisation                                     */
/* ------------------------------------------------------------------ */
static void grid_init(grid_t *g, const params_t *p)
{
    int i, j, n = p->nx * p->ny;

    g->nx = p->nx; g->ny = p->ny;
    g->dx = (p->x_max - p->x_min) / (double)(p->nx - 1);
    g->dy = (p->y_max - p->y_min) / (double)(p->ny - 1);

    g->x = xmalloc(sizeof(double) * p->nx);
    g->y = xmalloc(sizeof(double) * p->ny);
    for (i = 0; i < p->nx; ++i) g->x[i] = p->x_min + i * g->dx;
    for (j = 0; j < p->ny; ++j) g->y[j] = p->y_min + j * g->dy;

    g->Vx = xmalloc(sizeof(double) * n);
    g->Vy = xmalloc(sizeof(double) * n);
    g->vx_max = 0.0; g->vy_max = 0.0;

    for (j = 0; j < p->ny; ++j) {
        for (i = 0; i < p->nx; ++i) {
            int k = j * p->nx + i;
            double vx = 0.0, vy = 0.0;
            if (p->vel_type == 0) {              /* uniform */
                vx = p->vx; vy = p->vy;
            } else {                             /* Poiseuille along y */
                double L  = p->y_max - p->y_min;
                double y0 = p->y_min;
                double yy = g->y[j];
                vx = p->vx * 4.0 * (yy - y0) * (y0 + L - yy) / (L * L);
                vy = 0.0;
            }
            g->Vx[k] = vx; g->Vy[k] = vy;
            if (fabs(vx) > g->vx_max) g->vx_max = fabs(vx);
            if (fabs(vy) > g->vy_max) g->vy_max = fabs(vy);
        }
    }

    g->rdx2 = p->Dx / (g->dx * g->dx);
    g->rdy2 = p->Dy / (g->dy * g->dy);

    /* transposed copy of Vy so that y-lines are contiguous in layout B */
    g->VyT = xmalloc(sizeof(double) * n);
    for (j = 0; j < p->ny; ++j)
        for (i = 0; i < p->nx; ++i)
            g->VyT[(size_t)i * p->ny + j] = g->Vy[(size_t)j * p->nx + i];

    /* Source field S(x,y) is time independent here: precompute once. */
    g->S = xmalloc(sizeof(double) * n);
    for (j = 0; j < p->ny; ++j) {
        for (i = 0; i < p->nx; ++i) {
            int k = j * p->nx + i;
            double s = 0.0;
            if (p->source_enabled) {
                if (p->source_type == 1) {
                    double dx0 = g->x[i] - p->src_x0;
                    double dy0 = g->y[j] - p->src_y0;
                    s = p->src_amp * exp(-(dx0 * dx0 + dy0 * dy0) /
                                         (2.0 * p->src_sigma * p->src_sigma));
                } else if (p->source_type == 2) {
                    s = p->src_amp;
                }
            }
            g->S[k] = s;
        }
    }
}

static void grid_free(grid_t *g)
{
    free(g->x); free(g->y); free(g->Vx); free(g->Vy); free(g->VyT); free(g->S);
    g->x = g->y = g->Vx = g->Vy = g->VyT = g->S = NULL;
}

/* initial condition C(x,y,0) */
static void init_field(double *C, const grid_t *g, const params_t *p)
{
    int i, j;
    for (j = 0; j < p->ny; ++j) {
        for (i = 0; i < p->nx; ++i) {
            int k = j * p->nx + i;
            double x = g->x[i], y = g->y[j], v = 0.0;
            switch (p->ic_type) {
            case 0:  /* gaussian */
                v = p->ic_amp * exp(-((x - p->ic_x0) * (x - p->ic_x0)) /
                                    (2.0 * p->ic_sx * p->ic_sx)
                                  - ((y - p->ic_y0) * (y - p->ic_y0)) /
                                    (2.0 * p->ic_sy * p->ic_sy));
                break;
            case 1: v = p->ic_amp; break;
            case 2: v = 0.0; break;
            case 3: v = (x <= p->ic_x0) ? p->ic_amp : 0.0; break;
            default: v = 0.0; break;
            }
            C[k] = v;
        }
    }
}

/* boundary conditions in place */
static void apply_bc(double *C, const grid_t *g, const params_t *p)
{
    int i, j;
    if (p->bc_type == 0) {                       /* Dirichlet */
        for (j = 0; j < g->ny; ++j) {
            C[j * g->nx + 0]         = p->bc_left;
            C[j * g->nx + g->nx - 1] = p->bc_right;
        }
        for (i = 0; i < g->nx; ++i) {
            C[0 * g->nx + i]             = p->bc_bottom;
            C[(g->ny - 1) * g->nx + i]   = p->bc_top;
        }
    } else {                                     /* Neumann: zero flux */
        for (j = 0; j < g->ny; ++j) {
            C[j * g->nx + 0]         = C[j * g->nx + 1];
            C[j * g->nx + g->nx - 1] = C[j * g->nx + g->nx - 2];
        }
        for (i = 0; i < g->nx; ++i) {
            C[0 * g->nx + i]           = C[1 * g->nx + i];
            C[(g->ny - 1) * g->nx + i] = C[(g->ny - 2) * g->nx + i];
        }
    }
}

/* ------------------------------------------------------------------ */
/* Explicit operators (right-hand sides)                              */
/* ------------------------------------------------------------------ */
static void apply_Lx(double *out, const double *C, const grid_t *g,
                     const params_t *p)
{
    const int nx = g->nx, ny = g->ny;
    const double dx = g->dx, r = g->rdx2;
    int i, j;

    memset(out, 0, sizeof(double) * (size_t)(nx * ny));

    #pragma omp parallel for schedule(static)
    for (j = 0; j < ny; ++j) {
        const double *row = C + (size_t)j * nx;
        double *orow = out + (size_t)j * nx;
        const double *vrow = g->Vx + (size_t)j * nx;
        for (i = 1; i < nx - 1; ++i) {
            double u  = vrow[i];
            double cm = row[i - 1], cc = row[i], cp = row[i + 1];
            double adv = (u >= 0.0) ? -u * (cc - cm) / dx
                                    : -u * (cp - cc) / dx;
            double dif = r * (cm - 2.0 * cc + cp);
            orow[i] = adv + dif;
        }
    }
}

static void apply_Ly(double *out, const double *C, const grid_t *g,
                     const params_t *p)
{
    const int nx = g->nx, ny = g->ny;
    const double dy = g->dy, r = g->rdy2;
    int i, j;

    memset(out, 0, sizeof(double) * (size_t)(nx * ny));

    /* rows are contiguous: three neighbouring rows are walked in parallel */
    #pragma omp parallel for schedule(static)
    for (j = 1; j < ny - 1; ++j) {
        const double *cm_row = C + (size_t)(j - 1) * nx;
        const double *cc_row = C + (size_t)j * nx;
        const double *cp_row = C + (size_t)(j + 1) * nx;
        const double *vrow   = g->Vy + (size_t)j * nx;
        double *orow         = out + (size_t)j * nx;
        for (i = 0; i < nx; ++i) {
            double v  = vrow[i];
            double cm = cm_row[i], cc = cc_row[i], cp = cp_row[i];
            double adv = (v >= 0.0) ? -v * (cc - cm) / dy
                                    : -v * (cp - cc) / dy;
            orow[i] = adv + r * (cm - 2.0 * cc + cp);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Implicit half steps: one tridiagonal system per grid line          */
/* ------------------------------------------------------------------ */
static void solve_x_implicit(double *Cout, const double *rhs,
                             const grid_t *g, const params_t *p, double dt2)
{
    const int nx = g->nx, ny = g->ny;
    const double dx = g->dx, r = g->rdx2;

    #pragma omp parallel
    {
        double *a  = xmalloc(sizeof(double) * nx);
        double *b  = xmalloc(sizeof(double) * nx);
        double *c  = xmalloc(sizeof(double) * nx);
        double *d  = xmalloc(sizeof(double) * nx);
        double *cp = xmalloc(sizeof(double) * nx);
        int j;

        #pragma omp for schedule(static)
        for (j = 0; j < ny; ++j) {
            const double *vrow = g->Vx + (size_t)j * nx;
            const double *rrow = rhs + (size_t)j * nx;
            double *orow = Cout + (size_t)j * nx;
            int i;

            for (i = 1; i < nx - 1; ++i) {
                double u = vrow[i];
                double alo = (u > 0.0) ? u / dx : 0.0;
                double ahi = (u < 0.0) ? -u / dx : 0.0;
                a[i] = -dt2 * (alo + r);
                b[i] =  1.0 + dt2 * (alo + ahi + 2.0 * r);
                c[i] = -dt2 * (ahi + r);
                d[i] = rrow[i];
            }
            if (p->bc_type == 0) {
                a[0] = 0.0; b[0] = 1.0; c[0] = 0.0; d[0] = p->bc_left;
                a[nx - 1] = 0.0; b[nx - 1] = 1.0; c[nx - 1] = 0.0;
                d[nx - 1] = p->bc_right;
            } else {
                a[0] = 0.0; b[0] = 1.0; c[0] = -1.0; d[0] = 0.0;
                a[nx - 1] = -1.0; b[nx - 1] = 1.0; c[nx - 1] = 0.0;
                d[nx - 1] = 0.0;
            }
            thomas(nx, a, b, c, d, orow, cp);
        }
        free(a); free(b); free(c); free(d); free(cp);
    }
}

/* Blocked parallel transpose: layout A (ny x nx) -> layout B (nx x ny) */
static void transpose_A2B(const double *A, double *B, int ny, int nx)
{
    const int BS = 32;
    int jb, ib;
    #pragma omp parallel for schedule(static) private(ib)
    for (jb = 0; jb < ny; jb += BS) {
        int j2 = (jb + BS < ny) ? jb + BS : ny, j;
        for (ib = 0; ib < nx; ib += BS) {
            int i2 = (ib + BS < nx) ? ib + BS : nx, i;
            for (j = jb; j < j2; ++j)
                for (i = ib; i < i2; ++i)
                    B[(size_t)i * ny + j] = A[(size_t)j * nx + i];
        }
    }
}

/* Blocked parallel transpose: layout B (nx x ny) -> layout A (ny x nx) */
static void transpose_B2A(const double *B, double *A, int ny, int nx)
{
    const int BS = 32;
    int ib, jb;
    #pragma omp parallel for schedule(static) private(jb)
    for (ib = 0; ib < nx; ib += BS) {
        int i2 = (ib + BS < nx) ? ib + BS : nx, i;
        for (jb = 0; jb < ny; jb += BS) {
            int j2 = (jb + BS < ny) ? jb + BS : ny, j;
            for (i = ib; i < i2; ++i)
                for (j = jb; j < j2; ++j)
                    A[(size_t)j * nx + i] = B[(size_t)i * ny + j];
        }
    }
}

/* Boundary conditions for layout B (idx = i*ny + j) */
static void apply_bc_B(double *C, const grid_t *g, const params_t *p)
{
    const int nx = g->nx, ny = g->ny;
    int i, j;
    if (p->bc_type == 0) {
        for (i = 0; i < nx; ++i) {
            C[(size_t)i * ny + 0]        = p->bc_bottom;
            C[(size_t)i * ny + ny - 1]   = p->bc_top;
        }
        for (j = 0; j < ny; ++j) {
            C[0 * (size_t)ny + j]              = p->bc_left;
            C[(size_t)(nx - 1) * ny + j]       = p->bc_right;
        }
    } else {
        for (i = 0; i < nx; ++i) {
            C[(size_t)i * ny + 0]      = C[(size_t)i * ny + 1];
            C[(size_t)i * ny + ny - 1] = C[(size_t)i * ny + ny - 2];
        }
        for (j = 0; j < ny; ++j) {
            C[0 * (size_t)ny + j]        = C[1 * (size_t)ny + j];
            C[(size_t)(nx - 1) * ny + j] = C[(size_t)(nx - 2) * ny + j];
        }
    }
}

/* Tridiagonal solve along y for every x-line, both fields in layout B */
static void solve_y_lines(double *Cout, const double *rhs,
                          const grid_t *g, const params_t *p, double dt2)
{
    const int nx = g->nx, ny = g->ny;
    const double dy = g->dy, r = g->rdy2;

    #pragma omp parallel
    {
        double *a  = xmalloc(sizeof(double) * ny);
        double *b  = xmalloc(sizeof(double) * ny);
        double *c  = xmalloc(sizeof(double) * ny);
        double *d  = xmalloc(sizeof(double) * ny);
        double *cp = xmalloc(sizeof(double) * ny);
        int i;

        #pragma omp for schedule(static)
        for (i = 0; i < nx; ++i) {
            const double *rr = rhs + (size_t)i * ny;
            const double *vv = g->VyT + (size_t)i * ny;
            double *oo = Cout + (size_t)i * ny;
            int j;

            for (j = 1; j < ny - 1; ++j) {
                double v = vv[j];
                double alo = (v > 0.0) ? v / dy : 0.0;
                double ahi = (v < 0.0) ? -v / dy : 0.0;
                a[j] = -dt2 * (alo + r);
                b[j] =  1.0 + dt2 * (alo + ahi + 2.0 * r);
                c[j] = -dt2 * (ahi + r);
                d[j] = rr[j];
            }
            if (p->bc_type == 0) {
                a[0] = 0.0; b[0] = 1.0; c[0] = 0.0; d[0] = p->bc_bottom;
                a[ny - 1] = 0.0; b[ny - 1] = 1.0; c[ny - 1] = 0.0;
                d[ny - 1] = p->bc_top;
            } else {
                a[0] = 0.0; b[0] = 1.0; c[0] = -1.0; d[0] = 0.0;
                a[ny - 1] = -1.0; b[ny - 1] = 1.0; c[ny - 1] = 0.0;
                d[ny - 1] = 0.0;
            }
            thomas(ny, a, b, c, d, oo, cp);
        }
        free(a); free(b); free(c); free(d); free(cp);
    }
}

/* ------------------------------------------------------------------ */
/* Public API                                                         */
/* ------------------------------------------------------------------ */
/* accumulated wall time per phase (profiling aid) */
static double g_phase[8];
enum { PH_REACT = 0, PH_LY, PH_RHS1, PH_SOLVE_X, PH_LX, PH_RHS2,
       PH_SOLVE_Y, PH_COUNT };

EXPORT void transport_stats(double *out)
{
    int i;
    for (i = 0; i < PH_COUNT; ++i) out[i] = g_phase[i];
}

EXPORT void transport_stats_reset(void)
{
    int i;
    for (i = 0; i < PH_COUNT; ++i) g_phase[i] = 0.0;
}

EXPORT int transport_set_threads(int n)
{
#ifdef _OPENMP
    omp_set_num_threads(n);
    return omp_get_max_threads();
#else
    (void)n;
    return 1;
#endif
}

EXPORT int transport_get_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* Run the simulation.
 * C_out        : nx*ny doubles, final field
 * snap_times   : capacity snap_cap
 * snap_fields  : capacity snap_cap * nx*ny
 * snap_count   : number of snapshots actually written
 * returns      : number of time steps performed
 */
EXPORT int transport_run(const params_t *p,
                         double *C_out,
                         double *snap_times,
                         double *snap_fields,
                         int snap_cap,
                         int *snap_count)
{
    grid_t g;
    const int n = p->nx * p->ny;
    double *C     = xmalloc(sizeof(double) * n);
    double *Cstar = xmalloc(sizeof(double) * n);
    double *tmp   = xmalloc(sizeof(double) * n);
    double *rhs   = xmalloc(sizeof(double) * n);
    double *rhsB  = xmalloc(sizeof(double) * n);   /* layout B */
    double *CB    = xmalloc(sizeof(double) * n);   /* layout B */

    double t = p->t_start;
    int step = 0, nsnap = 0;
    const int save_interval = (p->save_interval > 0) ? p->save_interval : 10;

    grid_init(&g, p);
    init_field(C, &g, p);
    apply_bc(C, &g, p);

    if (snap_times && snap_fields && snap_cap > 0) {
        memcpy(snap_fields, C, sizeof(double) * n);
        snap_times[0] = t;
        nsnap = 1;
    }

    while (t < p->t_end - 1e-12) {
        double dt_step = p->t_end - t;
        if (dt_step > p->dt) dt_step = p->dt;

        if (p->adaptive_dt) {
            double speed_sum = g.vx_max / g.dx + g.vy_max / g.dy;
            double cfl = dt_step * speed_sum;
            if (cfl > 1.0 && speed_sum > 0.0) {
                double dt_sugg = p->cfl_target / speed_sum;
                if (dt_sugg < dt_step) dt_step = dt_sugg;
            }
        }

        const double dt2 = 0.5 * dt_step;
        double tp0;

        /* ---- half step 1: x implicit ---- */
        tp0 = NOW();
        apply_Ly(tmp, C, &g, p);
        g_phase[PH_LY] += NOW() - tp0;

        tp0 = NOW();
        {
            int i;
            const double c1 = 1.0 - dt2 * p->decay_rate;
            #pragma omp parallel for schedule(static)
            for (i = 0; i < n; ++i)
                rhs[i] = c1 * C[i] + dt2 * (tmp[i] + g.S[i]);
        }
        g_phase[PH_RHS1] += NOW() - tp0;

        tp0 = NOW();
        solve_x_implicit(Cstar, rhs, &g, p, dt2);
        apply_bc(Cstar, &g, p);
        g_phase[PH_SOLVE_X] += NOW() - tp0;

        /* ---- half step 2: y implicit ---- */
        tp0 = NOW();
        apply_Lx(tmp, Cstar, &g, p);
        g_phase[PH_LX] += NOW() - tp0;

        tp0 = NOW();
        {
            int i;
            const double c1 = 1.0 - dt2 * p->decay_rate;
            #pragma omp parallel for schedule(static)
            for (i = 0; i < n; ++i)
                rhs[i] = c1 * Cstar[i] + dt2 * (tmp[i] + g.S[i]);
        }
        g_phase[PH_RHS2] += NOW() - tp0;

        tp0 = NOW();
        transpose_A2B(rhs, rhsB, g.ny, g.nx);
        g_phase[PH_RHS2] += NOW() - tp0;

        tp0 = NOW();
        solve_y_lines(CB, rhsB, &g, p, dt2);
        apply_bc_B(CB, &g, p);
        transpose_B2A(CB, C, g.ny, g.nx);
        apply_bc(C, &g, p);
        g_phase[PH_SOLVE_Y] += NOW() - tp0;

        t += dt_step;
        step += 1;

        if (snap_times && snap_fields && nsnap < snap_cap &&
            (step % save_interval) == 0) {
            memcpy(snap_fields + (size_t)nsnap * n, C, sizeof(double) * n);
            snap_times[nsnap] = t;
            nsnap += 1;
        }
    }

    if (C_out) memcpy(C_out, C, sizeof(double) * n);
    if (snap_count) *snap_count = nsnap;

    free(C); free(Cstar); free(tmp); free(rhs);
    grid_free(&g);
    return step;
}
