#include "density_window_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace dreamplace::density_window;

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                          \
        } else {                                                               \
            ++g_pass;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                             \
    do {                                                                       \
        double _a = (a);                                                       \
        double _b = (b);                                                       \
        if (!(std::fabs(_a - _b) <= (tol))) {                                  \
            std::fprintf(stderr,                                               \
                         "FAIL %s:%d: %s  got %.12g expected %.12g\n",         \
                         __FILE__, __LINE__, msg, _a, _b);                     \
            ++g_fail;                                                          \
        } else {                                                               \
            ++g_pass;                                                          \
        }                                                                      \
    } while (0)

static CellView cells_1d(const std::vector<double>& x, const std::vector<double>& w,
                         const std::vector<int>* macro = nullptr) {
    CellView c;
    c.x = x.data();
    c.w = w.data();
    c.n = static_cast<int>(x.size());
    c.macro = macro ? macro->data() : nullptr;
    return c;
}

static CellView cells_2d(const std::vector<double>& x, const std::vector<double>& y,
                         const std::vector<double>& w, const std::vector<double>& h,
                         const std::vector<int>* macro = nullptr) {
    CellView c;
    c.x = x.data();
    c.y = y.data();
    c.w = w.data();
    c.h = h.data();
    c.n = static_cast<int>(x.size());
    c.macro = macro ? macro->data() : nullptr;
    return c;
}

static FixView nofix() {
    FixView f;
    return f;
}

static int finest_index_1d(const WindowProblem& p, double u) {
    const ScaleLevel& L = p.levels[0];
    int ix = 0;
    if (!lookup_window_index(L, p.xl, u, L.nx, &ix)) {
        return -1;
    }
    return ix;
}

// GPT 1D: bin-aligned soft residuals can all be ≤0 while u=0.5 still overflows.
static void test_gpt_sbin_vs_offset() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 2.0, 0.0, 1.0, 1.0, 0.35, 0.0);
    CHECK(p.nscale >= 1, "1D problem has a finest scale");
    CHECK(p.levels[0].delta == 0.25, "finest step is s_bin/4");

    // Cell [0.75, 1.25]: bins [0,1] and [1,2] see 0.25, offset [0.5,1.5] sees 0.5.
    std::vector<double> x = {0.75};
    std::vector<double> w = {0.50};
    CellView cells = cells_1d(x, w);
    ResidualPack pack;
    evaluate_hierarchy(p, cells, nofix(), &pack);
    Metrics m = compute_metrics(p, cells, nofix(), pack);

    const int i0 = finest_index_1d(p, 0.0);
    const int i1 = finest_index_1d(p, 1.0);
    const int ih = finest_index_1d(p, 0.5);
    CHECK(i0 >= 0 && i1 >= 0 && ih >= 0, "u=0, 0.5, 1 exist in finest family");
    const double g0 = pack.g[0][static_cast<size_t>(i0)];
    const double g1 = pack.g[0][static_cast<size_t>(i1)];
    const double gh = pack.g[0][static_cast<size_t>(ih)];
    CHECK(g0 <= 1e-12, "bin window u=0 does not overflow");
    CHECK(g1 <= 1e-12, "bin window u=1 does not overflow");
    CHECK(gh > 1e-8, "offset window u=0.5 still overflows");
    CHECK(m.S_bin <= 1e-12, "S_bin=0 on the bin-aligned sublattice");
    CHECK(m.R_prim > 1e-8, "R_prim sees the offset overflow");
    CHECK(m.R_prim_fine > 1e-8, "R_prim over ALL finest windows is positive");
}

// GPT / W3.2: extra halo finest windows change the feasible set. v1 must not add them.
static void test_gpt_boundary_halo() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 16.0, 0.0, 1.0, 2.0, 0.90, 0.0);
    CHECK(p.nscale >= 2, "need a coarse scale");

    // Leftmost coarse u=0 needs fine u=-delta.
    const ScaleLevel& C = p.levels[1];
    CHECK(!is_admitted_window(p, 1, 0, 0),
          "coarse u=0 is dropped: stencil needs a halo fine window");
    CHECK(C.nx > 0, "coarse grid nonempty");

    int n_geom = C.nwin;
    int n_adm = admitted_count(p, 1);
    CHECK(n_adm < n_geom, "closed family is a strict subset of geometric coarse windows");

    // Layout feasible for every in-domain finest window.
    std::vector<double> x = {0.05};
    std::vector<double> w = {1.60};
    CellView cells = cells_1d(x, w);
    ResidualPack pack;
    evaluate_hierarchy(p, cells, nofix(), &pack);
    bool finest_ok = true;
    for (double g : pack.g[0]) {
        if (g > 1e-10) {
            finest_ok = false;
        }
    }
    CHECK(finest_ok, "in-domain finest family is feasible");

    // Halo fine window u=-delta, treating Omega-exterior as obstacle (cap only on Omega).
    const double u_halo = -p.levels[0].delta;
    const double s0 = p.levels[0].s;
    const double d0 = p.levels[0].delta;
    const double D_halo = soft_overlap_1d(x[0], w[0], u_halo, s0, d0);
    const double cap_halo =
        soft_overlap_1d(0.0, 16.0, u_halo, s0, d0);
    const double g_halo = D_halo - p.rho_t * cap_halo;
    CHECK(g_halo > 1e-8, "adding the halo constraint would reject this layout");
    CHECK(finest_index_1d(p, u_halo) < 0, "halo offset is not in the primal family");
}

// Hard-feasible does not imply soft-feasible (withdrawn claim).
static void test_hard_not_imply_soft() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 3.0, 0.0, 1.0, 1.0, 0.50, 0.0);
    std::vector<double> fx = {0.0};
    std::vector<double> fw = {1.0};
    FixView fix;
    fix.x = fx.data();
    fix.w = fw.data();
    fix.n = 1;
    std::vector<double> x = {1.05};
    std::vector<double> w = {0.05};
    CellView cells = cells_1d(x, w);

    std::vector<double> g_hard;
    evaluate_finest_hard(p, cells, fix, &g_hard);
    bool hard_ok = true;
    for (double g : g_hard) {
        if (g > 1e-12) {
            hard_ok = false;
        }
    }
    CHECK(hard_ok, "hard family (hard D + hard cap) is feasible");

    // Illegal pairing (soft D, hard cap) is the W6.3 counterexample.
    double ux = 0;
    double uy = 0;
    window_origin_of(p, 0, 0, &ux, &uy);
    const double D_soft = soft_mass_window(p, 0, ux, uy, cells.x, cells.y, cells.w,
                                           cells.h, cells.macro, cells.n);
    const double cap_hard = hard_cap_window(p, 0, ux, uy, fix.x, fix.y, fix.w, fix.h, fix.n);
    CHECK(D_soft - p.rho_t * cap_hard > 1e-10,
          "soft D + hard cap rejects a hard-feasible layout (claim withdrawn)");
    (void)uy;
}

static void test_hierarchy_matches_w61() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 16.0, 0.0, 1.0, 2.0, 0.80, 0.0);
    std::vector<double> x = {3.1, 5.4, 7.0};
    std::vector<double> w = {1.2, 0.8, 1.5};
    CellView cells = cells_1d(x, w);
    ResidualPack hier;
    evaluate_hierarchy(p, cells, nofix(), &hier);
    for (int lv = 1; lv < p.nscale; ++lv) {
        std::vector<double> w61;
        evaluate_scale_w61(p, lv, cells, nofix(), &w61);
        const ScaleLevel& L = p.levels[lv];
        int compared = 0;
        for (int i = 0; i < L.nwin; ++i) {
            int ix = 0;
            int iy = 0;
            unflatten(i, L.nx, L.ny, 1, &ix, &iy);
            if (!is_admitted_window(p, lv, ix, iy)) {
                continue;
            }
            CHECK_NEAR(hier.g[static_cast<size_t>(lv)][static_cast<size_t>(i)],
                       w61[static_cast<size_t>(i)], 1e-10,
                       "C_j g_j matches independent W6.1 on admitted coarse windows");
            ++compared;
        }
        CHECK(compared > 0, "at least one admitted coarse window");
    }
}

static void test_hierarchy_2d_matches_w61() {
    WindowProblem p;
    build_problem(&p, 2, 0.0, 16.0, 0.0, 16.0, 2.0, 0.85, 0.0);
    std::vector<double> x = {1.2, 3.0};
    std::vector<double> y = {1.5, 2.8};
    std::vector<double> w = {1.0, 0.7};
    std::vector<double> h = {0.8, 1.1};
    CellView cells = cells_2d(x, y, w, h);
    ResidualPack hier;
    evaluate_hierarchy(p, cells, nofix(), &hier);
    std::vector<double> w61;
    evaluate_scale_w61(p, 1, cells, nofix(), &w61);
    int compared = 0;
    const ScaleLevel& L = p.levels[1];
    for (int i = 0; i < L.nwin; ++i) {
        int ix = 0;
        int iy = 0;
        unflatten(i, L.nx, L.ny, 2, &ix, &iy);
        if (!is_admitted_window(p, 1, ix, iy)) {
            continue;
        }
        CHECK_NEAR(hier.g[1][static_cast<size_t>(i)], w61[static_cast<size_t>(i)], 1e-9,
                   "2D C_j matches W6.1");
        ++compared;
    }
    CHECK(compared > 0, "2D admitted coarse windows exist");
}

static void test_adjoint_matches_forward() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 16.0, 0.0, 1.0, 2.0, 0.8, 0.0);
    std::vector<double> g_fine(static_cast<size_t>(p.levels[0].nwin), 0.0);
    for (int i = 0; i < p.levels[0].nwin; ++i) {
        g_fine[static_cast<size_t>(i)] = 0.01 * (i + 1);
    }
    std::vector<double> g_c;
    apply_C(p, 0, g_fine, &g_c);
    std::vector<double> q(g_c.size(), 0.0);
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = 0.03 * static_cast<double>(i + 2);
    }
    std::vector<double> b_fine(g_fine.size(), 0.0);
    apply_CT(p, 0, q, &b_fine);
    double lhs = 0;
    double rhs = 0;
    for (size_t i = 0; i < g_c.size(); ++i) {
        lhs += q[i] * g_c[i];
    }
    for (size_t i = 0; i < g_fine.size(); ++i) {
        rhs += b_fine[i] * g_fine[i];
    }
    CHECK_NEAR(lhs, rhs, 1e-12, "<q, C g> = <C^T q, g>");
}

// Hard-window residual + matching hard Jacobian: FD agrees, W6.1 does not.
static double hard_overlap_dx(double x, double w, double u, double s) {
    const double left = (x > u && x < u + s) ? 1.0 : 0.0;
    const double right = (x + w > u && x + w < u + s) ? 1.0 : 0.0;
    return right - left;
}

static void test_wrong_window_caught() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 8.0, 0.0, 1.0, 2.0, 0.7, 0.0);
    std::vector<double> x = {1.60};
    std::vector<double> w = {2.00};
    CellView cells = cells_1d(x, w);

    std::vector<double> g_soft;
    std::vector<double> g_hard;
    evaluate_finest_soft(p, cells, nofix(), &g_soft);
    evaluate_finest_hard(p, cells, nofix(), &g_hard);
    double diff = 0;
    for (size_t i = 0; i < g_soft.size(); ++i) {
        diff = std::max(diff, std::fabs(g_soft[i] - g_hard[i]));
    }
    CHECK(diff > 1e-4, "hard residual != W6.1 soft residual");

    // Self-consistent hard gradient vs FD of hard PHR (sigma=1, nu=0, single scale).
    const double sigma = 1.0;
    const double wmu = measure_weight<double>(p, 0);
    auto hard_phr = [&](double xx) {
        double val = 0;
        for (int i = 0; i < p.levels[0].nwin; ++i) {
            double ux = 0;
            double uy = 0;
            window_origin_of(p, 0, i, &ux, &uy);
            const double g =
                hard_overlap_1d(xx, w[0], ux, p.levels[0].s) - p.rho_t * p.levels[0].s;
            const double act = dw_relu(sigma * g);
            val += wmu * (act * act) / (2.0 * sigma);
        }
        return val;
    };
    const double hstep = 1e-6;
    const double fd = (hard_phr(x[0] + hstep) - hard_phr(x[0] - hstep)) / (2.0 * hstep);
    double grad_hard = 0;
    for (int i = 0; i < p.levels[0].nwin; ++i) {
        double ux = 0;
        double uy = 0;
        window_origin_of(p, 0, i, &ux, &uy);
        const double g =
            hard_overlap_1d(x[0], w[0], ux, p.levels[0].s) - p.rho_t * p.levels[0].s;
        const double act = dw_relu(sigma * g);
        const double q = wmu * act;
        grad_hard += q * hard_overlap_dx(x[0], w[0], ux, p.levels[0].s);
    }
    CHECK(std::fabs(fd - grad_hard) / std::max(1.0, std::fabs(fd)) < 2e-4,
          "wrong (hard) forward and backward match each other");

    GradPack gp;
    std::vector<std::vector<double>> nu(1, std::vector<double>(p.levels[0].nwin, 0.0));
    WindowProblem p1 = p;
    p1.nscale = 1;
    phr_value_and_grad(p1, cells, nofix(), nu, sigma, &gp, nullptr);
    const double mismatch = std::fabs(gp.gx[0] - grad_hard);
    if (mismatch <= 1e-3) {
        std::fprintf(stderr, "  soft_grad=%.6g hard_grad=%.6g |diff|=%.6g\n",
                     gp.gx[0], grad_hard, mismatch);
    }
    CHECK(mismatch > 1e-3,
          "W6.1 gradient disagrees with the self-consistent wrong window");
}

static void test_phr_fd_soft() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 16.0, 0.0, 1.0, 2.0, 0.8, 0.0);
    std::vector<double> x = {4.2, 6.1};
    std::vector<double> w = {1.1, 0.9};
    CellView cells = cells_1d(x, w);
    std::vector<std::vector<double>> nu(static_cast<size_t>(p.nscale));
    for (int j = 0; j < p.nscale; ++j) {
        nu[static_cast<size_t>(j)].assign(static_cast<size_t>(p.levels[j].nwin), 0.0);
    }
    GradPack gp;
    phr_value_and_grad(p, cells, nofix(), nu, 1.0, &gp, nullptr);
    const double hstep = 1e-6;
    for (int c = 0; c < 2; ++c) {
        std::vector<double> xp = x;
        std::vector<double> xm = x;
        xp[static_cast<size_t>(c)] += hstep;
        xm[static_cast<size_t>(c)] -= hstep;
        CellView cp = cells_1d(xp, w);
        CellView cm = cells_1d(xm, w);
        GradPack gp1;
        GradPack gm1;
        phr_value_and_grad(p, cp, nofix(), nu, 1.0, &gp1, nullptr);
        phr_value_and_grad(p, cm, nofix(), nu, 1.0, &gm1, nullptr);
        const double fd = (gp1.phr - gm1.phr) / (2.0 * hstep);
        CHECK(std::fabs(fd - gp.gx[static_cast<size_t>(c)]) /
                  std::max(1.0, std::fabs(fd)) <
              2e-4,
              "soft PHR gradient matches FD of W6.1/hierarchy value");
    }
}

static void test_act_not_truncated() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 8.0, 0.0, 1.0, 2.0, 0.5, 0.0);
    std::vector<double> x = {2.0};
    std::vector<double> w = {2.0};
    CellView cells = cells_1d(x, w);
    ResidualPack pack;
    evaluate_hierarchy(p, cells, nofix(), &pack);
    std::vector<std::vector<double>> nu(static_cast<size_t>(p.nscale));
    for (int j = 0; j < p.nscale; ++j) {
        nu[static_cast<size_t>(j)].assign(static_cast<size_t>(p.levels[j].nwin), 0.0);
        for (int i = 0; i < p.levels[j].nwin; ++i) {
            int ix = 0;
            int iy = 0;
            unflatten(i, p.levels[j].nx, p.levels[j].ny, 1, &ix, &iy);
            if (!is_admitted_window(p, j, ix, iy)) {
                continue;
            }
            double ux = 0;
            double uy = 0;
            window_origin_of(p, j, i, &ux, &uy);
            if (soft_overlap_1d(x[0], w[0], ux, p.levels[j].s, p.levels[j].delta) > 1e-8) {
                nu[static_cast<size_t>(j)][static_cast<size_t>(i)] = 12.5;
            }
        }
    }
    std::vector<double> actmax;
    act_true_max_per_cell(p, cells, pack, nu, 1.0, &actmax);
    CHECK(actmax[0] >= 12.5 - 1e-9, "preconditioner uses true act, not a truncated cap");
}

static void test_csr_matches_apply() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 16.0, 0.0, 1.0, 2.0, 0.8, 0.0);
    std::vector<double> g0(static_cast<size_t>(p.levels[0].nwin));
    for (size_t i = 0; i < g0.size(); ++i) {
        g0[i] = std::sin(0.2 * static_cast<double>(i));
    }
    std::vector<double> g1;
    apply_C(p, 0, g0, &g1);
    HierarchyCSR csr;
    pack_C(p, 0, &csr);
    std::vector<double> g1b;
    apply_C_csr(csr, g0, &g1b);
    CHECK(g1.size() == g1b.size(), "CSR coarse size");
    for (size_t i = 0; i < g1.size(); ++i) {
        CHECK_NEAR(g1[i], g1b[i], 1e-14, "CSR apply_C matches stencil apply_C");
    }
}

static void test_stage2_1d() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 16.0, 0.0, 1.0, 2.0, 0.70, 0.0);
    const int n = 6;
    std::vector<double> w(n, 1.0);
    std::vector<double> h;
    std::vector<int> macro(n, 0);
    std::vector<double> xs(n);
    for (int i = 0; i < n; ++i) {
        xs[static_cast<size_t>(i)] = 6.8 + 0.08 * static_cast<double>(i);
    }
    std::vector<double> xm = xs;
    std::vector<double> y;
    AlmResult a1 =
        run_alm_toy(p, &xs, &y, w, h, macro, nofix(), 4.0, 0, 120, 10, 0.20);
    AlmResult a2 =
        run_alm_toy(p, &xm, &y, w, h, macro, nofix(), 4.0, 1, 120, 10, 0.20);
    CHECK(a1.R_prim < 5e-2, "1D single-scale ALM reduces R_prim");
    CHECK(a2.R_prim < 5e-2, "1D multi-scale ALM reduces R_prim");
    std::printf("  stage2 1D single R_prim=%.3e iters=%d  multi R_prim=%.3e iters=%d\n",
                a1.R_prim, a1.iters, a2.R_prim, a2.iters);
    CHECK(a1.mode == std::string("single") && a2.mode == std::string("multi"),
          "modes recorded");
}

static void test_m3_fast_ops_match_naive() {
    WindowProblem p;
    build_problem(&p, 2, 0.0, 8.0, 0.0, 8.0, 2.0, 0.8, 0.0);
    std::vector<double> x = {1.0, 3.2, 5.5};
    std::vector<double> y = {1.5, 2.0, 4.1};
    std::vector<double> w = {1.0, 1.2, 0.8};
    std::vector<double> h = {1.0, 0.9, 1.1};
    std::vector<int> macro(3, 0);
    auto cells = cells_2d(x, y, w, h, &macro);
    std::vector<double> g_naive;
    std::vector<double> g_fast;
    evaluate_finest_soft(p, cells, nofix(), &g_naive);
    evaluate_finest_soft_fast(p, cells, nofix(), &g_fast);
    CHECK(g_naive.size() == g_fast.size(), "M3 fast g0 size");
    double e = 0;
    for (size_t i = 0; i < g_naive.size(); ++i) {
        e = std::max(e, std::fabs(g_naive[i] - g_fast[i]));
    }
    CHECK(e < 1e-12, "M3 fast finest residual matches naive");

    std::vector<double> b = g_naive;
    for (double& v : b) {
        v = dw_relu(v);
    }
    std::vector<double> gx1;
    std::vector<double> gy1;
    std::vector<double> gx2;
    std::vector<double> gy2;
    accumulate_JT(p, cells, b, &gx1, &gy1);
    accumulate_JT_finest_gather(p, cells, b, &gx2, &gy2);
    CHECK(gx1.size() == gx2.size(), "M3 fast JT size");
    double ex = 0;
    double ey = 0;
    for (size_t i = 0; i < gx1.size(); ++i) {
        ex = std::max(ex, std::fabs(gx1[i] - gx2[i]));
        ey = std::max(ey, std::fabs(gy1[i] - gy2[i]));
    }
    CHECK(ex < 1e-12, "M3 fast Jx matches naive");
    CHECK(ey < 1e-12, "M3 fast Jy matches naive");

    const double sdim = p.levels[0].s * p.levels[0].s;
    double R = 0;
    for (double g : g_fast) {
        R = std::max(R, dw_relu(g) / sdim);
    }
    ResidualPack pack;
    evaluate_hierarchy(p, cells, nofix(), &pack);
    const Metrics m = compute_metrics(p, cells, nofix(), pack);
    CHECK_NEAR(R, m.R_prim_fine, 1e-12, "M3 R_prim from fast g0 matches metrics");
    double shard = 0;
    double sbin = 0;
    evaluate_hard_bin_fast(p, cells, nofix(), &shard, &sbin, g_fast);
    const double A = (m.A_mov > 1e-30) ? m.A_mov : 1.0;
    CHECK_NEAR(shard / A, m.S_hard, 1e-12, "M3 fast S_hard matches metrics");
}

static void test_stage2_2d() {
    WindowProblem p;
    build_problem(&p, 2, 0.0, 16.0, 0.0, 16.0, 2.0, 0.70, 0.0);
    const int n = 4;
    std::vector<double> w(n, 1.2);
    std::vector<double> h(n, 1.2);
    std::vector<int> macro(n, 0);
    std::vector<double> xs = {7.00, 7.05, 7.02, 7.08};
    std::vector<double> ys = {7.00, 7.04, 7.07, 7.01};
    std::vector<double> xm = xs;
    std::vector<double> ym = ys;
    AlmResult a1 =
        run_alm_toy(p, &xs, &ys, w, h, macro, nofix(), 4.0, 0, 80, 8, 0.15);
    AlmResult a2 =
        run_alm_toy(p, &xm, &ym, w, h, macro, nofix(), 4.0, 1, 80, 8, 0.15);
    CHECK(a1.R_prim < 8e-2, "2D single-scale ALM reduces R_prim");
    CHECK(a2.R_prim < 8e-2, "2D multi-scale ALM reduces R_prim");
    std::printf("  stage2 2D single R_prim=%.3e iters=%d  multi R_prim=%.3e iters=%d\n",
                a1.R_prim, a1.iters, a2.R_prim, a2.iters);
}

int run_all_density_window_tests() {
    g_fail = 0;
    g_pass = 0;
    test_gpt_sbin_vs_offset();
    test_gpt_boundary_halo();
    test_hard_not_imply_soft();
    test_hierarchy_matches_w61();
    test_hierarchy_2d_matches_w61();
    test_adjoint_matches_forward();
    test_wrong_window_caught();
    test_phr_fd_soft();
    test_act_not_truncated();
    test_csr_matches_apply();
    test_stage2_1d();
    test_stage2_2d();
    test_m3_fast_ops_match_naive();
    std::printf("density_window selftest: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail;
}

#ifndef DW_NO_MAIN
int main() {
    return run_all_density_window_tests() == 0 ? 0 : 1;
}
#endif
