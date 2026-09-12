#include "density_window_cpu.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dreamplace {
namespace density_window {

void window_origin_of(const WindowProblem& p, int lv, int idx, double* ux, double* uy) {
    const ScaleLevel& L = p.levels[lv];
    int ix = 0;
    int iy = 0;
    unflatten(idx, L.nx, L.ny, p.dim, &ix, &iy);
    *ux = window_origin(p.xl, ix, L.delta);
    *uy = (p.dim == 1) ? 0.0 : window_origin(p.yl, iy, L.delta);
}

int admitted_count(const WindowProblem& p, int lv) {
    return count_closed_coarse(p, lv);
}

static void resize_level(const WindowProblem& p, int lv, std::vector<double>* g) {
    g->assign(static_cast<size_t>(p.levels[lv].nwin), 0.0);
}

// Support of B̃ is [u-δ, u+s+δ]; overlap cell [x, x+w]. Finest step = δ.
static void window_support_range(double x, double ww, double lo, double s, double delta,
                                 int nx, int* i0, int* i1) {
    const double a = (x - lo - s - delta) / delta;
    const double b = (x + ww - lo + delta) / delta;
    *i0 = std::max(0, static_cast<int>(std::ceil(a - 1e-12)));
    *i1 = std::min(nx - 1, static_cast<int>(std::floor(b - 1e-12)));
}

void evaluate_finest_soft(const WindowProblem& p, const CellView& cells,
                          const FixView& fix, std::vector<double>* g0) {
    resize_level(p, 0, g0);
    const ScaleLevel& L = p.levels[0];
    for (int i = 0; i < L.nwin; ++i) {
        double ux = 0;
        double uy = 0;
        window_origin_of(p, 0, i, &ux, &uy);
        (*g0)[static_cast<size_t>(i)] = residual_soft(
            p, 0, ux, uy, cells.x, cells.y, cells.w, cells.h, cells.macro, cells.n,
            fix.x, fix.y, fix.w, fix.h, fix.n);
    }
}

void evaluate_finest_hard(const WindowProblem& p, const CellView& cells,
                          const FixView& fix, std::vector<double>* g0) {
    resize_level(p, 0, g0);
    const ScaleLevel& L = p.levels[0];
    for (int i = 0; i < L.nwin; ++i) {
        double ux = 0;
        double uy = 0;
        window_origin_of(p, 0, i, &ux, &uy);
        (*g0)[static_cast<size_t>(i)] = residual_hard(
            p, 0, ux, uy, cells.x, cells.y, cells.w, cells.h, cells.macro, cells.n,
            fix.x, fix.y, fix.w, fix.h, fix.n);
    }
}

void evaluate_finest_soft_fast(const WindowProblem& p, const CellView& cells,
                               const FixView& fix, std::vector<double>* g0) {
    const ScaleLevel& L = p.levels[0];
    g0->assign(static_cast<size_t>(L.nwin), 0.0);
    std::vector<double> cap(static_cast<size_t>(L.nwin), 0.0);
    const double s = L.s;
    const double d = L.delta;
    const double smin = p.s_min;
    const double rt = p.rho_t;
    if (p.dim == 1) {
        for (int i = 0; i < L.nwin; ++i) {
            const double ux = window_origin(p.xl, i, d);
            cap[static_cast<size_t>(i)] =
                soft_overlap_1d(p.xl, p.xh - p.xl, ux, s, d);
        }
        auto scatter1 = [&](double x, double ww, double wt, int into_d) {
            int x0 = 0;
            int x1 = 0;
            window_support_range(x, ww, p.xl, s, d, L.nx, &x0, &x1);
            for (int ix = x0; ix <= x1; ++ix) {
                const double ux = window_origin(p.xl, ix, d);
                const double ov = soft_overlap_1d(x, ww, ux, s, d);
                if (into_d) {
                    (*g0)[static_cast<size_t>(ix)] += wt * ov;
                } else {
                    cap[static_cast<size_t>(ix)] -= ov;
                }
            }
        };
        for (int i = 0; i < fix.n; ++i) {
            scatter1(fix.x[i], fix.w[i], 1.0, 0);
        }
        for (int i = 0; i < cells.n; ++i) {
            const double wt = cell_density_weight(
                cells.w[i], cells.h ? cells.h[i] : 1.0, smin, rt,
                cells.macro ? cells.macro[i] : 0);
            scatter1(cells.x[i], cells.w[i], wt, 1);
        }
        for (int i = 0; i < L.nwin; ++i) {
            (*g0)[static_cast<size_t>(i)] -=
                rt * dw_max(cap[static_cast<size_t>(i)], 0.0);
        }
        return;
    }
    for (int i = 0; i < L.nwin; ++i) {
        double ux = 0;
        double uy = 0;
        window_origin_of(p, 0, i, &ux, &uy);
        cap[static_cast<size_t>(i)] = soft_overlap_2d(
            p.xl, p.xh - p.xl, p.yl, p.yh - p.yl, ux, uy, s, d);
    }
    auto scatter = [&](double x, double y, double ww, double hh, double wt, int into_d) {
        int x0 = 0;
        int x1 = 0;
        int y0 = 0;
        int y1 = 0;
        window_support_range(x, ww, p.xl, s, d, L.nx, &x0, &x1);
        window_support_range(y, hh, p.yl, s, d, L.ny, &y0, &y1);
        for (int ix = x0; ix <= x1; ++ix) {
            const double ux = window_origin(p.xl, ix, d);
            const double Lx = soft_overlap_1d(x, ww, ux, s, d);
            if (Lx == 0.0) {
                continue;
            }
            for (int iy = y0; iy <= y1; ++iy) {
                const double uy = window_origin(p.yl, iy, d);
                const double ov = Lx * soft_overlap_1d(y, hh, uy, s, d);
                const int idx = flat_index(ix, iy, L.nx, L.ny, 2);
                if (into_d) {
                    (*g0)[static_cast<size_t>(idx)] += wt * ov;
                } else {
                    cap[static_cast<size_t>(idx)] -= ov;
                }
            }
        }
    };
    for (int i = 0; i < fix.n; ++i) {
        scatter(fix.x[i], fix.y[i], fix.w[i], fix.h[i], 1.0, 0);
    }
    for (int i = 0; i < cells.n; ++i) {
        const double wt =
            cell_density_weight(cells.w[i], cells.h[i], smin, rt, cells.macro ? cells.macro[i] : 0);
        scatter(cells.x[i], cells.y[i], cells.w[i], cells.h[i], wt, 1);
    }
    for (int i = 0; i < L.nwin; ++i) {
        (*g0)[static_cast<size_t>(i)] -=
            rt * dw_max(cap[static_cast<size_t>(i)], 0.0);
    }
}

void evaluate_hard_bin_fast(const WindowProblem& p, const CellView& cells,
                            const FixView& fix, double* shard_num, double* sbin_num,
                            const std::vector<double>& g0_soft) {
    *shard_num = 0;
    *sbin_num = 0;
    if (p.dim != 2) {
        return;
    }
    const ScaleLevel& L0 = p.levels[0];
    const double s = p.s_min;
    const int stride = static_cast<int>(std::lround(s / L0.delta));
    if (stride <= 0) {
        return;
    }
    const int nbx = (L0.nx + stride - 1) / stride;
    const int nby = (L0.ny + stride - 1) / stride;
    const int nbin = nbx * nby;
    std::vector<double> D(static_cast<size_t>(nbin), 0.0);
    std::vector<double> cap(static_cast<size_t>(nbin), 0.0);
    auto bin_range = [&](double x, double ww, double lo, int nb, int* i0, int* i1) {
        *i0 = std::max(0, static_cast<int>(std::floor((x - lo) / s)));
        *i1 = std::min(nb - 1, static_cast<int>(std::floor((x + ww - lo - 1e-15) / s)));
    };
    auto scatter_h = [&](double x, double y, double ww, double hh, double wt, int into_d) {
        int x0 = 0;
        int x1 = 0;
        int y0 = 0;
        int y1 = 0;
        bin_range(x, ww, p.xl, nbx, &x0, &x1);
        bin_range(y, hh, p.yl, nby, &y0, &y1);
        for (int ix = x0; ix <= x1; ++ix) {
            const double ux = p.xl + static_cast<double>(ix) * s;
            for (int iy = y0; iy <= y1; ++iy) {
                const double uy = p.yl + static_cast<double>(iy) * s;
                const double ov = hard_overlap_2d(x, ww, y, hh, ux, uy, s);
                const int idx = ix * nby + iy;
                if (into_d) {
                    D[static_cast<size_t>(idx)] += wt * ov;
                } else {
                    cap[static_cast<size_t>(idx)] += ov;
                }
            }
        }
    };
    for (int i = 0; i < fix.n; ++i) {
        scatter_h(fix.x[i], fix.y[i], fix.w[i], fix.h[i], 1.0, 0);
    }
    for (int i = 0; i < cells.n; ++i) {
        const double wt = cell_density_weight(cells.w[i], cells.h[i], p.s_min, p.rho_t,
                                              cells.macro ? cells.macro[i] : 0);
        scatter_h(cells.x[i], cells.y[i], cells.w[i], cells.h[i], wt, 1);
    }
    for (int ix = 0; ix < nbx; ++ix) {
        for (int iy = 0; iy < nby; ++iy) {
            const double ux = p.xl + static_cast<double>(ix) * s;
            const double uy = p.yl + static_cast<double>(iy) * s;
            if (!window_inside(ux, s, p.xl, p.xh) || !window_inside(uy, s, p.yl, p.yh)) {
                continue;
            }
            const int b = ix * nby + iy;
            const double capb = dw_max(s * s - cap[static_cast<size_t>(b)], 0.0);
            const double gh = D[static_cast<size_t>(b)] - p.rho_t * capb;
            *shard_num += dw_relu(gh);
            const int fix_ix = ix * stride;
            const int fix_iy = iy * stride;
            if (fix_ix < L0.nx && fix_iy < L0.ny && !g0_soft.empty()) {
                const int idx = flat_index(fix_ix, fix_iy, L0.nx, L0.ny, 2);
                *sbin_num += dw_relu(g0_soft[static_cast<size_t>(idx)]);
            }
        }
    }
}

void evaluate_scale_w61(const WindowProblem& p, int lv, const CellView& cells,
                        const FixView& fix, std::vector<double>* g_all) {
    resize_level(p, lv, g_all);
    const ScaleLevel& L = p.levels[lv];
    for (int i = 0; i < L.nwin; ++i) {
        double ux = 0;
        double uy = 0;
        window_origin_of(p, lv, i, &ux, &uy);
        (*g_all)[static_cast<size_t>(i)] = residual_soft(
            p, lv, ux, uy, cells.x, cells.y, cells.w, cells.h, cells.macro, cells.n,
            fix.x, fix.y, fix.w, fix.h, fix.n);
    }
}

void apply_C(const WindowProblem& p, int fine_lv, const std::vector<double>& g_fine,
             std::vector<double>* g_coarse) {
    const int clv = fine_lv + 1;
    resize_level(p, clv, g_coarse);
    const ScaleLevel& C = p.levels[clv];
    for (int i = 0; i < C.nwin; ++i) {
        int ix = 0;
        int iy = 0;
        unflatten(i, C.nx, C.ny, p.dim, &ix, &iy);
        if (!is_admitted_window(p, clv, ix, iy)) {
            continue;
        }
        HierarchyStencil st;
        bool ok = false;
        if (p.dim == 1) {
            ok = fill_stencil_1d(p, fine_lv, window_origin(p.xl, ix, C.delta), &st);
        } else {
            ok = fill_stencil_2d(p, fine_lv, window_origin(p.xl, ix, C.delta),
                                 window_origin(p.yl, iy, C.delta), &st);
        }
        if (!ok) {
            continue;
        }
        double acc = 0;
        for (int t = 0; t < st.nterm; ++t) {
            acc += st.weight[t] * g_fine[static_cast<size_t>(st.fine_index[t])];
        }
        (*g_coarse)[static_cast<size_t>(i)] = acc;
    }
}

void apply_CT(const WindowProblem& p, int fine_lv, const std::vector<double>& b_coarse,
              std::vector<double>* b_fine_add) {
    const int clv = fine_lv + 1;
    if (static_cast<int>(b_fine_add->size()) != p.levels[fine_lv].nwin) {
        b_fine_add->assign(static_cast<size_t>(p.levels[fine_lv].nwin), 0.0);
    }
    const ScaleLevel& C = p.levels[clv];
    for (int i = 0; i < C.nwin; ++i) {
        int ix = 0;
        int iy = 0;
        unflatten(i, C.nx, C.ny, p.dim, &ix, &iy);
        if (!is_admitted_window(p, clv, ix, iy)) {
            continue;
        }
        HierarchyStencil st;
        bool ok = false;
        if (p.dim == 1) {
            ok = fill_stencil_1d(p, fine_lv, window_origin(p.xl, ix, C.delta), &st);
        } else {
            ok = fill_stencil_2d(p, fine_lv, window_origin(p.xl, ix, C.delta),
                                 window_origin(p.yl, iy, C.delta), &st);
        }
        if (!ok) {
            continue;
        }
        const double bc = b_coarse[static_cast<size_t>(i)];
        for (int t = 0; t < st.nterm; ++t) {
            (*b_fine_add)[static_cast<size_t>(st.fine_index[t])] += st.weight[t] * bc;
        }
    }
}

void pack_C(const WindowProblem& p, int fine_lv, HierarchyCSR* csr) {
    const int clv = fine_lv + 1;
    const ScaleLevel& C = p.levels[clv];
    csr->n_coarse = C.nwin;
    csr->n_fine = p.levels[fine_lv].nwin;
    csr->row_ptr.assign(static_cast<size_t>(C.nwin + 1), 0);
    csr->cols.clear();
    csr->vals.clear();
    for (int i = 0; i < C.nwin; ++i) {
        csr->row_ptr[static_cast<size_t>(i)] = static_cast<int>(csr->cols.size());
        int ix = 0;
        int iy = 0;
        unflatten(i, C.nx, C.ny, p.dim, &ix, &iy);
        if (!is_admitted_window(p, clv, ix, iy)) {
            continue;
        }
        HierarchyStencil st;
        bool ok = false;
        if (p.dim == 1) {
            ok = fill_stencil_1d(p, fine_lv, window_origin(p.xl, ix, C.delta), &st);
        } else {
            ok = fill_stencil_2d(p, fine_lv, window_origin(p.xl, ix, C.delta),
                                 window_origin(p.yl, iy, C.delta), &st);
        }
        if (!ok) {
            continue;
        }
        for (int t = 0; t < st.nterm; ++t) {
            csr->cols.push_back(st.fine_index[t]);
            csr->vals.push_back(st.weight[t]);
        }
    }
    csr->row_ptr[static_cast<size_t>(C.nwin)] = static_cast<int>(csr->cols.size());
}

void apply_C_csr(const HierarchyCSR& csr, const std::vector<double>& g_fine,
                 std::vector<double>* g_coarse) {
    g_coarse->assign(static_cast<size_t>(csr.n_coarse), 0.0);
    for (int i = 0; i < csr.n_coarse; ++i) {
        double acc = 0;
        for (int t = csr.row_ptr[static_cast<size_t>(i)];
             t < csr.row_ptr[static_cast<size_t>(i + 1)]; ++t) {
            acc += csr.vals[static_cast<size_t>(t)] *
                   g_fine[static_cast<size_t>(csr.cols[static_cast<size_t>(t)])];
        }
        (*g_coarse)[static_cast<size_t>(i)] = acc;
    }
}

void apply_CT_csr(const HierarchyCSR& csr, const std::vector<double>& b_coarse,
                  std::vector<double>* b_fine) {
    if (static_cast<int>(b_fine->size()) != csr.n_fine) {
        b_fine->assign(static_cast<size_t>(csr.n_fine), 0.0);
    }
    for (int i = 0; i < csr.n_coarse; ++i) {
        const double bc = b_coarse[static_cast<size_t>(i)];
        for (int t = csr.row_ptr[static_cast<size_t>(i)];
             t < csr.row_ptr[static_cast<size_t>(i + 1)]; ++t) {
            (*b_fine)[static_cast<size_t>(csr.cols[static_cast<size_t>(t)])] +=
                csr.vals[static_cast<size_t>(t)] * bc;
        }
    }
}

void evaluate_hierarchy_from_g0(const WindowProblem& p, const std::vector<double>& g0,
                                ResidualPack* pack) {
    pack->g.assign(static_cast<size_t>(p.nscale), {});
    pack->nwin.assign(static_cast<size_t>(p.nscale), 0);
    pack->g[0] = g0;
    pack->nwin[0] = p.levels[0].nwin;
    for (int j = 0; j + 1 < p.nscale; ++j) {
        apply_C(p, j, pack->g[static_cast<size_t>(j)],
                &pack->g[static_cast<size_t>(j + 1)]);
        pack->nwin[static_cast<size_t>(j + 1)] = admitted_count(p, j + 1);
    }
}

void evaluate_hierarchy(const WindowProblem& p, const CellView& cells,
                        const FixView& fix, ResidualPack* pack) {
    std::vector<double> g0;
    evaluate_finest_soft(p, cells, fix, &g0);
    evaluate_hierarchy_from_g0(p, g0, pack);
}

static bool bin_aligned_finest(const WindowProblem& p, int idx) {
    const ScaleLevel& L = p.levels[0];
    int ix = 0;
    int iy = 0;
    unflatten(idx, L.nx, L.ny, p.dim, &ix, &iy);
    const double bins = p.s_min / L.delta;
    const int stride = static_cast<int>(std::lround(bins));
    if (std::fabs(static_cast<double>(stride) * L.delta - p.s_min) > 1e-9) {
        return false;
    }
    if (p.dim == 1) {
        return (ix % stride) == 0;
    }
    return (ix % stride) == 0 && (iy % stride) == 0;
}

Metrics compute_metrics(const WindowProblem& p, const CellView& cells,
                        const FixView& fix, const ResidualPack& pack) {
    Metrics m;
    m.A_mov = movable_area(p, cells.w, cells.h, cells.n);
    m.n_finest = p.levels[0].nwin;
    const double denomA = (m.A_mov > 1e-30) ? m.A_mov : 1.0;
    double sbin_num = 0;
    double shard_num = 0;
    for (int lv = 0; lv < p.nscale; ++lv) {
        const ScaleLevel& L = p.levels[lv];
        const double sdim =
            (p.dim == 1) ? L.s : (L.s * L.s);
        const std::vector<double>& g = pack.g[static_cast<size_t>(lv)];
        for (int i = 0; i < L.nwin; ++i) {
            int ix = 0;
            int iy = 0;
            unflatten(i, L.nx, L.ny, p.dim, &ix, &iy);
            if (!is_admitted_window(p, lv, ix, iy)) {
                continue;
            }
            ++m.n_admitted;
            const double gp = dw_relu(g[static_cast<size_t>(i)]);
            const double r = gp / sdim;
            m.R_prim = std::max(m.R_prim, r);
            if (lv == 0) {
                m.R_prim_fine = std::max(m.R_prim_fine, r);
                m.S_max = std::max(m.S_max, r);
                if (bin_aligned_finest(p, i)) {
                    sbin_num += gp;
                    double ux = 0;
                    double uy = 0;
                    window_origin_of(p, 0, i, &ux, &uy);
                    const double gh = residual_hard(
                        p, 0, ux, uy, cells.x, cells.y, cells.w, cells.h,
                        cells.macro, cells.n, fix.x, fix.y, fix.w, fix.h, fix.n);
                    shard_num += dw_relu(gh);
                }
            }
        }
    }
    m.S_bin = sbin_num / denomA;
    m.S_hard = shard_num / denomA;
    return m;
}

void accumulate_JT(const WindowProblem& p, const CellView& cells,
                   const std::vector<double>& b0, std::vector<double>* gx,
                   std::vector<double>* gy) {
    gx->assign(static_cast<size_t>(cells.n), 0.0);
    if (p.dim == 2) {
        gy->assign(static_cast<size_t>(cells.n), 0.0);
    } else {
        gy->clear();
    }
    const ScaleLevel& L = p.levels[0];
    const double s = L.s;
    const double d = L.delta;
    const double smin = p.s_min;
    const double rt = p.rho_t;
    for (int i = 0; i < L.nwin; ++i) {
        const double bi = b0[static_cast<size_t>(i)];
        if (bi == 0.0) {
            continue;
        }
        double ux = 0;
        double uy = 0;
        window_origin_of(p, 0, i, &ux, &uy);
        for (int c = 0; c < cells.n; ++c) {
            const double ww = cells.w[c];
            const double hh = (cells.h && p.dim == 2) ? cells.h[c] : 1.0;
            const double wt = cell_density_weight(ww, hh, smin, rt,
                                                  cells.macro ? cells.macro[c] : 0);
            if (p.dim == 1) {
                (*gx)[static_cast<size_t>(c)] +=
                    bi * wt * d_soft_overlap_dx(cells.x[c], ww, ux, s, d);
            } else {
                const double Lx = soft_overlap_1d(cells.x[c], ww, ux, s, d);
                const double Ly = soft_overlap_1d(cells.y[c], hh, uy, s, d);
                const double dLx = d_soft_overlap_dx(cells.x[c], ww, ux, s, d);
                const double dLy = d_soft_overlap_dx(cells.y[c], hh, uy, s, d);
                (*gx)[static_cast<size_t>(c)] += bi * wt * dLx * Ly;
                (*gy)[static_cast<size_t>(c)] += bi * wt * Lx * dLy;
            }
        }
    }
}

void accumulate_JT_finest_gather(const WindowProblem& p, const CellView& cells,
                                 const std::vector<double>& b0, std::vector<double>* gx,
                                 std::vector<double>* gy) {
    gx->assign(static_cast<size_t>(cells.n), 0.0);
    if (p.dim == 2) {
        gy->assign(static_cast<size_t>(cells.n), 0.0);
    } else {
        gy->clear();
    }
    const ScaleLevel& L = p.levels[0];
    if (static_cast<int>(b0.size()) < L.nwin) {
        return;
    }
    const double s = L.s;
    const double d = L.delta;
    const double smin = p.s_min;
    const double rt = p.rho_t;
    for (int c = 0; c < cells.n; ++c) {
        const double ww = cells.w[c];
        const double hh = (cells.h && p.dim == 2) ? cells.h[c] : 1.0;
        const double wt = cell_density_weight(ww, hh, smin, rt,
                                              cells.macro ? cells.macro[c] : 0);
        if (p.dim == 1) {
            int x0 = 0;
            int x1 = 0;
            window_support_range(cells.x[c], ww, p.xl, s, d, L.nx, &x0, &x1);
            double accx = 0;
            for (int ix = x0; ix <= x1; ++ix) {
                const double bi = b0[static_cast<size_t>(ix)];
                if (bi == 0.0) {
                    continue;
                }
                const double ux = window_origin(p.xl, ix, d);
                accx += bi * wt * d_soft_overlap_dx(cells.x[c], ww, ux, s, d);
            }
            (*gx)[static_cast<size_t>(c)] = accx;
            continue;
        }
        int x0 = 0;
        int x1 = 0;
        int y0 = 0;
        int y1 = 0;
        window_support_range(cells.x[c], ww, p.xl, s, d, L.nx, &x0, &x1);
        window_support_range(cells.y[c], hh, p.yl, s, d, L.ny, &y0, &y1);
        double accx = 0;
        double accy = 0;
        for (int ix = x0; ix <= x1; ++ix) {
            const double ux = window_origin(p.xl, ix, d);
            const double Lx = soft_overlap_1d(cells.x[c], ww, ux, s, d);
            const double dLx = d_soft_overlap_dx(cells.x[c], ww, ux, s, d);
            for (int iy = y0; iy <= y1; ++iy) {
                const int idx = flat_index(ix, iy, L.nx, L.ny, 2);
                const double bi = b0[static_cast<size_t>(idx)];
                if (bi == 0.0) {
                    continue;
                }
                const double uy = window_origin(p.yl, iy, d);
                const double Ly = soft_overlap_1d(cells.y[c], hh, uy, s, d);
                const double dLy = d_soft_overlap_dx(cells.y[c], hh, uy, s, d);
                accx += bi * wt * dLx * Ly;
                accy += bi * wt * Lx * dLy;
            }
        }
        (*gx)[static_cast<size_t>(c)] = accx;
        (*gy)[static_cast<size_t>(c)] = accy;
    }
}

void phr_value_and_grad(const WindowProblem& p, const CellView& cells,
                        const FixView& fix, const std::vector<std::vector<double>>& nu,
                        double sigma0, GradPack* out, ResidualPack* pack_out) {
    ResidualPack pack;
    evaluate_hierarchy(p, cells, fix, &pack);
    std::vector<std::vector<double>> q(static_cast<size_t>(p.nscale));
    out->phr = 0;
    for (int j = 0; j < p.nscale; ++j) {
        const double sigma = sigma_of_level(p, j, sigma0);
        const double wmu = measure_weight<double>(p, j);
        const ScaleLevel& L = p.levels[j];
        q[static_cast<size_t>(j)].assign(static_cast<size_t>(L.nwin), 0.0);
        const std::vector<double>& gj = pack.g[static_cast<size_t>(j)];
        const std::vector<double>* nuj = nullptr;
        std::vector<double> nu_zero;
        if (j < static_cast<int>(nu.size()) &&
            static_cast<int>(nu[static_cast<size_t>(j)].size()) == L.nwin) {
            nuj = &nu[static_cast<size_t>(j)];
        } else {
            nu_zero.assign(static_cast<size_t>(L.nwin), 0.0);
            nuj = &nu_zero;
        }
        for (int i = 0; i < L.nwin; ++i) {
            int ix = 0;
            int iy = 0;
            unflatten(i, L.nx, L.ny, p.dim, &ix, &iy);
            if (!is_admitted_window(p, j, ix, iy)) {
                continue;
            }
            const double nu_i = (*nuj)[static_cast<size_t>(i)];
            const double act = dw_relu(nu_i + sigma * gj[static_cast<size_t>(i)]);
            q[static_cast<size_t>(j)][static_cast<size_t>(i)] = wmu * act;
            out->phr += wmu * (act * act - nu_i * nu_i) / (2.0 * sigma);
        }
    }
    std::vector<double> b(static_cast<size_t>(p.levels[p.nscale - 1].nwin), 0.0);
    b = q[static_cast<size_t>(p.nscale - 1)];
    for (int j = p.nscale - 2; j >= 0; --j) {
        std::vector<double> b_fine = q[static_cast<size_t>(j)];
        apply_CT(p, j, b, &b_fine);
        b.swap(b_fine);
    }
    accumulate_JT(p, cells, b, &out->gx, &out->gy);
    if (pack_out) {
        *pack_out = pack;
    }
}

void act_true_max_per_cell(const WindowProblem& p, const CellView& cells,
                           const ResidualPack& pack,
                           const std::vector<std::vector<double>>& nu, double sigma0,
                           std::vector<double>* act_max) {
    act_max->assign(static_cast<size_t>(cells.n), 0.0);
    for (int j = 0; j < p.nscale; ++j) {
        const double sigma = sigma_of_level(p, j, sigma0);
        const ScaleLevel& L = p.levels[j];
        const std::vector<double>& gj = pack.g[static_cast<size_t>(j)];
        const std::vector<double>* nuj = nullptr;
        std::vector<double> nu_zero;
        if (j < static_cast<int>(nu.size()) &&
            static_cast<int>(nu[static_cast<size_t>(j)].size()) == L.nwin) {
            nuj = &nu[static_cast<size_t>(j)];
        } else {
            nu_zero.assign(static_cast<size_t>(L.nwin), 0.0);
            nuj = &nu_zero;
        }
        for (int i = 0; i < L.nwin; ++i) {
            int ix = 0;
            int iy = 0;
            unflatten(i, L.nx, L.ny, p.dim, &ix, &iy);
            if (!is_admitted_window(p, j, ix, iy)) {
                continue;
            }
            const double act = dw_relu((*nuj)[static_cast<size_t>(i)] +
                                       sigma * gj[static_cast<size_t>(i)]);
            if (act <= 0) {
                continue;
            }
            double ux = 0;
            double uy = 0;
            window_origin_of(p, j, i, &ux, &uy);
            for (int c = 0; c < cells.n; ++c) {
                double ov = 0;
                if (p.dim == 1) {
                    ov = soft_overlap_1d(cells.x[c], cells.w[c], ux, L.s, L.delta);
                } else {
                    ov = soft_overlap_2d(cells.x[c], cells.w[c], cells.y[c], cells.h[c],
                                         ux, uy, L.s, L.delta);
                }
                if (ov > 1e-14) {
                    (*act_max)[static_cast<size_t>(c)] =
                        std::max((*act_max)[static_cast<size_t>(c)], act);
                }
            }
        }
    }
}

static double toy_wl(const WindowProblem& p, const std::vector<double>& x,
                     const std::vector<double>& y, const std::vector<double>& w,
                     const std::vector<double>& h, double tx, double ty) {
    double wl = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double cx = x[i] + 0.5 * w[i];
        wl += (cx - tx) * (cx - tx);
        if (p.dim == 2) {
            const double cy = y[i] + 0.5 * h[i];
            wl += (cy - ty) * (cy - ty);
        }
    }
    return 0.5 * wl;
}

static void project_box(const WindowProblem& p, std::vector<double>* x,
                        std::vector<double>* y, const std::vector<double>& w,
                        const std::vector<double>& h) {
    for (size_t i = 0; i < x->size(); ++i) {
        const double xmax = p.xh - w[i];
        (*x)[i] = std::min(std::max((*x)[i], p.xl), xmax);
        if (p.dim == 2) {
            const double ymax = p.yh - h[i];
            (*y)[i] = std::min(std::max((*y)[i], p.yl), ymax);
        }
    }
}

AlmResult run_alm_toy(const WindowProblem& p_in, std::vector<double>* x,
                      std::vector<double>* y, const std::vector<double>& w,
                      const std::vector<double>& h, const std::vector<int>& macro,
                      const FixView& fix, double sigma0, int multi_scale,
                      int max_outer, int inner_steps, double step0) {
    WindowProblem p = p_in;
    if (!multi_scale && p.nscale > 1) {
        p.nscale = 1;
    }
    CellView cells;
    cells.x = x->data();
    cells.y = (p.dim == 2 && y && !y->empty()) ? y->data() : nullptr;
    cells.w = w.data();
    cells.h = h.empty() ? nullptr : h.data();
    cells.macro = macro.empty() ? nullptr : macro.data();
    cells.n = static_cast<int>(x->size());

    std::vector<std::vector<double>> nu(static_cast<size_t>(p.nscale));
    for (int j = 0; j < p.nscale; ++j) {
        nu[static_cast<size_t>(j)].assign(static_cast<size_t>(p.levels[j].nwin), 0.0);
    }
    const double tx = 0.5 * (p.xl + p.xh);
    const double ty = 0.5 * (p.yl + p.yh);
    const double wl_w = 0.05;
    AlmResult r;
    r.mode = multi_scale ? "multi" : "single";
    for (int outer = 0; outer < max_outer; ++outer) {
        ResidualPack pack;
        evaluate_hierarchy(p, cells, fix, &pack);
        Metrics met = compute_metrics(p, cells, fix, pack);
        r.R_prim = met.R_prim;
        r.iters = outer;
        if (met.R_prim <= 1e-10) {
            r.stopped = 1;
            GradPack gtmp;
            phr_value_and_grad(p, cells, fix, nu, sigma0, &gtmp, nullptr);
            r.phr = gtmp.phr;
            r.wl = toy_wl(p, *x, y ? *y : std::vector<double>(), w, h, tx, ty);
            return r;
        }
        for (int inner = 0; inner < inner_steps; ++inner) {
            GradPack gp;
            ResidualPack pk;
            phr_value_and_grad(p, cells, fix, nu, sigma0, &gp, &pk);
            std::vector<double> actmax;
            act_true_max_per_cell(p, cells, pk, nu, sigma0, &actmax);
            for (int c = 0; c < cells.n; ++c) {
                const double cx = (*x)[static_cast<size_t>(c)] + 0.5 * w[static_cast<size_t>(c)];
                double gx = wl_w * (cx - tx) + gp.gx[static_cast<size_t>(c)];
                const double P = 1.0 + std::max(actmax[static_cast<size_t>(c)], 1e-6);
                (*x)[static_cast<size_t>(c)] -= step0 * gx / P;
                if (p.dim == 2) {
                    const double cy =
                        (*y)[static_cast<size_t>(c)] + 0.5 * h[static_cast<size_t>(c)];
                    double gy = wl_w * (cy - ty) + gp.gy[static_cast<size_t>(c)];
                    (*y)[static_cast<size_t>(c)] -= step0 * gy / P;
                }
            }
            project_box(p, x, y, w, h);
        }
        ResidualPack pack2;
        evaluate_hierarchy(p, cells, fix, &pack2);
        for (int j = 0; j < p.nscale; ++j) {
            const double sigma = sigma_of_level(p, j, sigma0);
            const double nu_max = 1e6 * (p.levels[j].s / p.s_min) * (p.levels[j].s / p.s_min);
            for (int i = 0; i < p.levels[j].nwin; ++i) {
                int ix = 0;
                int iy = 0;
                unflatten(i, p.levels[j].nx, p.levels[j].ny, p.dim, &ix, &iy);
                if (!is_admitted_window(p, j, ix, iy)) {
                    nu[static_cast<size_t>(j)][static_cast<size_t>(i)] = 0;
                    continue;
                }
                double v = nu[static_cast<size_t>(j)][static_cast<size_t>(i)] +
                           sigma * pack2.g[static_cast<size_t>(j)][static_cast<size_t>(i)];
                v = dw_relu(v);
                nu[static_cast<size_t>(j)][static_cast<size_t>(i)] = std::min(v, nu_max);
            }
        }
    }
    ResidualPack last;
    evaluate_hierarchy(p, cells, fix, &last);
    r.R_prim = compute_metrics(p, cells, fix, last).R_prim;
    r.iters = max_outer;
    r.wl = toy_wl(p, *x, y ? *y : std::vector<double>(), w, h, tx, ty);
    return r;
}

}  // namespace density_window
}  // namespace dreamplace
