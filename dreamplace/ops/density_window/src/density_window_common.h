#pragma once
// Route-A density-window math. Host/device shared.
// Soft window = 1_W ⋆ tri_δ (half-width δ). Finest g̃_0 is the only primal spec.
// Coarse residuals are nonnegative combinations of existing fine windows (no halo).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef __CUDACC__
#define DW_HD __host__ __device__ inline
#else
#define DW_HD inline
#endif

namespace dreamplace {
namespace density_window {

enum { kMaxScales = 12, kMaxStencil = 36 };

template <typename T>
DW_HD T dw_max(T a, T b) {
    return a > b ? a : b;
}
template <typename T>
DW_HD T dw_min(T a, T b) {
    return a < b ? a : b;
}
template <typename T>
DW_HD T dw_abs(T a) {
    return a >= T(0) ? a : -a;
}
template <typename T>
DW_HD T dw_relu(T a) {
    return a > T(0) ? a : T(0);
}

// Triangle of half-width delta, integral 1: tri(t) = (1-|t|/δ)_+ / δ
template <typename T>
DW_HD T triangle_kernel(T t, T delta) {
    T a = dw_abs(t);
    if (a >= delta) {
        return T(0);
    }
    return (T(1) - a / delta) / delta;
}

// CDF I(x) = ∫_{-∞}^x tri
template <typename T>
DW_HD T triangle_cdf(T x, T delta) {
    if (x <= -delta) {
        return T(0);
    }
    if (x >= delta) {
        return T(1);
    }
    T d2 = delta * delta;
    if (x <= T(0)) {
        T z = x + delta;
        return (z * z) / (T(2) * d2);
    }
    T z = delta - x;
    return T(1) - (z * z) / (T(2) * d2);
}

// J(x) = ∫_{-∞}^x I
template <typename T>
DW_HD T triangle_int_cdf(T x, T delta) {
    if (x <= -delta) {
        return T(0);
    }
    T d2 = delta * delta;
    if (x <= T(0)) {
        T z = x + delta;
        return (z * z * z) / (T(6) * d2);
    }
    if (x <= delta) {
        T z = delta - x;
        return x + (z * z * z) / (T(6) * d2);
    }
    return x;
}

// T_{s,δ}(t) = (1_{[0,s]} ⋆ tri_δ)(t)
template <typename T>
DW_HD T soft_window_T(T t, T s, T delta) {
    return triangle_cdf(t, delta) - triangle_cdf(t - s, delta);
}

// 𝒯(t) = ∫_{-∞}^t T_{s,δ}
template <typename T>
DW_HD T soft_window_Tcal(T t, T s, T delta) {
    return triangle_int_cdf(t, delta) - triangle_int_cdf(t - s, delta);
}

// W6.1 1D rectangle–soft-window overlap of [x, x+w] with window [u, u+s]
template <typename T>
DW_HD T soft_overlap_1d(T x, T w, T u, T s, T delta) {
    return soft_window_Tcal(x + w - u, s, delta) - soft_window_Tcal(x - u, s, delta);
}

template <typename T>
DW_HD T d_soft_overlap_dx(T x, T w, T u, T s, T delta) {
    return soft_window_T(x + w - u, s, delta) - soft_window_T(x - u, s, delta);
}

template <typename T>
DW_HD T hard_overlap_1d(T x, T w, T u, T s) {
    T lo = dw_max(x, u);
    T hi = dw_min(x + w, u + s);
    return dw_relu(hi - lo);
}

template <typename T>
DW_HD T soft_overlap_2d(T x, T w, T y, T h, T ux, T uy, T s, T delta) {
    return soft_overlap_1d(x, w, ux, s, delta) * soft_overlap_1d(y, h, uy, s, delta);
}

template <typename T>
DW_HD T hard_overlap_2d(T x, T w, T y, T h, T ux, T uy, T s) {
    return hard_overlap_1d(x, w, ux, s) * hard_overlap_1d(y, h, uy, s);
}

// Two-scale tent weights: tri_{2d} = 1/4 tri_d(·+d) + 1/2 tri_d + 1/4 tri_d(·-d)
template <typename T>
DW_HD T tent_weight_1d(int m) {
    if (m == 0) {
        return T(0.5);
    }
    return T(0.25);
}

struct ScaleLevel {
    double s = 0;
    double delta = 0;
    int nx = 0;
    int ny = 0;
    int nwin = 0;
    int dim = 1;
};

struct HierarchyStencil {
    int nterm = 0;
    int fine_index[kMaxStencil];
    double weight[kMaxStencil];
};

struct WindowProblem {
    int dim = 1;  // 1 or 2
    double xl = 0;
    double xh = 0;
    double yl = 0;
    double yh = 0;
    double s_min = 1;
    double delta0 = 0.25;
    double rho_t = 1;
    double alpha = 0;
    int nscale = 0;
    ScaleLevel levels[kMaxScales];
};

inline int window_count_axis(double lo, double hi, double s, double step) {
    if (s <= 0 || step <= 0 || hi - lo < s) {
        return 0;
    }
    double span = hi - lo - s;
    return static_cast<int>(std::floor(span / step + 1e-12)) + 1;
}

DW_HD double window_origin(double lo, int k, double step) {
    return lo + static_cast<double>(k) * step;
}

inline bool window_inside(double u, double s, double lo, double hi, double eps = 1e-12) {
    return (u + eps >= lo) && (u + s <= hi + eps);
}

DW_HD int flat_index(int ix, int iy, int nx, int ny, int dim) {
    if (dim == 1) {
        return ix;
    }
    return ix * ny + iy;
}

DW_HD void unflatten(int idx, int nx, int ny, int dim, int* ix, int* iy) {
    if (dim == 1) {
        *ix = idx;
        *iy = 0;
        return;
    }
    *ix = idx / ny;
    *iy = idx % ny;
    (void)nx;
}

inline void build_problem(WindowProblem* p, int dim, double xl, double xh, double yl,
                          double yh, double s_min, double rho_t, double alpha) {
    p->dim = dim;
    p->xl = xl;
    p->xh = xh;
    p->yl = yl;
    p->yh = yh;
    p->s_min = s_min;
    p->delta0 = s_min * 0.25;
    p->rho_t = rho_t;
    p->alpha = alpha;
    p->nscale = 0;
    double L = (dim == 1) ? (xh - xl) : std::min(xh - xl, yh - yl);
    // Finest s_min is always kept if it tiles inside Omega. Coarser scales
    // stop at the production cap s <= L/4 (whole-chip windows have no force).
    double s = s_min;
    while (p->nscale < kMaxScales) {
        if (p->nscale > 0 && s > L * 0.25 + 1e-12) {
            break;
        }
        ScaleLevel lv;
        lv.s = s;
        lv.delta = std::max(p->delta0, s * 0.25);
        lv.dim = dim;
        lv.nx = window_count_axis(xl, xh, s, lv.delta);
        lv.ny = (dim == 1) ? 1 : window_count_axis(yl, yh, s, lv.delta);
        lv.nwin = lv.nx * lv.ny;
        if (lv.nwin <= 0) {
            break;
        }
        p->levels[p->nscale++] = lv;
        s *= 2.0;
    }
}

// Does this coarse window's two-scale stencil land entirely on existing fine windows?
inline bool lookup_window_index(const ScaleLevel& f, double lo, double u, int naxis,
                                int* idx) {
    if (f.delta <= 0) {
        return false;
    }
    int k = static_cast<int>(std::lround((u - lo) / f.delta));
    if (k < 0 || k >= naxis) {
        return false;
    }
    if (std::fabs(window_origin(lo, k, f.delta) - u) > 1e-9) {
        return false;
    }
    *idx = k;
    return true;
}

inline bool is_admitted_window(const WindowProblem& p, int lv, int ix, int iy);

inline bool coarse_stencil_closed_1d(const WindowProblem& p, int fine_lv, double u_coarse) {
    const ScaleLevel& f = p.levels[fine_lv];
    const double s = f.s;
    const double d = f.delta;
    for (int k = 0; k < 2; ++k) {
        for (int m = -1; m <= 1; ++m) {
            double uf = u_coarse + static_cast<double>(k) * s + static_cast<double>(m) * d;
            if (!window_inside(uf, s, p.xl, p.xh)) {
                return false;
            }
            int ix = 0;
            if (!lookup_window_index(f, p.xl, uf, f.nx, &ix)) {
                return false;
            }
            if (!is_admitted_window(p, fine_lv, ix, 0)) {
                return false;
            }
        }
    }
    return true;
}

inline bool coarse_stencil_closed_2d(const WindowProblem& p, int fine_lv, double ux,
                                     double uy) {
    const ScaleLevel& f = p.levels[fine_lv];
    const double s = f.s;
    const double d = f.delta;
    for (int kx = 0; kx < 2; ++kx) {
        for (int ky = 0; ky < 2; ++ky) {
            for (int mx = -1; mx <= 1; ++mx) {
                for (int my = -1; my <= 1; ++my) {
                    double ufx = ux + static_cast<double>(kx) * s +
                                 static_cast<double>(mx) * d;
                    double ufy = uy + static_cast<double>(ky) * s +
                                 static_cast<double>(my) * d;
                    if (!window_inside(ufx, s, p.xl, p.xh) ||
                        !window_inside(ufy, s, p.yl, p.yh)) {
                        return false;
                    }
                    int ix = 0;
                    int iy = 0;
                    if (!lookup_window_index(f, p.xl, ufx, f.nx, &ix) ||
                        !lookup_window_index(f, p.yl, ufy, f.ny, &iy)) {
                        return false;
                    }
                    if (!is_admitted_window(p, fine_lv, ix, iy)) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}

inline bool is_admitted_window(const WindowProblem& p, int lv, int ix, int iy) {
    if (lv < 0 || lv >= p.nscale) {
        return false;
    }
    const ScaleLevel& L = p.levels[lv];
    if (ix < 0 || ix >= L.nx || iy < 0 || iy >= L.ny) {
        return false;
    }
    if (lv == 0) {
        return true;
    }
    if (p.dim == 1) {
        return coarse_stencil_closed_1d(p, lv - 1, window_origin(p.xl, ix, L.delta));
    }
    return coarse_stencil_closed_2d(p, lv - 1, window_origin(p.xl, ix, L.delta),
                                   window_origin(p.yl, iy, L.delta));
}

inline int count_closed_coarse(const WindowProblem& p, int coarse_lv) {
    if (coarse_lv <= 0) {
        return p.levels[0].nwin;
    }
    const ScaleLevel& c = p.levels[coarse_lv];
    int n = 0;
    if (p.dim == 1) {
        for (int ix = 0; ix < c.nx; ++ix) {
            if (is_admitted_window(p, coarse_lv, ix, 0)) {
                ++n;
            }
        }
    } else {
        for (int ix = 0; ix < c.nx; ++ix) {
            for (int iy = 0; iy < c.ny; ++iy) {
                if (is_admitted_window(p, coarse_lv, ix, iy)) {
                    ++n;
                }
            }
        }
    }
    return n;
}

inline bool fill_stencil_1d(const WindowProblem& p, int fine_lv, double u_coarse,
                            HierarchyStencil* st) {
    const ScaleLevel& f = p.levels[fine_lv];
    st->nterm = 0;
    const double s = f.s;
    const double d = f.delta;
    for (int k = 0; k < 2; ++k) {
        for (int m = -1; m <= 1; ++m) {
            double uf = u_coarse + static_cast<double>(k) * s + static_cast<double>(m) * d;
            if (!window_inside(uf, s, p.xl, p.xh)) {
                st->nterm = 0;
                return false;
            }
            int ix = 0;
            if (!lookup_window_index(f, p.xl, uf, f.nx, &ix) ||
                !is_admitted_window(p, fine_lv, ix, 0)) {
                st->nterm = 0;
                return false;
            }
            st->fine_index[st->nterm] = ix;
            st->weight[st->nterm] = tent_weight_1d<double>(m);
            ++st->nterm;
        }
    }
    return st->nterm == 6;
}

inline bool fill_stencil_2d(const WindowProblem& p, int fine_lv, double ux, double uy,
                            HierarchyStencil* st) {
    const ScaleLevel& f = p.levels[fine_lv];
    st->nterm = 0;
    const double s = f.s;
    const double d = f.delta;
    for (int kx = 0; kx < 2; ++kx) {
        for (int ky = 0; ky < 2; ++ky) {
            for (int mx = -1; mx <= 1; ++mx) {
                for (int my = -1; my <= 1; ++my) {
                    double ufx = ux + static_cast<double>(kx) * s +
                                 static_cast<double>(mx) * d;
                    double ufy = uy + static_cast<double>(ky) * s +
                                 static_cast<double>(my) * d;
                    if (!window_inside(ufx, s, p.xl, p.xh) ||
                        !window_inside(ufy, s, p.yl, p.yh)) {
                        st->nterm = 0;
                        return false;
                    }
                    int ix = 0;
                    int iy = 0;
                    if (!lookup_window_index(f, p.xl, ufx, f.nx, &ix) ||
                        !lookup_window_index(f, p.yl, ufy, f.ny, &iy) ||
                        !is_admitted_window(p, fine_lv, ix, iy)) {
                        st->nterm = 0;
                        return false;
                    }
                    st->fine_index[st->nterm] = flat_index(ix, iy, f.nx, f.ny, 2);
                    st->weight[st->nterm] =
                        tent_weight_1d<double>(mx) * tent_weight_1d<double>(my);
                    ++st->nterm;
                }
            }
        }
    }
    return st->nterm == 36;
}

// Map closed coarse window local index -> grid (ix,iy). Returns false if out of family.
inline bool closed_coarse_kth(const WindowProblem& p, int coarse_lv, int kth, int* ix,
                              int* iy) {
    const ScaleLevel& c = p.levels[coarse_lv];
    int seen = 0;
    if (p.dim == 1) {
        for (int i = 0; i < c.nx; ++i) {
            double u = window_origin(p.xl, i, c.delta);
            if (is_admitted_window(p, coarse_lv, i, 0)) {
                if (seen == kth) {
                    *ix = i;
                    *iy = 0;
                    return true;
                }
                ++seen;
            }
        }
    } else {
        for (int i = 0; i < c.nx; ++i) {
            for (int j = 0; j < c.ny; ++j) {
                double ux = window_origin(p.xl, i, c.delta);
                double uy = window_origin(p.yl, j, c.delta);
                if (is_admitted_window(p, coarse_lv, i, j)) {
                    if (seen == kth) {
                        *ix = i;
                        *iy = j;
                        return true;
                    }
                    ++seen;
                }
            }
        }
    }
    return false;
}

template <typename T>
DW_HD T cell_density_weight(T w, T h, T s_min, T rho_t, int is_movable_macro) {
    if (is_movable_macro) {
        return rho_t;
    }
    if (w + T(1e-15) >= s_min && h + T(1e-15) >= s_min) {
        return rho_t;
    }
    return T(1);
}

// Same-kernel free-space capacity: ∫(1-ρ_F) B̃. Domain exterior is NOT added as a
// finest primal window; it only reduces cap of already-admitted windows.
template <typename T>
DW_HD T soft_cap_window(const WindowProblem& p, int lv, T ux, T uy,
                         const T* fix_x, const T* fix_y, const T* fix_w,
                         const T* fix_h, int nfix) {
    const ScaleLevel& L = p.levels[lv];
    T cap;
    if (p.dim == 1) {
        cap = soft_overlap_1d<T>(static_cast<T>(p.xl), static_cast<T>(p.xh - p.xl), ux,
                                 static_cast<T>(L.s), static_cast<T>(L.delta));
        for (int i = 0; i < nfix; ++i) {
            cap -= soft_overlap_1d(fix_x[i], fix_w[i], ux, static_cast<T>(L.s),
                                   static_cast<T>(L.delta));
        }
    } else {
        cap = soft_overlap_2d<T>(static_cast<T>(p.xl), static_cast<T>(p.xh - p.xl),
                                 static_cast<T>(p.yl), static_cast<T>(p.yh - p.yl), ux, uy,
                                 static_cast<T>(L.s), static_cast<T>(L.delta));
        for (int i = 0; i < nfix; ++i) {
            cap -= soft_overlap_2d(fix_x[i], fix_w[i], fix_y[i], fix_h[i], ux, uy,
                                   static_cast<T>(L.s), static_cast<T>(L.delta));
        }
    }
    return dw_max(cap, T(0));
}

template <typename T>
DW_HD T hard_cap_window(const WindowProblem& p, int lv, T ux, T uy,
                         const T* fix_x, const T* fix_y, const T* fix_w,
                         const T* fix_h, int nfix) {
    const ScaleLevel& L = p.levels[lv];
    T cap = (p.dim == 1) ? static_cast<T>(L.s) : static_cast<T>(L.s * L.s);
    if (p.dim == 1) {
        for (int i = 0; i < nfix; ++i) {
            cap -= hard_overlap_1d(fix_x[i], fix_w[i], ux, static_cast<T>(L.s));
        }
    } else {
        for (int i = 0; i < nfix; ++i) {
            cap -= hard_overlap_2d(fix_x[i], fix_w[i], fix_y[i], fix_h[i], ux, uy,
                                   static_cast<T>(L.s));
        }
    }
    return dw_max(cap, T(0));
}

template <typename T>
DW_HD T soft_mass_window(const WindowProblem& p, int lv, T ux, T uy, const T* x,
                          const T* y, const T* w, const T* h, const int* macro,
                          int ncell) {
    const ScaleLevel& L = p.levels[lv];
    T D = T(0);
    T s = static_cast<T>(L.s);
    T d = static_cast<T>(L.delta);
    T smin = static_cast<T>(p.s_min);
    T rt = static_cast<T>(p.rho_t);
    if (p.dim == 1) {
        for (int i = 0; i < ncell; ++i) {
            T wt = cell_density_weight(w[i], (h ? h[i] : T(1)), smin, rt,
                                       macro ? macro[i] : 0);
            D += wt * soft_overlap_1d(x[i], w[i], ux, s, d);
        }
    } else {
        for (int i = 0; i < ncell; ++i) {
            T wt = cell_density_weight(w[i], h[i], smin, rt, macro ? macro[i] : 0);
            D += wt * soft_overlap_2d(x[i], w[i], y[i], h[i], ux, uy, s, d);
        }
    }
    return D;
}

template <typename T>
DW_HD T hard_mass_window(const WindowProblem& p, int lv, T ux, T uy, const T* x,
                          const T* y, const T* w, const T* h, const int* macro,
                          int ncell) {
    const ScaleLevel& L = p.levels[lv];
    T D = T(0);
    T s = static_cast<T>(L.s);
    T smin = static_cast<T>(p.s_min);
    T rt = static_cast<T>(p.rho_t);
    if (p.dim == 1) {
        for (int i = 0; i < ncell; ++i) {
            T wt = cell_density_weight(w[i], (h ? h[i] : T(1)), smin, rt,
                                       macro ? macro[i] : 0);
            D += wt * hard_overlap_1d(x[i], w[i], ux, s);
        }
    } else {
        for (int i = 0; i < ncell; ++i) {
            T wt = cell_density_weight(w[i], h[i], smin, rt, macro ? macro[i] : 0);
            D += wt * hard_overlap_2d(x[i], w[i], y[i], h[i], ux, uy, s);
        }
    }
    return D;
}

template <typename T>
DW_HD T residual_soft(const WindowProblem& p, int lv, T ux, T uy, const T* x,
                       const T* y, const T* w, const T* h, const int* macro,
                       int ncell, const T* fx, const T* fy, const T* fw,
                       const T* fh, int nfix) {
    T D = soft_mass_window(p, lv, ux, uy, x, y, w, h, macro, ncell);
    T cap = soft_cap_window(p, lv, ux, uy, fx, fy, fw, fh, nfix);
    return D - static_cast<T>(p.rho_t) * cap;
}

template <typename T>
DW_HD T residual_hard(const WindowProblem& p, int lv, T ux, T uy, const T* x,
                       const T* y, const T* w, const T* h, const int* macro,
                       int ncell, const T* fx, const T* fy, const T* fw,
                       const T* fh, int nfix) {
    T D = hard_mass_window(p, lv, ux, uy, x, y, w, h, macro, ncell);
    T cap = hard_cap_window(p, lv, ux, uy, fx, fy, fw, fh, nfix);
    return D - static_cast<T>(p.rho_t) * cap;
}

template <typename T>
inline T measure_weight(const WindowProblem& p, int lv) {
    const ScaleLevel& L = p.levels[lv];
    T ratio = static_cast<T>(L.delta / L.s);
    return (p.dim == 1) ? ratio : ratio * ratio;
}

template <typename T>
inline T sigma_of_level(const WindowProblem& p, int lv, T sigma0) {
    T scale = static_cast<T>(p.s_min / p.levels[lv].s);
    return sigma0 * std::pow(scale, static_cast<T>(p.alpha));
}

struct Metrics {
    double R_prim = 0;     // max_{all admitted windows} [g]_+ / s^dim
    double R_prim_fine = 0;
    double S_bin = 0;      // bin-aligned finest soft violation / A_mov
    double S_hard = 0;     // bin-aligned hard violation / A_mov
    double S_max = 0;      // max finest [g]_+ / s_min^dim
    double A_mov = 0;
    int n_finest = 0;
    int n_admitted = 0;
};

template <typename T>
inline T movable_area(const WindowProblem& p, const T* w, const T* h, int ncell) {
    T A = T(0);
    if (p.dim == 1) {
        for (int i = 0; i < ncell; ++i) {
            A += w[i];
        }
    } else {
        for (int i = 0; i < ncell; ++i) {
            A += w[i] * h[i];
        }
    }
    return A;
}

}  // namespace density_window
}  // namespace dreamplace
