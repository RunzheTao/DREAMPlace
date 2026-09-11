/**
 * PyTorch / pybind glue. All residual, hierarchy, and gradient math stays in C++/CUDA.
 */
#include "density_window_cpu.h"

#ifdef DW_ENABLE_CUDA
#include "density_window_cuda.h"
#endif

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>

namespace py = pybind11;
using namespace dreamplace::density_window;

static WindowProblem make_problem(int dim, double xl, double xh, double yl, double yh,
                                  double s_min, double rho_t, double alpha) {
    WindowProblem p;
    build_problem(&p, dim, xl, xh, yl, yh, s_min, rho_t, alpha);
    return p;
}

static CellView view_cells(const std::vector<double>& x, const std::vector<double>& y,
                           const std::vector<double>& w, const std::vector<double>& h,
                           const std::vector<int>& macro, int dim) {
    CellView c;
    c.x = x.data();
    c.y = (dim == 2 && !y.empty()) ? y.data() : nullptr;
    c.w = w.data();
    c.h = (dim == 2 && !h.empty()) ? h.data() : nullptr;
    c.macro = macro.empty() ? nullptr : macro.data();
    c.n = static_cast<int>(x.size());
    return c;
}

static FixView view_fix(const std::vector<double>& x, const std::vector<double>& y,
                        const std::vector<double>& w, const std::vector<double>& h,
                        int dim) {
    FixView f;
    f.x = x.empty() ? nullptr : x.data();
    f.y = (dim == 2 && !y.empty()) ? y.data() : nullptr;
    f.w = w.empty() ? nullptr : w.data();
    f.h = (dim == 2 && !h.empty()) ? h.data() : nullptr;
    f.n = static_cast<int>(x.size());
    return f;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Density-window route A operators (C++/CUDA). Python is glue only.";

    py::class_<Metrics>(m, "Metrics")
        .def_readonly("R_prim", &Metrics::R_prim)
        .def_readonly("R_prim_fine", &Metrics::R_prim_fine)
        .def_readonly("S_bin", &Metrics::S_bin)
        .def_readonly("S_hard", &Metrics::S_hard)
        .def_readonly("S_max", &Metrics::S_max)
        .def_readonly("A_mov", &Metrics::A_mov)
        .def_readonly("n_finest", &Metrics::n_finest)
        .def_readonly("n_admitted", &Metrics::n_admitted);

    py::class_<AlmResult>(m, "AlmResult")
        .def_readonly("iters", &AlmResult::iters)
        .def_readonly("R_prim", &AlmResult::R_prim)
        .def_readonly("phr", &AlmResult::phr)
        .def_readonly("wl", &AlmResult::wl)
        .def_readonly("stopped", &AlmResult::stopped)
        .def_readonly("mode", &AlmResult::mode);

    m.def(
        "evaluate_hierarchy",
        [](int dim, double xl, double xh, double yl, double yh, double s_min, double rho_t,
           const std::vector<double>& x, const std::vector<double>& y,
           const std::vector<double>& w, const std::vector<double>& h,
           const std::vector<int>& macro, const std::vector<double>& fx,
           const std::vector<double>& fy, const std::vector<double>& fw,
           const std::vector<double>& fh) {
            WindowProblem p = make_problem(dim, xl, xh, yl, yh, s_min, rho_t, 0.0);
            ResidualPack pack;
            evaluate_hierarchy(p, view_cells(x, y, w, h, macro, dim),
                               view_fix(fx, fy, fw, fh, dim), &pack);
            return pack.g;
        },
        "Finest W6.1 residual plus C_j hierarchy. Returns g per scale.");

    m.def(
        "evaluate_w61_scale",
        [](int dim, double xl, double xh, double yl, double yh, double s_min, double rho_t,
           int lv, const std::vector<double>& x, const std::vector<double>& y,
           const std::vector<double>& w, const std::vector<double>& h,
           const std::vector<int>& macro, const std::vector<double>& fx,
           const std::vector<double>& fy, const std::vector<double>& fw,
           const std::vector<double>& fh) {
            WindowProblem p = make_problem(dim, xl, xh, yl, yh, s_min, rho_t, 0.0);
            std::vector<double> g;
            evaluate_scale_w61(p, lv, view_cells(x, y, w, h, macro, dim),
                               view_fix(fx, fy, fw, fh, dim), &g);
            return g;
        });

    m.def(
        "metrics",
        [](int dim, double xl, double xh, double yl, double yh, double s_min, double rho_t,
           const std::vector<double>& x, const std::vector<double>& y,
           const std::vector<double>& w, const std::vector<double>& h,
           const std::vector<int>& macro, const std::vector<double>& fx,
           const std::vector<double>& fy, const std::vector<double>& fw,
           const std::vector<double>& fh) {
            WindowProblem p = make_problem(dim, xl, xh, yl, yh, s_min, rho_t, 0.0);
            ResidualPack pack;
            auto cells = view_cells(x, y, w, h, macro, dim);
            auto fix = view_fix(fx, fy, fw, fh, dim);
            evaluate_hierarchy(p, cells, fix, &pack);
            return compute_metrics(p, cells, fix, pack);
        });

    m.def(
        "phr_value_and_grad",
        [](int dim, double xl, double xh, double yl, double yh, double s_min, double rho_t,
           const std::vector<double>& x, const std::vector<double>& y,
           const std::vector<double>& w, const std::vector<double>& h,
           const std::vector<int>& macro, double sigma0) {
            WindowProblem p = make_problem(dim, xl, xh, yl, yh, s_min, rho_t, 0.0);
            std::vector<std::vector<double>> nu(static_cast<size_t>(p.nscale));
            for (int j = 0; j < p.nscale; ++j) {
                nu[static_cast<size_t>(j)].assign(static_cast<size_t>(p.levels[j].nwin),
                                                  0.0);
            }
            GradPack gp;
            phr_value_and_grad(p, view_cells(x, y, w, h, macro, dim), view_fix({}, {}, {}, {}, dim),
                               nu, sigma0, &gp, nullptr);
            return py::make_tuple(gp.phr, gp.gx, gp.gy);
        });

    m.def(
        "apply_C",
        [](int dim, double xl, double xh, double yl, double yh, double s_min,
           const std::vector<double>& g_fine) {
            WindowProblem p = make_problem(dim, xl, xh, yl, yh, s_min, 1.0, 0.0);
            std::vector<double> g_c;
            apply_C(p, 0, g_fine, &g_c);
            return g_c;
        });

    m.def(
        "apply_CT",
        [](int dim, double xl, double xh, double yl, double yh, double s_min,
           const std::vector<double>& b_coarse) {
            WindowProblem p = make_problem(dim, xl, xh, yl, yh, s_min, 1.0, 0.0);
            std::vector<double> b_f;
            apply_CT(p, 0, b_coarse, &b_f);
            return b_f;
        });

    m.def(
        "run_alm_toy",
        [](int dim, double xl, double xh, double yl, double yh, double s_min, double rho_t,
           std::vector<double> x, std::vector<double> y, const std::vector<double>& w,
           const std::vector<double>& h, int multi, int max_outer) {
            WindowProblem p = make_problem(dim, xl, xh, yl, yh, s_min, rho_t, 0.0);
            std::vector<int> macro(x.size(), 0);
            return run_alm_toy(p, &x, &y, w, h, macro, view_fix({}, {}, {}, {}, dim), 2.0,
                               multi, max_outer, 8, 0.12);
        });

    m.def("cuda_available", []() {
#ifdef DW_ENABLE_CUDA
        return true;
#else
        return false;
#endif
    });

#ifdef DW_ENABLE_CUDA
    m.def(
        "evaluate_finest_cuda",
        [](int dim, double xl, double xh, double yl, double yh, double s_min, double rho_t,
           const std::vector<double>& x, const std::vector<double>& y,
           const std::vector<double>& w, const std::vector<double>& h,
           const std::vector<int>& macro) {
            WindowProblem p = make_problem(dim, xl, xh, yl, yh, s_min, rho_t, 0.0);
            std::vector<double> g0;
            evaluate_finest_soft_cuda(p, view_cells(x, y, w, h, macro, dim),
                                      view_fix({}, {}, {}, {}, dim), &g0);
            return g0;
        });
#endif
}
