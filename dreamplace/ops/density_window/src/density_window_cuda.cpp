#include "density_window_cuda.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace dreamplace {
namespace density_window {

static void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

template <typename T>
static T* d_copy(const T* h, int n) {
    T* d = nullptr;
    if (n <= 0) {
        return nullptr;
    }
    check_cuda(cudaMalloc(&d, sizeof(T) * static_cast<size_t>(n)), "cudaMalloc");
    check_cuda(cudaMemcpy(d, h, sizeof(T) * static_cast<size_t>(n), cudaMemcpyHostToDevice),
               "H2D");
    return d;
}

static void d_free(void* p) {
    if (p) {
        cudaFree(p);
    }
}

void evaluate_finest_soft_cuda(const WindowProblem& p, const CellView& cells,
                               const FixView& fix, std::vector<double>* g0) {
    const ScaleLevel& L = p.levels[0];
    g0->assign(static_cast<size_t>(L.nwin), 0.0);
    if (L.nwin == 0) {
        return;
    }
    double* dx = d_copy(cells.x, cells.n);
    double* dy = (p.dim == 2 && cells.y) ? d_copy(cells.y, cells.n) : nullptr;
    double* dw = d_copy(cells.w, cells.n);
    double* dh = (p.dim == 2 && cells.h) ? d_copy(cells.h, cells.n) : nullptr;
    int* dm = cells.macro ? d_copy(cells.macro, cells.n) : nullptr;
    double* dfx = fix.n ? d_copy(fix.x, fix.n) : nullptr;
    double* dfy = (p.dim == 2 && fix.n && fix.y) ? d_copy(fix.y, fix.n) : nullptr;
    double* dfw = fix.n ? d_copy(fix.w, fix.n) : nullptr;
    double* dfh = (p.dim == 2 && fix.n && fix.h) ? d_copy(fix.h, fix.n) : nullptr;
    double* dg = nullptr;
    check_cuda(cudaMalloc(&dg, sizeof(double) * static_cast<size_t>(L.nwin)), "g0");
    check_cuda(cudaMemset(dg, 0, sizeof(double) * static_cast<size_t>(L.nwin)), "zero g0");
    launch_finest_residual_cuda(L.nwin, p.dim, cells.n, fix.n, L.nx, L.ny, p.xl, p.xh,
                                p.yl, p.yh, L.s, L.delta, p.rho_t, p.s_min, dx, dy, dw,
                                dh, dm, dfx, dfy, dfw, dfh, dg);
    check_cuda(cudaGetLastError(), "finest residual launch");
    check_cuda(cudaDeviceSynchronize(), "finest residual");
    check_cuda(cudaMemcpy(g0->data(), dg, sizeof(double) * static_cast<size_t>(L.nwin),
                          cudaMemcpyDeviceToHost),
               "D2H g0");
    d_free(dx);
    d_free(dy);
    d_free(dw);
    d_free(dh);
    d_free(dm);
    d_free(dfx);
    d_free(dfy);
    d_free(dfw);
    d_free(dfh);
    d_free(dg);
}

void apply_C_csr_cuda(const HierarchyCSR& csr, const std::vector<double>& g_fine,
                      std::vector<double>* g_coarse) {
    g_coarse->assign(static_cast<size_t>(csr.n_coarse), 0.0);
    if (csr.n_coarse == 0) {
        return;
    }
    int* rp = d_copy(csr.row_ptr.data(), csr.n_coarse + 1);
    int* cols = csr.cols.empty() ? nullptr : d_copy(csr.cols.data(), static_cast<int>(csr.cols.size()));
    double* vals = csr.vals.empty() ? nullptr : d_copy(csr.vals.data(), static_cast<int>(csr.vals.size()));
    double* xin = d_copy(g_fine.data(), csr.n_fine);
    double* xout = nullptr;
    check_cuda(cudaMalloc(&xout, sizeof(double) * static_cast<size_t>(csr.n_coarse)), "C out");
    check_cuda(cudaMemset(xout, 0, sizeof(double) * static_cast<size_t>(csr.n_coarse)),
               "memset C");
    launch_csr_apply_cuda(csr.n_coarse, rp, cols, vals, xin, xout);
    check_cuda(cudaGetLastError(), "apply C launch");
    check_cuda(cudaDeviceSynchronize(), "apply C");
    check_cuda(cudaMemcpy(g_coarse->data(), xout,
                          sizeof(double) * static_cast<size_t>(csr.n_coarse),
                          cudaMemcpyDeviceToHost),
               "D2H C");
    d_free(rp);
    d_free(cols);
    d_free(vals);
    d_free(xin);
    d_free(xout);
}

void apply_CT_csr_cuda(const HierarchyCSR& csr, const std::vector<double>& b_coarse,
                       std::vector<double>* b_fine) {
    b_fine->assign(static_cast<size_t>(csr.n_fine), 0.0);
    if (csr.n_fine == 0) {
        return;
    }
    int* rp = d_copy(csr.row_ptr.data(), csr.n_coarse + 1);
    int* cols = csr.cols.empty() ? nullptr : d_copy(csr.cols.data(), static_cast<int>(csr.cols.size()));
    double* vals = csr.vals.empty() ? nullptr : d_copy(csr.vals.data(), static_cast<int>(csr.vals.size()));
    double* bin = d_copy(b_coarse.data(), csr.n_coarse);
    double* bout = nullptr;
    check_cuda(cudaMalloc(&bout, sizeof(double) * static_cast<size_t>(csr.n_fine)), "CT out");
    check_cuda(cudaMemset(bout, 0, sizeof(double) * static_cast<size_t>(csr.n_fine)),
               "memset CT");
    launch_csr_apply_T_cuda(csr.n_coarse, csr.n_fine, rp, cols, vals, bin, bout);
    check_cuda(cudaGetLastError(), "apply CT launch");
    check_cuda(cudaDeviceSynchronize(), "apply CT");
    check_cuda(cudaMemcpy(b_fine->data(), bout,
                          sizeof(double) * static_cast<size_t>(csr.n_fine),
                          cudaMemcpyDeviceToHost),
               "D2H CT");
    d_free(rp);
    d_free(cols);
    d_free(vals);
    d_free(bin);
    d_free(bout);
}

void accumulate_JT_cuda(const WindowProblem& p, const CellView& cells,
                        const std::vector<double>& b0, std::vector<double>* gx,
                        std::vector<double>* gy) {
    gx->assign(static_cast<size_t>(cells.n), 0.0);
    if (p.dim == 2) {
        gy->assign(static_cast<size_t>(cells.n), 0.0);
    } else {
        gy->clear();
    }
    const ScaleLevel& L = p.levels[0];
    double* dx = d_copy(cells.x, cells.n);
    double* dy = (p.dim == 2 && cells.y) ? d_copy(cells.y, cells.n) : nullptr;
    double* dw = d_copy(cells.w, cells.n);
    double* dh = (p.dim == 2 && cells.h) ? d_copy(cells.h, cells.n) : nullptr;
    int* dm = cells.macro ? d_copy(cells.macro, cells.n) : nullptr;
    double* db = d_copy(b0.data(), L.nwin);
    double* dgx = nullptr;
    double* dgy = nullptr;
    check_cuda(cudaMalloc(&dgx, sizeof(double) * static_cast<size_t>(cells.n)), "gx");
    check_cuda(cudaMemset(dgx, 0, sizeof(double) * static_cast<size_t>(cells.n)), "zero gx");
    if (p.dim == 2) {
        check_cuda(cudaMalloc(&dgy, sizeof(double) * static_cast<size_t>(cells.n)), "gy");
        check_cuda(cudaMemset(dgy, 0, sizeof(double) * static_cast<size_t>(cells.n)),
                   "zero gy");
    }
    launch_jt_b0_cuda(cells.n, L.nwin, p.dim, p.xl, p.yl, L.nx, L.ny, L.s, L.delta,
                      p.s_min, p.rho_t, dx, dy, dw, dh, dm, db, dgx, dgy);
    check_cuda(cudaGetLastError(), "J^T launch");
    check_cuda(cudaDeviceSynchronize(), "J^T");
    check_cuda(cudaMemcpy(gx->data(), dgx, sizeof(double) * static_cast<size_t>(cells.n),
                          cudaMemcpyDeviceToHost),
               "D2H gx");
    if (p.dim == 2) {
        check_cuda(cudaMemcpy(gy->data(), dgy, sizeof(double) * static_cast<size_t>(cells.n),
                              cudaMemcpyDeviceToHost),
                   "D2H gy");
    }
    d_free(dx);
    d_free(dy);
    d_free(dw);
    d_free(dh);
    d_free(dm);
    d_free(db);
    d_free(dgx);
    d_free(dgy);
}

}  // namespace density_window
}  // namespace dreamplace

#ifdef TORCH_EXTENSION_NAME
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using dreamplace::density_window::CellView;
using dreamplace::density_window::FixView;
using dreamplace::density_window::HierarchyCSR;
using dreamplace::density_window::WindowProblem;
using dreamplace::density_window::accumulate_JT_cuda;
using dreamplace::density_window::apply_C_csr_cuda;
using dreamplace::density_window::apply_CT_csr_cuda;
using dreamplace::density_window::build_problem;
using dreamplace::density_window::evaluate_finest_soft_cuda;
using dreamplace::density_window::pack_C;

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Density-window CUDA operators. Residual / C_j / J^T stay in .cu.";

    m.def(
        "evaluate_finest",
        [](int dim, double xl, double xh, double yl, double yh, double s_min, double rho_t,
           const std::vector<double>& x, const std::vector<double>& y,
           const std::vector<double>& w, const std::vector<double>& h,
           const std::vector<int>& macro) {
            WindowProblem p;
            build_problem(&p, dim, xl, xh, yl, yh, s_min, rho_t, 0.0);
            std::vector<double> g0;
            evaluate_finest_soft_cuda(p, view_cells(x, y, w, h, macro, dim), FixView(),
                                      &g0);
            return g0;
        });

    m.def(
        "apply_C",
        [](int dim, double xl, double xh, double yl, double yh, double s_min,
           const std::vector<double>& g_fine) {
            WindowProblem p;
            build_problem(&p, dim, xl, xh, yl, yh, s_min, 1.0, 0.0);
            HierarchyCSR csr;
            pack_C(p, 0, &csr);
            std::vector<double> g_c;
            apply_C_csr_cuda(csr, g_fine, &g_c);
            return g_c;
        });

    m.def(
        "apply_CT",
        [](int dim, double xl, double xh, double yl, double yh, double s_min,
           const std::vector<double>& b_coarse) {
            WindowProblem p;
            build_problem(&p, dim, xl, xh, yl, yh, s_min, 1.0, 0.0);
            HierarchyCSR csr;
            pack_C(p, 0, &csr);
            std::vector<double> b_f;
            apply_CT_csr_cuda(csr, b_coarse, &b_f);
            return b_f;
        });

    m.def(
        "accumulate_JT",
        [](int dim, double xl, double xh, double yl, double yh, double s_min, double rho_t,
           const std::vector<double>& x, const std::vector<double>& y,
           const std::vector<double>& w, const std::vector<double>& h,
           const std::vector<int>& macro, const std::vector<double>& b0) {
            WindowProblem p;
            build_problem(&p, dim, xl, xh, yl, yh, s_min, rho_t, 0.0);
            std::vector<double> gx;
            std::vector<double> gy;
            accumulate_JT_cuda(p, view_cells(x, y, w, h, macro, dim), b0, &gx, &gy);
            return py::make_tuple(gx, gy);
        });
}
#endif

