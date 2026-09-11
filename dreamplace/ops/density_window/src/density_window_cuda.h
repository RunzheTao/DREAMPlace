#pragma once
#include "density_window_cpu.h"

namespace dreamplace {
namespace density_window {

void launch_finest_residual_cuda(int nwin, int dim, int ncell, int nfix, int nx, int ny,
                                 double xl, double xh, double yl, double yh, double s,
                                 double delta, double rho_t, double s_min, const double* x,
                                 const double* y, const double* w, const double* h,
                                 const int* macro, const double* fx, const double* fy,
                                 const double* fw, const double* fh, double* g0);

void launch_jt_b0_cuda(int ncell, int nwin, int dim, double xl, double yl, int nx, int ny,
                       double s, double delta, double s_min, double rho_t, const double* x,
                       const double* y, const double* w, const double* h, const int* macro,
                       const double* b0, double* gx, double* gy);

void launch_csr_apply_cuda(int n_out, const int* row_ptr, const int* cols,
                           const double* vals, const double* xin, double* xout);

void launch_csr_apply_T_cuda(int n_coarse, int n_fine, const int* row_ptr, const int* cols,
                             const double* vals, const double* bin, double* bout);

void evaluate_finest_soft_cuda(const WindowProblem& p, const CellView& cells,
                               const FixView& fix, std::vector<double>* g0);

void apply_C_csr_cuda(const HierarchyCSR& csr, const std::vector<double>& g_fine,
                      std::vector<double>* g_coarse);

void apply_CT_csr_cuda(const HierarchyCSR& csr, const std::vector<double>& b_coarse,
                       std::vector<double>* b_fine);

void accumulate_JT_cuda(const WindowProblem& p, const CellView& cells,
                        const std::vector<double>& b0, std::vector<double>* gx,
                        std::vector<double>* gy);

}  // namespace density_window
}  // namespace dreamplace
