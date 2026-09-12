#pragma once
#include "density_window_common.h"

#include <string>
#include <vector>

namespace dreamplace {
namespace density_window {

struct CellView {
    const double* x = nullptr;
    const double* y = nullptr;
    const double* w = nullptr;
    const double* h = nullptr;
    const int* macro = nullptr;
    int n = 0;
};

struct FixView {
    const double* x = nullptr;
    const double* y = nullptr;
    const double* w = nullptr;
    const double* h = nullptr;
    int n = 0;
};

struct ResidualPack {
    std::vector<std::vector<double>> g;  // per scale, admitted windows only
    std::vector<int> nwin;
};

struct GradPack {
    std::vector<double> gx;
    std::vector<double> gy;
    double phr = 0;
};

void evaluate_finest_soft(const WindowProblem& p, const CellView& cells,
                          const FixView& fix, std::vector<double>* g0);

void evaluate_finest_hard(const WindowProblem& p, const CellView& cells,
                          const FixView& fix, std::vector<double>* g0);

// O(support) scatter. Same residual as evaluate_finest_soft.
void evaluate_finest_soft_fast(const WindowProblem& p, const CellView& cells,
                               const FixView& fix, std::vector<double>* g0);

// Bin-aligned hard / soft violation numerators. 2D only.
void evaluate_hard_bin_fast(const WindowProblem& p, const CellView& cells,
                            const FixView& fix, double* shard_num, double* sbin_num,
                            const std::vector<double>& g0_soft);

// Hierarchy: g_{j+1} = C_j g_j on the closed coarse family only.
void apply_C(const WindowProblem& p, int fine_lv, const std::vector<double>& g_fine,
             std::vector<double>* g_coarse);

void apply_CT(const WindowProblem& p, int fine_lv, const std::vector<double>& b_coarse,
              std::vector<double>* b_fine_add);

// Independent W6.1 residual at an arbitrary scale (all in-domain windows, not just closed).
void evaluate_scale_w61(const WindowProblem& p, int lv, const CellView& cells,
                        const FixView& fix, std::vector<double>* g_all);

void evaluate_hierarchy(const WindowProblem& p, const CellView& cells,
                        const FixView& fix, ResidualPack* pack);

void evaluate_hierarchy_from_g0(const WindowProblem& p, const std::vector<double>& g0,
                                ResidualPack* pack);

Metrics compute_metrics(const WindowProblem& p, const CellView& cells,
                        const FixView& fix, const ResidualPack& pack);

// PHR value + ∇_x φ = J_{g0}^T b_0 with b_j = q_j + C_j^T b_{j+1}
void phr_value_and_grad(const WindowProblem& p, const CellView& cells,
                        const FixView& fix, const std::vector<std::vector<double>>& nu,
                        double sigma0, GradPack* out, ResidualPack* pack_out);

// True act upper bound per cell (no truncation), for preconditioning.
void act_true_max_per_cell(const WindowProblem& p, const CellView& cells,
                           const ResidualPack& pack,
                           const std::vector<std::vector<double>>& nu, double sigma0,
                           std::vector<double>* act_max);

void window_origin_of(const WindowProblem& p, int lv, int idx, double* ux, double* uy);

int admitted_count(const WindowProblem& p, int lv);

struct HierarchyCSR {
    std::vector<int> row_ptr;
    std::vector<int> cols;
    std::vector<double> vals;
    int n_coarse = 0;
    int n_fine = 0;
};

void pack_C(const WindowProblem& p, int fine_lv, HierarchyCSR* csr);
void apply_C_csr(const HierarchyCSR& csr, const std::vector<double>& g_fine,
                 std::vector<double>* g_coarse);
void apply_CT_csr(const HierarchyCSR& csr, const std::vector<double>& b_coarse,
                  std::vector<double>* b_fine);

// ∇_x = J_{g0}^T b_0. Host reference for the CUDA gather kernel.
void accumulate_JT(const WindowProblem& p, const CellView& cells,
                   const std::vector<double>& b0, std::vector<double>* gx,
                   std::vector<double>* gy);

// Same J^T as accumulate_JT, gather by cell support (a1-safe).
void accumulate_JT_finest_gather(const WindowProblem& p, const CellView& cells,
                                 const std::vector<double>& b0, std::vector<double>* gx,
                                 std::vector<double>* gy);

// Stage-2 toy ALM. Python must not implement residual/grad.
struct AlmResult {
    int iters = 0;
    double R_prim = 0;
    double S_hard = 0;
    double phr = 0;
    double wl = 0;
    double seconds = 0;
    int stopped = 0;
    int aborted = 0;
    std::string mode;
    std::string note;
};

AlmResult run_alm_toy(const WindowProblem& p, std::vector<double>* x,
                      std::vector<double>* y, const std::vector<double>& w,
                      const std::vector<double>& h, const std::vector<int>& macro,
                      const FixView& fix, double sigma0, int multi_scale,
                      int max_outer, int inner_steps, double step0);

}  // namespace density_window
}  // namespace dreamplace
