#include "density_window_cuda.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace dreamplace::density_window;

int main() {
    WindowProblem p;
    build_problem(&p, 1, 0.0, 16.0, 0.0, 1.0, 2.0, 0.8, 0.0);
    std::vector<double> x = {3.2, 5.1, 7.4};
    std::vector<double> w = {1.1, 0.9, 1.3};
    CellView cells;
    cells.x = x.data();
    cells.w = w.data();
    cells.n = 3;
    FixView fix;
    std::vector<double> g_cpu;
    std::vector<double> g_gpu;
    evaluate_finest_soft(p, cells, fix, &g_cpu);
    evaluate_finest_soft_cuda(p, cells, fix, &g_gpu);
    double err = 0;
    for (size_t i = 0; i < g_cpu.size(); ++i) {
        err = std::max(err, std::fabs(g_cpu[i] - g_gpu[i]));
    }
    HierarchyCSR csr;
    pack_C(p, 0, &csr);
    std::vector<double> c_cpu;
    std::vector<double> c_gpu;
    apply_C_csr(csr, g_cpu, &c_cpu);
    apply_C_csr_cuda(csr, g_cpu, &c_gpu);
    for (size_t i = 0; i < c_cpu.size(); ++i) {
        err = std::max(err, std::fabs(c_cpu[i] - c_gpu[i]));
    }
    std::vector<double> t_cpu;
    std::vector<double> t_gpu;
    apply_CT_csr(csr, c_cpu, &t_cpu);
    apply_CT_csr_cuda(csr, c_cpu, &t_gpu);
    for (size_t i = 0; i < t_cpu.size(); ++i) {
        err = std::max(err, std::fabs(t_cpu[i] - t_gpu[i]));
    }
    std::vector<double> gx_cpu;
    std::vector<double> gy_cpu;
    std::vector<double> gx_gpu;
    std::vector<double> gy_gpu;
    accumulate_JT(p, cells, g_cpu, &gx_cpu, &gy_cpu);
    accumulate_JT_cuda(p, cells, g_cpu, &gx_gpu, &gy_gpu);
    for (size_t i = 0; i < gx_cpu.size(); ++i) {
        err = std::max(err, std::fabs(gx_cpu[i] - gx_gpu[i]));
    }
    std::printf("cuda smoke max|cpu-gpu|=%.3e  nwin=%d ncoarse=%d\n", err,
                p.levels[0].nwin, csr.n_coarse);
    return err < 1e-10 ? 0 : 1;
}
