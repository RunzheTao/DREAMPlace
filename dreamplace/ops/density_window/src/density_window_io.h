#pragma once
// Bookshelf glue for the prototype path. Residual / C_j / gradient stay in cpu/cuda.

#include "density_window_cpu.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace dreamplace {
namespace density_window {

struct PinRec {
    int node = -1;
    double ox = 0;  // Bookshelf offset from node center
    double oy = 0;
};

struct NetRec {
    std::vector<PinRec> pins;
};

struct Layout {
    std::vector<std::string> names;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> w;
    std::vector<double> h;
    std::vector<int> is_fixed;
    std::vector<int> is_macro;
    std::vector<NetRec> nets;
    std::unordered_map<std::string, int> index;
    double xl = 0;
    double xh = 0;
    double yl = 0;
    double yh = 0;
    int n_node = 0;
    int n_fixed = 0;
    int n_movable = 0;
};

struct SplitViews {
    std::vector<double> mx, my, mw, mh;
    std::vector<int> mmacro;
    std::vector<double> fx, fy, fw, fh;
    CellView cells;
    FixView fix;
};

bool load_bookshelf(const std::string& aux_path, Layout* out, std::string* err);
bool load_pl(const std::string& pl_path, Layout* layout, std::string* err);

void split_movable_fixed(const Layout& L, SplitViews* v);

// pin = lower-left + half-size + Bookshelf center offset
double hpwl_of(const Layout& L, int ignore_net_degree);

void hpwl_subgrad(const Layout& L, const std::vector<double>& x,
                  const std::vector<double>& y, int ignore_net_degree,
                  std::vector<double>* gx, std::vector<double>* gy, double* wl);

struct EvalReport {
    Metrics metrics;
    double hpwl = 0;
    double hpwl_all = 0;
    int ignore_net_degree = 0;
    int num_bins = 0;
    double s_min = 0;
    double rho_t = 0;
    double eval_seconds = 0;
    int n_movable = 0;
    int n_fixed = 0;
    int n_net = 0;
    std::string label;
};

EvalReport evaluate_layout(const Layout& L, int num_bins, double rho_t,
                           int ignore_net_degree, int with_hierarchy);

void spread_init(Layout* L);
void pile_init(Layout* L);

struct AlmKnobs {
    double sigma0 = 4.0;
    int multi_scale = 1;
    int max_outer = 400;
    int inner_steps = 4;
    double step_frac = 0.35;   // move this fraction of s_min along the unit step
    double wl_weight = 0.25;   // relative HPWL vs density after RMS match
    double wl_damp_when_viol = 0.02;
    double stop = 1e-6;
    int ignore_net_degree = 100;
    int pile = 1;
    int keep_init = 0;          // 1 = do not pile/spread; keep .pl
    int verbose = 1;
    int force_fast = -1;        // -1 auto, 0 GS, 1 Jacobi gather
    double time_limit_sec = 0;  // 0 = none
    double outer_watchdog_sec = 180;
};

AlmResult run_alm_hpwl(Layout* L, int num_bins, double rho_t, const AlmKnobs& k);

}  // namespace density_window
}  // namespace dreamplace
