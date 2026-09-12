// Prototype evaluate / small-case HPWL ALM. Not wired into PlaceObjALM.
#include "density_window_io.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace dreamplace::density_window;

static void print_report(const EvalReport& r) {
    std::printf("label=%s\n", r.label.c_str());
    std::printf("n_movable=%d n_fixed=%d n_net=%d num_bins=%d s_min=%.6g rho_t=%.3g\n",
                r.n_movable, r.n_fixed, r.n_net, r.num_bins, r.s_min, r.rho_t);
    std::printf("R_prim=%.6e R_prim_fine=%.6e S_bin=%.6e S_hard=%.6e S_max=%.6e\n",
                r.metrics.R_prim, r.metrics.R_prim_fine, r.metrics.S_bin, r.metrics.S_hard,
                r.metrics.S_max);
    std::printf("HPWL=%.6e HPWL_all=%.6e ignore_degree=%d A_mov=%.6e n_finest=%d\n",
                r.hpwl, r.hpwl_all, r.ignore_net_degree, r.metrics.A_mov, r.metrics.n_finest);
    std::printf("eval_seconds=%.3f\n", r.eval_seconds);
}

static void usage() {
    std::fprintf(stderr,
                 "density_window_eval --aux FILE [--pl FILE] [--bins N] [--rho-t T]\n"
                 "  [--ignore-degree D] [--label NAME] [--solve] [--multi 0|1]\n"
                 "Prototype path only. Does not change PlaceObjALM.\n");
}

int main(int argc, char** argv) {
    std::string aux;
    std::string pl;
    std::string label = "eval";
    int bins = 8;
    double rho_t = 1.0;
    int ignore = 100;
    int do_solve = 0;
    int multi = 1;
    int pile = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--aux") && i + 1 < argc) {
            aux = argv[++i];
        } else if (!std::strcmp(argv[i], "--pl") && i + 1 < argc) {
            pl = argv[++i];
        } else if (!std::strcmp(argv[i], "--bins") && i + 1 < argc) {
            bins = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--rho-t") && i + 1 < argc) {
            rho_t = std::atof(argv[++i]);
        } else if (!std::strcmp(argv[i], "--ignore-degree") && i + 1 < argc) {
            ignore = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--label") && i + 1 < argc) {
            label = argv[++i];
        } else if (!std::strcmp(argv[i], "--solve")) {
            do_solve = 1;
        } else if (!std::strcmp(argv[i], "--multi") && i + 1 < argc) {
            multi = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--pile")) {
            pile = 1;
        } else if (!std::strcmp(argv[i], "--help")) {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown arg %s\n", argv[i]);
            usage();
            return 2;
        }
    }
    if (aux.empty()) {
        usage();
        return 2;
    }
    Layout L;
    std::string err;
    if (!load_bookshelf(aux, &L, &err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    if (!pl.empty() && !load_pl(pl, &L, &err)) {
        std::fprintf(stderr, "pl failed: %s\n", err.c_str());
        return 1;
    }
    if (do_solve) {
        if (L.n_movable > 5000) {
            std::fprintf(stderr,
                         "BLOCKER: --solve refused for %d movable cells (a1-scale). "
                         "Evaluate an existing GP with --aux/--pl instead, or use the "
                         "simple 2D circuit.\n",
                         L.n_movable);
            return 3;
        }
        AlmKnobs knobs;
        knobs.multi_scale = multi;
        knobs.ignore_net_degree = ignore;
        knobs.pile = pile;
        knobs.verbose = 1;
        if (pile) {
            pile_init(&L);
        } else {
            spread_init(&L);
        }
        EvalReport before = evaluate_layout(L, bins, rho_t, ignore, 1);
        before.label = label + "/before";
        print_report(before);
        AlmResult a = run_alm_hpwl(&L, bins, rho_t, knobs);
        std::printf("solve mode=%s iters=%d stopped=%d R_prim=%.6e HPWL=%.6e\n",
                    a.mode.c_str(), a.iters, a.stopped, a.R_prim, a.wl);
        std::printf("knobs sigma0=%.3g step_frac=%.3g wl_weight=%.3g wl_damp=%.3g "
                    "stop=%.1e max_outer=%d inner=%d\n",
                    knobs.sigma0, knobs.step_frac, knobs.wl_weight,
                    knobs.wl_damp_when_viol, knobs.stop, knobs.max_outer,
                    knobs.inner_steps);
        EvalReport after = evaluate_layout(L, bins, rho_t, ignore, 1);
        after.label = label + "/after";
        print_report(after);
        return 0;
    }
    EvalReport r = evaluate_layout(L, bins, rho_t, ignore, L.n_movable <= 20000);
    r.label = label;
    print_report(r);
    return 0;
}
