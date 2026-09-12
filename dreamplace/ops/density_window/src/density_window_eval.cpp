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
                 "  [--pile] [--keep-init] [--max-outer N] [--time-limit SEC]\n"
                 "  [--force-fast 0|1]\n"
                 "Prototype path only. Does not change PlaceObjALM.\n");
}

int main(int argc, char** argv) {
    std::string aux;
    std::string pl;
    std::string label = "eval";
    int bins = 8;
    int bins_set = 0;
    double rho_t = 1.0;
    int ignore = 100;
    int do_solve = 0;
    int multi = 1;
    int pile = 0;
    int keep_init = 0;
    int max_outer = 0;
    int force_fast = -1;
    double time_limit = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--aux") && i + 1 < argc) {
            aux = argv[++i];
        } else if (!std::strcmp(argv[i], "--pl") && i + 1 < argc) {
            pl = argv[++i];
        } else if (!std::strcmp(argv[i], "--bins") && i + 1 < argc) {
            bins = std::atoi(argv[++i]);
            bins_set = 1;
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
        } else if (!std::strcmp(argv[i], "--keep-init")) {
            keep_init = 1;
        } else if (!std::strcmp(argv[i], "--max-outer") && i + 1 < argc) {
            max_outer = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--time-limit") && i + 1 < argc) {
            time_limit = std::atof(argv[++i]);
        } else if (!std::strcmp(argv[i], "--force-fast") && i + 1 < argc) {
            force_fast = std::atoi(argv[++i]);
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
        const int large = L.n_movable > 5000;
        if (large) {
            if (!bins_set) {
                bins = 512;
            }
            if (!pile) {
                keep_init = 1;
            }
            multi = 0;
            if (max_outer <= 0) {
                max_outer = 20;
            }
            if (time_limit <= 0) {
                time_limit = 1200;
            }
        }
        const long nx_est = static_cast<long>(bins) * 4;
        const long nwin_est = nx_est * nx_est;
        if (nwin_est > 20000000L) {
            std::fprintf(stderr,
                         "BLOCKER: --solve refused: estimated n_finest=%ld > 2e7 "
                         "(bins=%d). Eval path stays available.\n",
                         nwin_est, bins);
            return 3;
        }
        AlmKnobs knobs;
        knobs.multi_scale = multi;
        knobs.ignore_net_degree = ignore;
        knobs.pile = pile;
        knobs.keep_init = keep_init;
        knobs.verbose = 1;
        knobs.force_fast = force_fast;
        knobs.time_limit_sec = time_limit;
        if (max_outer > 0) {
            knobs.max_outer = max_outer;
        }
        if (!knobs.keep_init) {
            if (knobs.pile) {
                pile_init(&L);
            } else {
                spread_init(&L);
            }
            knobs.keep_init = 1;
        }
        std::printf("solve n_movable=%d bins=%d keep_init=%d multi=%d "
                    "max_outer=%d time_limit=%.0f\n",
                    L.n_movable, bins, knobs.keep_init, knobs.multi_scale,
                    knobs.max_outer, knobs.time_limit_sec);
        EvalReport before = evaluate_layout(L, bins, rho_t, ignore, L.n_movable <= 20000);
        before.label = label + "/before";
        print_report(before);
        AlmResult a = run_alm_hpwl(&L, bins, rho_t, knobs);
        std::printf("solve mode=%s iters=%d stopped=%d aborted=%d note=%s "
                    "R_prim=%.6e S_hard=%.6e HPWL=%.6e seconds=%.3f\n",
                    a.mode.c_str(), a.iters, a.stopped, a.aborted, a.note.c_str(),
                    a.R_prim, a.S_hard, a.wl, a.seconds);
        std::printf("knobs sigma0=%.3g step_frac=%.3g wl_weight=%.3g wl_damp=%.3g "
                    "stop=%.1e max_outer=%d inner=%d keep_init=%d force_fast=%d\n",
                    knobs.sigma0, knobs.step_frac, knobs.wl_weight,
                    knobs.wl_damp_when_viol, knobs.stop, knobs.max_outer,
                    knobs.inner_steps, knobs.keep_init, knobs.force_fast);
        EvalReport after = evaluate_layout(L, bins, rho_t, ignore, L.n_movable <= 20000);
        after.label = label + "/after";
        print_report(after);
        return a.aborted ? 4 : 0;
    }
    EvalReport r = evaluate_layout(L, bins, rho_t, ignore, L.n_movable <= 20000);
    r.label = label;
    print_report(r);
    return 0;
}
