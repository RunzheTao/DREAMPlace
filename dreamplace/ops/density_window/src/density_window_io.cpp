#include "density_window_io.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace dreamplace {
namespace density_window {

static std::string dirname_of(const std::string& path) {
    const auto pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return ".";
    }
    return path.substr(0, pos);
}

static std::string join_path(const std::string& dir, const std::string& file) {
    if (file.empty()) {
        return file;
    }
    if (file[0] == '/' || (file.size() > 1 && file[1] == ':')) {
        return file;
    }
    return dir + "/" + file;
}

static void strip_comment(std::string* line) {
    const auto hash = line->find('#');
    if (hash != std::string::npos) {
        line->resize(hash);
    }
}

static bool parse_nodes(const std::string& path, Layout* L, std::string* err) {
    std::ifstream in(path);
    if (!in) {
        if (err) {
            *err = "cannot open " + path;
        }
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        strip_comment(&line);
        std::istringstream iss(line);
        std::string a;
        if (!(iss >> a)) {
            continue;
        }
        if (a == "UCLA" || a == "NumNodes" || a == "NumTerminals" || a == ":") {
            continue;
        }
        double ww = 0;
        double hh = 0;
        if (!(iss >> ww >> hh)) {
            continue;
        }
        std::string rest;
        std::getline(iss, rest);
        const bool fixed = rest.find("terminal") != std::string::npos;
        const int id = static_cast<int>(L->names.size());
        L->names.push_back(a);
        L->index[a] = id;
        L->w.push_back(ww);
        L->h.push_back(hh);
        L->x.push_back(0);
        L->y.push_back(0);
        L->is_fixed.push_back(fixed ? 1 : 0);
        L->is_macro.push_back(0);
        if (fixed) {
            ++L->n_fixed;
        } else {
            ++L->n_movable;
        }
    }
    L->n_node = static_cast<int>(L->names.size());
    return L->n_node > 0;
}

static bool parse_pl(const std::string& path, Layout* L, std::string* err) {
    std::ifstream in(path);
    if (!in) {
        if (err) {
            *err = "cannot open " + path;
        }
        return false;
    }
    std::string line;
    int hit = 0;
    while (std::getline(in, line)) {
        strip_comment(&line);
        std::istringstream iss(line);
        std::string name;
        double xx = 0;
        double yy = 0;
        if (!(iss >> name >> xx >> yy)) {
            continue;
        }
        auto it = L->index.find(name);
        if (it == L->index.end()) {
            continue;
        }
        L->x[static_cast<size_t>(it->second)] = xx;
        L->y[static_cast<size_t>(it->second)] = yy;
        ++hit;
    }
    if (hit == 0 && err) {
        *err = "no matching coordinates in " + path;
        return false;
    }
    return true;
}

static bool parse_nets(const std::string& path, Layout* L, std::string* err) {
    std::ifstream in(path);
    if (!in) {
        if (err) {
            *err = "cannot open " + path;
        }
        return false;
    }
    std::string line;
    NetRec cur;
    int remain = 0;
    while (std::getline(in, line)) {
        strip_comment(&line);
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }
        std::istringstream iss(line);
        std::string tok;
        iss >> tok;
        if (tok == "UCLA" || tok == "NumNets" || tok == "NumPins") {
            continue;
        }
        if (tok == "NetDegree") {
            if (remain == 0 && !cur.pins.empty()) {
                L->nets.push_back(cur);
            }
            cur = NetRec();
            std::string colon;
            iss >> colon >> remain;
            continue;
        }
        auto it = L->index.find(tok);
        if (it == L->index.end()) {
            continue;
        }
        std::string dir;
        std::string colon;
        double ox = 0;
        double oy = 0;
        iss >> dir >> colon >> ox >> oy;
        PinRec p;
        p.node = it->second;
        p.ox = ox;
        p.oy = oy;
        cur.pins.push_back(p);
        --remain;
        if (remain <= 0) {
            L->nets.push_back(cur);
            cur = NetRec();
            remain = 0;
        }
    }
    if (!cur.pins.empty()) {
        L->nets.push_back(cur);
    }
    return true;
}

static bool parse_scl(const std::string& path, Layout* L, std::string* err) {
    std::ifstream in(path);
    if (!in) {
        if (err) {
            *err = "cannot open " + path;
        }
        return false;
    }
    std::string line;
    double xl = 1e300;
    double xh = -1e300;
    double yl = 1e300;
    double yh = -1e300;
    double coord = 0;
    double height = 0;
    double origin = 0;
    double sitew = 1;
    int nsites = 0;
    int nrows = 0;
    while (std::getline(in, line)) {
        strip_comment(&line);
        std::istringstream iss(line);
        std::string a;
        if (!(iss >> a)) {
            continue;
        }
        if (a == "Coordinate") {
            std::string c;
            iss >> c >> coord;
        } else if (a == "Height") {
            std::string c;
            iss >> c >> height;
        } else if (a == "Sitewidth") {
            std::string c;
            iss >> c >> sitew;
        } else if (a == "SubrowOrigin") {
            std::string c;
            iss >> c >> origin >> c >> c >> nsites;
        } else if (a == "End") {
            xl = std::min(xl, origin);
            xh = std::max(xh, origin + static_cast<double>(nsites) * sitew);
            yl = std::min(yl, coord);
            yh = std::max(yh, coord + height);
            ++nrows;
        }
    }
    if (nrows == 0) {
        if (err) {
            *err = "no rows in " + path;
        }
        return false;
    }
    L->xl = xl;
    L->xh = xh;
    L->yl = yl;
    L->yh = yh;
    return true;
}

bool load_pl(const std::string& pl_path, Layout* layout, std::string* err) {
    return parse_pl(pl_path, layout, err);
}

bool load_bookshelf(const std::string& aux_path, Layout* out, std::string* err) {
    *out = Layout();
    std::ifstream in(aux_path);
    if (!in) {
        if (err) {
            *err = "cannot open " + aux_path;
        }
        return false;
    }
    const std::string dir = dirname_of(aux_path);
    std::string nodes, nets, pl, scl;
    std::string line;
    while (std::getline(in, line)) {
        strip_comment(&line);
        std::istringstream iss(line);
        std::string tok;
        iss >> tok;
        if (tok == "RowBasedPlacement") {
            iss >> tok;
            std::string f;
            while (iss >> f) {
                const auto dot = f.find_last_of('.');
                const std::string ext = (dot == std::string::npos) ? "" : f.substr(dot);
                if (ext == ".nodes") {
                    nodes = join_path(dir, f);
                } else if (ext == ".nets") {
                    nets = join_path(dir, f);
                } else if (ext == ".pl") {
                    pl = join_path(dir, f);
                } else if (ext == ".scl") {
                    scl = join_path(dir, f);
                }
            }
        }
    }
    if (nodes.empty() || nets.empty() || pl.empty() || scl.empty()) {
        if (err) {
            *err = "aux missing nodes/nets/pl/scl";
        }
        return false;
    }
    if (!parse_nodes(nodes, out, err) || !parse_pl(pl, out, err) ||
        !parse_nets(nets, out, err) || !parse_scl(scl, out, err)) {
        return false;
    }
    return true;
}

void split_movable_fixed(const Layout& L, SplitViews* v) {
    v->mx.clear();
    v->my.clear();
    v->mw.clear();
    v->mh.clear();
    v->mmacro.clear();
    v->fx.clear();
    v->fy.clear();
    v->fw.clear();
    v->fh.clear();
    for (int i = 0; i < L.n_node; ++i) {
        if (L.is_fixed[static_cast<size_t>(i)]) {
            v->fx.push_back(L.x[static_cast<size_t>(i)]);
            v->fy.push_back(L.y[static_cast<size_t>(i)]);
            v->fw.push_back(L.w[static_cast<size_t>(i)]);
            v->fh.push_back(L.h[static_cast<size_t>(i)]);
        } else {
            v->mx.push_back(L.x[static_cast<size_t>(i)]);
            v->my.push_back(L.y[static_cast<size_t>(i)]);
            v->mw.push_back(L.w[static_cast<size_t>(i)]);
            v->mh.push_back(L.h[static_cast<size_t>(i)]);
            v->mmacro.push_back(L.is_macro[static_cast<size_t>(i)]);
        }
    }
    v->cells.x = v->mx.empty() ? nullptr : v->mx.data();
    v->cells.y = v->my.empty() ? nullptr : v->my.data();
    v->cells.w = v->mw.empty() ? nullptr : v->mw.data();
    v->cells.h = v->mh.empty() ? nullptr : v->mh.data();
    v->cells.macro = v->mmacro.empty() ? nullptr : v->mmacro.data();
    v->cells.n = static_cast<int>(v->mx.size());
    v->fix.x = v->fx.empty() ? nullptr : v->fx.data();
    v->fix.y = v->fy.empty() ? nullptr : v->fy.data();
    v->fix.w = v->fw.empty() ? nullptr : v->fw.data();
    v->fix.h = v->fh.empty() ? nullptr : v->fh.data();
    v->fix.n = static_cast<int>(v->fx.size());
}

static void pin_xy(const Layout& L, const PinRec& p, const std::vector<double>& x,
                   const std::vector<double>& y, double* px, double* py) {
    const int i = p.node;
    *px = x[static_cast<size_t>(i)] + 0.5 * L.w[static_cast<size_t>(i)] + p.ox;
    *py = y[static_cast<size_t>(i)] + 0.5 * L.h[static_cast<size_t>(i)] + p.oy;
}

double hpwl_of(const Layout& L, int ignore_net_degree) {
    double wl = 0;
    hpwl_subgrad(L, L.x, L.y, ignore_net_degree, nullptr, nullptr, &wl);
    return wl;
}

void hpwl_subgrad(const Layout& L, const std::vector<double>& x,
                  const std::vector<double>& y, int ignore_net_degree,
                  std::vector<double>* gx, std::vector<double>* gy, double* wl) {
    if (gx) {
        gx->assign(static_cast<size_t>(L.n_node), 0.0);
    }
    if (gy) {
        gy->assign(static_cast<size_t>(L.n_node), 0.0);
    }
    if (wl) {
        *wl = 0;
    }
    for (const auto& net : L.nets) {
        const int deg = static_cast<int>(net.pins.size());
        if (deg < 2) {
            continue;
        }
        if (ignore_net_degree > 0 && deg > ignore_net_degree) {
            continue;
        }
        double xmin = 1e300;
        double xmax = -1e300;
        double ymin = 1e300;
        double ymax = -1e300;
        int i_xmin = -1;
        int i_xmax = -1;
        int i_ymin = -1;
        int i_ymax = -1;
        for (const auto& pin : net.pins) {
            double px = 0;
            double py = 0;
            pin_xy(L, pin, x, y, &px, &py);
            if (px < xmin) {
                xmin = px;
                i_xmin = pin.node;
            }
            if (px > xmax) {
                xmax = px;
                i_xmax = pin.node;
            }
            if (py < ymin) {
                ymin = py;
                i_ymin = pin.node;
            }
            if (py > ymax) {
                ymax = py;
                i_ymax = pin.node;
            }
        }
        if (wl) {
            *wl += (xmax - xmin) + (ymax - ymin);
        }
        if (gx && i_xmin >= 0 && !L.is_fixed[static_cast<size_t>(i_xmin)]) {
            (*gx)[static_cast<size_t>(i_xmin)] -= 1.0;
        }
        if (gx && i_xmax >= 0 && !L.is_fixed[static_cast<size_t>(i_xmax)]) {
            (*gx)[static_cast<size_t>(i_xmax)] += 1.0;
        }
        if (gy && i_ymin >= 0 && !L.is_fixed[static_cast<size_t>(i_ymin)]) {
            (*gy)[static_cast<size_t>(i_ymin)] -= 1.0;
        }
        if (gy && i_ymax >= 0 && !L.is_fixed[static_cast<size_t>(i_ymax)]) {
            (*gy)[static_cast<size_t>(i_ymax)] += 1.0;
        }
    }
}

static void mark_macros(Layout* L, double s_min) {
    for (int i = 0; i < L->n_node; ++i) {
        if (L->is_fixed[static_cast<size_t>(i)]) {
            L->is_macro[static_cast<size_t>(i)] = 0;
            continue;
        }
        L->is_macro[static_cast<size_t>(i)] =
            (L->w[static_cast<size_t>(i)] + 1e-12 >= s_min &&
             L->h[static_cast<size_t>(i)] + 1e-12 >= s_min)
                ? 1
                : 0;
    }
}

static void window_ix_range(double x, double ww, double lo, double s, double delta,
                            int nx, int* i0, int* i1) {
    // support of B̃ is [u-δ, u+s+δ]; overlap cell [x,x+w]
    const double a = (x - lo - s - delta) / delta;
    const double b = (x + ww - lo + delta) / delta;
    *i0 = std::max(0, static_cast<int>(std::ceil(a - 1e-12)));
    *i1 = std::min(nx - 1, static_cast<int>(std::floor(b - 1e-12)));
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
        window_ix_range(x, ww, p.xl, s, d, L.nx, &x0, &x1);
        window_ix_range(y, hh, p.yl, s, d, L.ny, &y0, &y1);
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
    const ScaleLevel& L0 = p.levels[0];
    const double s = p.s_min;
    const int stride = static_cast<int>(std::lround(s / L0.delta));
    *shard_num = 0;
    *sbin_num = 0;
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

EvalReport evaluate_layout(const Layout& L_in, int num_bins, double rho_t,
                           int ignore_net_degree, int with_hierarchy) {
    Layout L = L_in;
    const double s_min = (L.xh - L.xl) / static_cast<double>(num_bins);
    mark_macros(&L, s_min);
    WindowProblem p;
    build_problem(&p, 2, L.xl, L.xh, L.yl, L.yh, s_min, rho_t, 0.0);
    SplitViews v;
    split_movable_fixed(L, &v);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> g0;
    evaluate_finest_soft_fast(p, v.cells, v.fix, &g0);
    Metrics m;
    m.A_mov = movable_area(p, v.cells.w, v.cells.h, v.cells.n);
    m.n_finest = p.levels[0].nwin;
    m.n_admitted = p.levels[0].nwin;
    const double sdim = p.levels[0].s * p.levels[0].s;
    for (double g : g0) {
        const double r = dw_relu(g) / sdim;
        m.R_prim = std::max(m.R_prim, r);
        m.R_prim_fine = m.R_prim;
        m.S_max = std::max(m.S_max, r);
    }
    // C_j weights sum to 2^dim, so coarse [g]+/s^dim cannot beat finest.
    if (with_hierarchy && p.levels[0].nwin <= 200000) {
        ResidualPack pack;
        evaluate_hierarchy_from_g0(p, g0, &pack);
        const Metrics full = compute_metrics(p, v.cells, v.fix, pack);
        m.R_prim = full.R_prim;
        m.n_admitted = full.n_admitted;
    }
    double shard = 0;
    double sbin = 0;
    evaluate_hard_bin_fast(p, v.cells, v.fix, &shard, &sbin, g0);
    const double A = (m.A_mov > 1e-30) ? m.A_mov : 1.0;
    m.S_hard = shard / A;
    m.S_bin = sbin / A;
    const auto t1 = std::chrono::steady_clock::now();
    EvalReport r;
    r.metrics = m;
    r.hpwl = hpwl_of(L, ignore_net_degree);
    r.hpwl_all = hpwl_of(L, 0);
    r.ignore_net_degree = ignore_net_degree;
    r.num_bins = num_bins;
    r.s_min = s_min;
    r.rho_t = rho_t;
    r.eval_seconds = std::chrono::duration<double>(t1 - t0).count();
    r.n_movable = L.n_movable;
    r.n_fixed = L.n_fixed;
    r.n_net = static_cast<int>(L.nets.size());
    return r;
}

static void project_layout_box(Layout* L) {
    for (int i = 0; i < L->n_node; ++i) {
        if (L->is_fixed[static_cast<size_t>(i)]) {
            continue;
        }
        const double xmax = L->xh - L->w[static_cast<size_t>(i)];
        const double ymax = L->yh - L->h[static_cast<size_t>(i)];
        L->x[static_cast<size_t>(i)] = std::min(std::max(L->x[static_cast<size_t>(i)], L->xl), xmax);
        L->y[static_cast<size_t>(i)] = std::min(std::max(L->y[static_cast<size_t>(i)], L->yl), ymax);
    }
}

void spread_init(Layout* L) {
    int k = 0;
    for (int i = 0; i < L->n_node; ++i) {
        if (L->is_fixed[static_cast<size_t>(i)]) {
            continue;
        }
        ++k;
    }
    const int cols = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(k)))));
    int t = 0;
    for (int i = 0; i < L->n_node; ++i) {
        if (L->is_fixed[static_cast<size_t>(i)]) {
            continue;
        }
        const int cx = t % cols;
        const int cy = t / cols;
        const double ww = L->w[static_cast<size_t>(i)];
        const double hh = L->h[static_cast<size_t>(i)];
        const double gx = (L->xh - L->xl - ww) / static_cast<double>(std::max(cols, 1));
        const double gy = (L->yh - L->yl - hh) / static_cast<double>(std::max(cols, 1));
        // Pack from the far corner so a lower-left terminal (simple.o8) is free.
        L->x[static_cast<size_t>(i)] =
            L->xh - ww - (static_cast<double>(cx) + 0.05) * std::max(gx, 0.0);
        L->y[static_cast<size_t>(i)] =
            L->yh - hh - (static_cast<double>(cy) + 0.05) * std::max(gy, 0.0);
        ++t;
    }
    project_layout_box(L);
}

void pile_init(Layout* L) {
    const double cx = 0.5 * (L->xl + L->xh);
    const double cy = 0.5 * (L->yl + L->yh);
    for (int i = 0; i < L->n_node; ++i) {
        if (L->is_fixed[static_cast<size_t>(i)]) {
            continue;
        }
        L->x[static_cast<size_t>(i)] = cx - 0.5 * L->w[static_cast<size_t>(i)] + 0.2 * static_cast<double>(i);
        L->y[static_cast<size_t>(i)] = cy - 0.5 * L->h[static_cast<size_t>(i)] + 0.15 * static_cast<double>(i);
    }
    project_layout_box(L);
}

static double rms_movable(const Layout& L, const std::vector<double>& gx,
                          const std::vector<double>& gy) {
    double s = 0;
    int n = 0;
    for (int i = 0; i < L.n_node; ++i) {
        if (L.is_fixed[static_cast<size_t>(i)]) {
            continue;
        }
        const double ax = gx[static_cast<size_t>(i)];
        const double ay = gy[static_cast<size_t>(i)];
        s += ax * ax + ay * ay;
        ++n;
    }
    if (n == 0) {
        return 0;
    }
    return std::sqrt(s / static_cast<double>(n));
}

static Metrics layout_metrics(const WindowProblem& p, Layout* L) {
    SplitViews v;
    split_movable_fixed(*L, &v);
    ResidualPack pack;
    evaluate_hierarchy(p, v.cells, v.fix, &pack);
    return compute_metrics(p, v.cells, v.fix, pack);
}

AlmResult run_alm_hpwl(Layout* L, int num_bins, double rho_t, const AlmKnobs& k) {
    const double s_min = (L->xh - L->xl) / static_cast<double>(num_bins);
    mark_macros(L, s_min);
    WindowProblem p;
    build_problem(&p, 2, L->xl, L->xh, L->yl, L->yh, s_min, rho_t, 0.0);
    if (!k.multi_scale && p.nscale > 1) {
        p.nscale = 1;
    }
    if (k.pile) {
        pile_init(L);
    } else {
        spread_init(L);
    }
    std::vector<int> mov;
    mov.reserve(static_cast<size_t>(L->n_movable));
    for (int i = 0; i < L->n_node; ++i) {
        if (!L->is_fixed[static_cast<size_t>(i)]) {
            mov.push_back(i);
        }
    }
    std::sort(mov.begin(), mov.end(), [&](int a, int b) {
        return L->w[static_cast<size_t>(a)] * L->h[static_cast<size_t>(a)] >
               L->w[static_cast<size_t>(b)] * L->h[static_cast<size_t>(b)];
    });

    std::vector<std::vector<double>> nu(static_cast<size_t>(p.nscale));
    for (int j = 0; j < p.nscale; ++j) {
        nu[static_cast<size_t>(j)].assign(static_cast<size_t>(p.levels[j].nwin), 0.0);
    }
    double sigma0 = k.sigma0;
    int stall = 0;
    double prev_R = 1e300;
    AlmResult r;
    r.mode = k.multi_scale ? "multi-hpwl" : "single-hpwl";
    for (int outer = 0; outer < k.max_outer; ++outer) {
        Metrics met = layout_metrics(p, L);
        r.R_prim = met.R_prim;
        r.iters = outer;
        r.wl = hpwl_of(*L, k.ignore_net_degree);
        if (k.verbose && (outer < 8 || outer % 10 == 0)) {
            std::printf("  alm outer=%d R_prim=%.4e S_hard=%.4e HPWL=%.4g sigma0=%.3g\n",
                        outer, met.R_prim, met.S_hard, r.wl, sigma0);
        }
        if (met.R_prim <= k.stop) {
            r.stopped = 1;
            return r;
        }
        if (met.R_prim > 0.98 * prev_R) {
            ++stall;
            if (stall >= 5) {
                sigma0 *= 1.8;
                stall = 0;
            }
        } else {
            stall = 0;
        }
        prev_R = met.R_prim;

        for (int inner = 0; inner < k.inner_steps; ++inner) {
            // Gauss–Seidel: refresh grads after each cell so a stack can peel.
            for (int id : mov) {
                SplitViews v;
                split_movable_fixed(*L, &v);
                GradPack gp;
                ResidualPack pk;
                phr_value_and_grad(p, v.cells, v.fix, nu, sigma0, &gp, &pk);
                std::vector<double> gwl_x;
                std::vector<double> gwl_y;
                double wl = 0;
                hpwl_subgrad(*L, L->x, L->y, k.ignore_net_degree, &gwl_x, &gwl_y, &wl);
                std::vector<double> actmax;
                act_true_max_per_cell(p, v.cells, pk, nu, sigma0, &actmax);
                std::vector<double> gden_x(static_cast<size_t>(L->n_node), 0.0);
                std::vector<double> gden_y(static_cast<size_t>(L->n_node), 0.0);
                int mi = 0;
                for (int t = 0; t < L->n_node; ++t) {
                    if (L->is_fixed[static_cast<size_t>(t)]) {
                        continue;
                    }
                    gden_x[static_cast<size_t>(t)] = gp.gx[static_cast<size_t>(mi)];
                    gden_y[static_cast<size_t>(t)] = gp.gy[static_cast<size_t>(mi)];
                    ++mi;
                }
                const double den_rms = rms_movable(*L, gden_x, gden_y);
                const double wl_rms = rms_movable(*L, gwl_x, gwl_y);
                const double damp = (met.R_prim > 1e-3) ? k.wl_damp_when_viol : 1.0;
                const double wscale =
                    k.wl_weight * damp * den_rms / (wl_rms + 1e-12);
                double mean_act = 0;
                for (double a : actmax) {
                    mean_act += a;
                }
                if (!actmax.empty()) {
                    mean_act /= static_cast<double>(actmax.size());
                }
                int mov_i = 0;
                for (int t = 0; t < L->n_node; ++t) {
                    if (L->is_fixed[static_cast<size_t>(t)]) {
                        continue;
                    }
                    if (t == id) {
                        break;
                    }
                    ++mov_i;
                }
                const double act = (mov_i < static_cast<int>(actmax.size()))
                                       ? std::max(actmax[static_cast<size_t>(mov_i)], 0.0)
                                       : 0.0;
                const double P = (1.0 + act) / (1.0 + mean_act);
                double dx = (wscale * gwl_x[static_cast<size_t>(id)] +
                             gden_x[static_cast<size_t>(id)]) /
                            P;
                double dy = (wscale * gwl_y[static_cast<size_t>(id)] +
                             gden_y[static_cast<size_t>(id)]) /
                            P;
                const double nrm = std::hypot(dx, dy);
                if (nrm < 1e-16) {
                    continue;
                }
                const double x0 = L->x[static_cast<size_t>(id)];
                const double y0 = L->y[static_cast<size_t>(id)];
                double alpha = k.step_frac * s_min / nrm;
                bool took = false;
                const double R0 = layout_metrics(p, L).R_prim;
                for (int ls = 0; ls < 8; ++ls) {
                    L->x[static_cast<size_t>(id)] = x0 - alpha * dx;
                    L->y[static_cast<size_t>(id)] = y0 - alpha * dy;
                    project_layout_box(L);
                    const double R1 = layout_metrics(p, L).R_prim;
                    if (R1 <= R0 * (1.0 + 1e-8)) {
                        took = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                if (!took) {
                    L->x[static_cast<size_t>(id)] = x0;
                    L->y[static_cast<size_t>(id)] = y0;
                }
            }
        }

        SplitViews v2;
        split_movable_fixed(*L, &v2);
        ResidualPack pack2;
        evaluate_hierarchy(p, v2.cells, v2.fix, &pack2);
        for (int j = 0; j < p.nscale; ++j) {
            const double sigma = sigma_of_level(p, j, sigma0);
            const double nu_max =
                1e6 * (p.levels[j].s / p.s_min) * (p.levels[j].s / p.s_min);
            for (int i = 0; i < p.levels[j].nwin; ++i) {
                int ix = 0;
                int iy = 0;
                unflatten(i, p.levels[j].nx, p.levels[j].ny, p.dim, &ix, &iy);
                if (!is_admitted_window(p, j, ix, iy)) {
                    nu[static_cast<size_t>(j)][static_cast<size_t>(i)] = 0;
                    continue;
                }
                double val = nu[static_cast<size_t>(j)][static_cast<size_t>(i)] +
                             sigma * pack2.g[static_cast<size_t>(j)][static_cast<size_t>(i)];
                val = dw_relu(val);
                nu[static_cast<size_t>(j)][static_cast<size_t>(i)] = std::min(val, nu_max);
            }
        }
    }
    Metrics last = layout_metrics(p, L);
    r.R_prim = last.R_prim;
    r.iters = k.max_outer;
    r.wl = hpwl_of(*L, k.ignore_net_degree);
    return r;
}

}  // namespace density_window
}  // namespace dreamplace
