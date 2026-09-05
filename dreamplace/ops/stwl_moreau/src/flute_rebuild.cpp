/**
 * FLUTE tree builder for STWL Moreau (Phase 4 F1).
 *
 * For each eligible net (4 <= deg <= stwl_kmax, net_mask active),
 * calls flute::flute() on CPU and extracts the edge list for the 2-pin
 * Moreau envelope.  Returns 10 CPU tensors:
 *
 *   edge_pin_a  [int32]  global pin index for endpoint A (-1 = Steiner)
 *   edge_pin_b  [int32]  global pin index for endpoint B (-1 = Steiner)
 *   edge_sx     [float]  frozen A-Steiner x-coord (unused if A is pin)
 *   edge_sy     [float]  frozen A-Steiner y-coord
 *   edge_tx     [float]  frozen B-Steiner x-coord (unused if B is pin)
 *   edge_ty     [float]  frozen B-Steiner y-coord
 *   edge_isa    [uint8]  1 if A is a Steiner node
 *   edge_isb    [uint8]  1 if B is a Steiner node
 *   edge_w      [float]  net weight for this edge
 *   edge_rho    [float]  rho_net for this edge
 *
 * All tensors have length == number of extracted edges.
 * Pin positions are assumed to be float32, layout [x0..xN, y0..yN].
 */

#include <flute.hpp>
#include "utility/src/torch.h"
#include "utility/src/utils.h"
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

DREAMPLACE_BEGIN_NAMESPACE

/// Scale factor: multiply float coords by this to get FLUTE int coords.
/// 1e4 gives ~0.1 placement-unit precision, safe for degree-9 nets.
static constexpr int STWL_FLUTE_SCALE = 10000;
static constexpr int STWL_FLUTE_ACCURACY = 8;  // same as timing op

std::vector<at::Tensor> flute_rebuild(
    at::Tensor pin_pos,        // CPU float32, [2*num_pins] x-then-y
    at::Tensor flat_netpin,    // CPU int32,   [num_netpins]
    at::Tensor netpin_start,   // CPU int32,   [num_nets+1]
    at::Tensor net_mask,       // CPU uint8,   [num_nets]
    at::Tensor stwl_eligible,  // CPU bool,    [num_nets]
    at::Tensor net_weights,    // CPU float32, [num_nets]
    at::Tensor rho_net,        // CPU float32, [num_nets]
    const std::string& powv_path,
    const std::string& post_path) {
    CHECK_FLAT_CPU(pin_pos);
    CHECK_CONTIGUOUS(pin_pos);
    CHECK_FLAT_CPU(flat_netpin);
    CHECK_CONTIGUOUS(flat_netpin);
    CHECK_FLAT_CPU(netpin_start);
    CHECK_CONTIGUOUS(netpin_start);
    CHECK_FLAT_CPU(net_mask);
    CHECK_CONTIGUOUS(net_mask);
    CHECK_FLAT_CPU(stwl_eligible);
    CHECK_CONTIGUOUS(stwl_eligible);
    CHECK_FLAT_CPU(net_weights);
    CHECK_CONTIGUOUS(net_weights);
    CHECK_FLAT_CPU(rho_net);
    CHECK_CONTIGUOUS(rho_net);
    AT_ASSERTM(pin_pos.scalar_type() == at::ScalarType::Float,
               "pin_pos must be float32");

    // readLUT has an internal once-guard (static bool LUTread).
    flute::readLUT(powv_path.c_str(), post_path.c_str());

    int num_nets = (int)netpin_start.numel() - 1;
    int num_pins = (int)pin_pos.numel() / 2;

    const float* px = pin_pos.data_ptr<float>();
    const float* py = px + num_pins;
    const int*   fnp  = flat_netpin.data_ptr<int>();
    const int*   nps  = netpin_start.data_ptr<int>();
    const unsigned char* nm   = net_mask.data_ptr<unsigned char>();
    const unsigned char* se   = stwl_eligible.data_ptr<unsigned char>();
    const float* nw   = net_weights.data_ptr<float>();
    const float* rn   = rho_net.data_ptr<float>();

    // Reserve generously: a degree-9 net has at most 15 edges (2*9-3=15).
    std::vector<int>     out_pa, out_pb;
    std::vector<float>   out_sx, out_sy, out_tx, out_ty;
    std::vector<uint8_t> out_isa, out_isb;
    std::vector<float>   out_w, out_rho;

    std::vector<flute::DType> vx_buf, vy_buf;

    for (int e = 0; e < num_nets; ++e) {
        if (!nm[e] || !((bool)se[e])) continue;
        int begin = nps[e];
        int end   = nps[e + 1];
        int d     = end - begin;
        if (d < 2) continue;

        // Build integer coordinate arrays.
        vx_buf.resize(d);
        vy_buf.resize(d);
        for (int j = 0; j < d; ++j) {
            int gpin = fnp[begin + j];
            vx_buf[j] = static_cast<flute::DType>(
                std::lround(px[gpin] * STWL_FLUTE_SCALE));
            vy_buf[j] = static_cast<flute::DType>(
                std::lround(py[gpin] * STWL_FLUTE_SCALE));
        }

        flute::Tree t =
            flute::flute(d, vx_buf.data(), vy_buf.data(), STWL_FLUTE_ACCURACY);

        float w_e = nw[e];
        float r_e = rn[e];

        // Iterate over branches.  The loop bound `2*t.deg - 2` is consistent
        // with the timing op in DREAMPlace (see timing_cpp.cpp).
        // Each branch bid defines the directed edge bid -> t.branch[bid].n.
        // The root node (self-loop) and degenerate (same-coord) edges are skipped.
        int n_iter = 2 * t.deg - 2;
        for (int bid = 0; bid < n_iter; ++bid) {
            int nid = t.branch[bid].n;
            if (bid == nid) continue;  // self-loop (root)

            flute::DType ax = t.branch[bid].x, ay = t.branch[bid].y;
            flute::DType bx = t.branch[nid].x, by = t.branch[nid].y;
            if (ax == bx && ay == by) continue;  // degenerate / zero-length

            bool a_is_pin = (bid < d);
            bool b_is_pin = (nid < d);

            int pa = a_is_pin ? fnp[begin + bid] : -1;
            int pb = b_is_pin ? fnp[begin + nid] : -1;

            // Convert FLUTE integer coords back to placement units.
            float sa_x = static_cast<float>(ax) / STWL_FLUTE_SCALE;
            float sa_y = static_cast<float>(ay) / STWL_FLUTE_SCALE;
            float sb_x = static_cast<float>(bx) / STWL_FLUTE_SCALE;
            float sb_y = static_cast<float>(by) / STWL_FLUTE_SCALE;

            out_pa.push_back(pa);
            out_pb.push_back(pb);
            out_sx.push_back(sa_x);
            out_sy.push_back(sa_y);
            out_tx.push_back(sb_x);
            out_ty.push_back(sb_y);
            out_isa.push_back(static_cast<uint8_t>(!a_is_pin));
            out_isb.push_back(static_cast<uint8_t>(!b_is_pin));
            out_w.push_back(w_e);
            out_rho.push_back(r_e);
        }

        if (t.branch) {
            free(t.branch);
            t.branch = nullptr;
        }
    }

    long ne = static_cast<long>(out_pa.size());
    auto opts_i = at::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    auto opts_f = at::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    auto opts_b = at::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);

    auto make_int = [&](const std::vector<int>& v) -> at::Tensor {
        auto t = at::empty({(long)v.size()}, opts_i);
        std::copy(v.begin(), v.end(), t.data_ptr<int>());
        return t;
    };
    auto make_float = [&](const std::vector<float>& v) -> at::Tensor {
        auto t = at::empty({(long)v.size()}, opts_f);
        std::copy(v.begin(), v.end(), t.data_ptr<float>());
        return t;
    };
    auto make_byte = [&](const std::vector<uint8_t>& v) -> at::Tensor {
        auto t = at::empty({(long)v.size()}, opts_b);
        std::copy(v.begin(), v.end(), t.data_ptr<uint8_t>());
        return t;
    };

    return {
        make_int(out_pa),    // 0: edge_pin_a
        make_int(out_pb),    // 1: edge_pin_b
        make_float(out_sx),  // 2: edge_steiner_a_x
        make_float(out_sy),  // 3: edge_steiner_a_y
        make_float(out_tx),  // 4: edge_steiner_b_x
        make_float(out_ty),  // 5: edge_steiner_b_y
        make_byte(out_isa),  // 6: edge_is_steiner_a
        make_byte(out_isb),  // 7: edge_is_steiner_b
        make_float(out_w),   // 8: edge_weight
        make_float(out_rho), // 9: edge_rho
    };
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flute_rebuild", &DREAMPLACE_NAMESPACE::flute_rebuild,
          "FLUTE Steiner tree rebuild for STWL Moreau (CPU)");
}
