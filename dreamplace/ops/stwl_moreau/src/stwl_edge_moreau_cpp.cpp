/**
 * CPU fallback for STWL 2-pin edge Moreau (Phase 4 F1).
 * Same contract as the CUDA version.
 */
#include "utility/src/torch.h"
#include "utility/src/utils.h"
#include <cmath>

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
static inline void two_pin_prox_axis(T za, T zb, T tau,
                                      T& da, T& db, T& span) {
    T diff     = za - zb;
    T abs_diff = diff >= T(0) ? diff : -diff;
    T half_abs = abs_diff * T(0.5);
    if (tau >= half_abs) {
        da   = diff * T(0.5);
        db   = -diff * T(0.5);
        span = T(0);
    } else {
        T sign = diff >= T(0) ? T(1) : T(-1);
        da   = sign * tau;
        db   = -sign * tau;
        span = abs_diff - T(2) * tau;
    }
}

template <typename T>
void stwlEdgeMoreauCpuLauncher(
    const T*             pin_x,   const T*             pin_y,
    const T*             lam_x,   const T*             lam_y,
    const int*           edge_pa, const int*           edge_pb,
    const T*             edge_sx, const T*             edge_sy,
    const T*             edge_tx, const T*             edge_ty,
    const unsigned char* edge_isa, const unsigned char* edge_isb,
    const T*             edge_w,  const T*             edge_rho,
    int num_edges, int /*num_threads*/,
    T* rho_d_x, T* rho_d_y, T* partial_wl) {
    for (int e = 0; e < num_edges; ++e) {
        T rho_e = edge_rho[e];
        T w     = edge_w[e];
        T tau   = w / rho_e;

        int  pa  = edge_pa[e];
        int  pb  = edge_pb[e];
        bool isa = (bool)edge_isa[e];
        bool isb = (bool)edge_isb[e];

        // X axis
        T xa = isa ? edge_sx[e] : (pin_x[pa] + lam_x[pa] / rho_e);
        T xb = isb ? edge_tx[e] : (pin_x[pb] + lam_x[pb] / rho_e);
        T da_x, db_x, span_x;
        two_pin_prox_axis(xa, xb, tau, da_x, db_x, span_x);
        T d2_x  = da_x * da_x + db_x * db_x;
        T lsq_x = T(0);
        if (!isa) lsq_x += lam_x[pa] * lam_x[pa];
        if (!isb) lsq_x += lam_x[pb] * lam_x[pb];

        // Y axis
        T ya = isa ? edge_sy[e] : (pin_y[pa] + lam_y[pa] / rho_e);
        T yb = isb ? edge_ty[e] : (pin_y[pb] + lam_y[pb] / rho_e);
        T da_y, db_y, span_y;
        two_pin_prox_axis(ya, yb, tau, da_y, db_y, span_y);
        T d2_y  = da_y * da_y + db_y * db_y;
        T lsq_y = T(0);
        if (!isa) lsq_y += lam_y[pa] * lam_y[pa];
        if (!isb) lsq_y += lam_y[pb] * lam_y[pb];

        if (!isa) {
            rho_d_x[pa] += rho_e * da_x;
            rho_d_y[pa] += rho_e * da_y;
        }
        if (!isb) {
            rho_d_x[pb] += rho_e * db_x;
            rho_d_y[pb] += rho_e * db_y;
        }

        partial_wl[e] =
            w * span_x + T(0.5) * rho_e * d2_x - lsq_x / (T(2) * rho_e) +
            w * span_y + T(0.5) * rho_e * d2_y - lsq_y / (T(2) * rho_e);
    }
}

std::vector<at::Tensor> stwl_edge_moreau_forward(
    at::Tensor pin_pos,
    at::Tensor lam,
    at::Tensor edge_pa,
    at::Tensor edge_pb,
    at::Tensor edge_sx, at::Tensor edge_sy,
    at::Tensor edge_tx, at::Tensor edge_ty,
    at::Tensor edge_isa, at::Tensor edge_isb,
    at::Tensor edge_w,
    at::Tensor edge_rho) {
    CHECK_FLAT_CPU(pin_pos);
    CHECK_EVEN(pin_pos);
    CHECK_CONTIGUOUS(pin_pos);
    CHECK_FLAT_CPU(lam);
    CHECK_CONTIGUOUS(lam);

    int num_pins  = (int)pin_pos.numel() / 2;
    int num_edges = (int)edge_pa.numel();

    at::Tensor rho_d     = at::zeros_like(pin_pos);
    at::Tensor partial_wl = at::zeros({num_edges}, pin_pos.options());

    if (num_edges > 0) {
        DREAMPLACE_DISPATCH_FLOATING_TYPES(
            pin_pos, "stwlEdgeMoreauCpuLauncher", [&] {
                stwlEdgeMoreauCpuLauncher<scalar_t>(
                    DREAMPLACE_TENSOR_DATA_PTR(pin_pos, scalar_t),
                    DREAMPLACE_TENSOR_DATA_PTR(pin_pos, scalar_t) + num_pins,
                    DREAMPLACE_TENSOR_DATA_PTR(lam, scalar_t),
                    DREAMPLACE_TENSOR_DATA_PTR(lam, scalar_t) + num_pins,
                    DREAMPLACE_TENSOR_DATA_PTR(edge_pa, int),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_pb, int),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_sx, scalar_t),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_sy, scalar_t),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_tx, scalar_t),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_ty, scalar_t),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_isa, unsigned char),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_isb, unsigned char),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_w, scalar_t),
                    DREAMPLACE_TENSOR_DATA_PTR(edge_rho, scalar_t),
                    num_edges, 1,
                    DREAMPLACE_TENSOR_DATA_PTR(rho_d, scalar_t),
                    DREAMPLACE_TENSOR_DATA_PTR(rho_d, scalar_t) + num_pins,
                    DREAMPLACE_TENSOR_DATA_PTR(partial_wl, scalar_t));
            });
    }

    at::Tensor wl = partial_wl.sum();
    return {wl, rho_d};
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &DREAMPLACE_NAMESPACE::stwl_edge_moreau_forward,
          "STWL 2-pin edge Moreau forward (CPU)");
}
