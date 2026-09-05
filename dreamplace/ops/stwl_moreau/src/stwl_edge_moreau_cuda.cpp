/**
 * CUDA binding for STWL 2-pin edge Moreau (Phase 4 F1).
 */
#include "utility/src/torch.h"
#include "utility/src/utils.h"
#include <algorithm>
#include <cmath>

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
int stwlEdgeMoreauCudaLauncher(
    const T* pin_x, const T* pin_y, const T* lam_x, const T* lam_y,
    const int* edge_pa, const int* edge_pb,
    const T* edge_sx, const T* edge_sy, const T* edge_tx, const T* edge_ty,
    const unsigned char* edge_isa, const unsigned char* edge_isb,
    const T* edge_w, const T* edge_rho,
    int num_edges, int block_size,
    T* rho_d_x, T* rho_d_y, T* partial_wl);

/// Forward pass.
/// pin_pos: CUDA float, [2*num_pins] (x then y layout)
/// lam:     CUDA float, [2*num_pins]
/// edge_pa/pb: CUDA int32, [num_edges], -1 means Steiner endpoint
/// edge_sx/sy: CUDA float, [num_edges], frozen Steiner A coords
/// edge_tx/ty: CUDA float, [num_edges], frozen Steiner B coords
/// edge_isa/isb: CUDA uint8, [num_edges]
/// edge_w / edge_rho: CUDA float, [num_edges]
///
/// Returns: {wl (scalar), rho_d (CUDA float, [2*num_pins])}
/// rho_d[pin] = sum_{edges containing pin}(rho_e * d_pin_from_edge)
/// This is the gradient of wl w.r.t. pin_pos (modulo a scalar factor).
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
    CHECK_FLAT_CUDA(pin_pos);
    CHECK_EVEN(pin_pos);
    CHECK_CONTIGUOUS(pin_pos);
    CHECK_FLAT_CUDA(lam);
    CHECK_CONTIGUOUS(lam);
    CHECK_FLAT_CUDA(edge_pa);
    CHECK_CONTIGUOUS(edge_pa);
    CHECK_FLAT_CUDA(edge_pb);
    CHECK_CONTIGUOUS(edge_pb);

    int num_pins  = (int)pin_pos.numel() / 2;
    int num_edges = (int)edge_pa.numel();

    at::Tensor rho_d     = at::zeros_like(pin_pos);
    at::Tensor partial_wl = at::zeros({num_edges}, pin_pos.options());

    if (num_edges > 0) {
        constexpr int BLOCK = 256;
        DREAMPLACE_DISPATCH_FLOATING_TYPES(
            pin_pos, "stwlEdgeMoreauCudaLauncher", [&] {
                stwlEdgeMoreauCudaLauncher<scalar_t>(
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
                    num_edges, BLOCK,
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
          "STWL 2-pin edge Moreau forward (CUDA)");
}
