/**
 * CUDA kernel for STWL 2-pin edge Moreau envelope (Phase 4 F1).
 *
 * For each tree edge (a, b), computes the Moreau prox for x and y axes
 * independently.  For pin endpoints, uses pin_pos + lam/rho_e as the
 * shifted coordinate.  For Steiner endpoints (frozen), uses the stored
 * coordinate with zero lambda.
 *
 * Output:
 *   rho_d_x / rho_d_y  -- accumulated rho_e * d per real pin (atomicAdd)
 *   partial_wl          -- per-edge WL contribution
 *
 * Backward: grad_pin = scale * rho_d (already rho-weighted, so no rho factor
 * in the Python backward).
 */

#include "utility/src/utils.cuh"

DREAMPLACE_BEGIN_NAMESPACE

/// Two-pin prox for a single axis.
/// z_a, z_b are the shifted pin/Steiner coordinates.
/// tau = weight / rho_e.
template <typename T>
__device__ inline void two_pin_prox_axis(T za, T zb, T tau,
                                          T* da, T* db, T* span) {
    T diff      = za - zb;
    T abs_diff  = diff >= T(0) ? diff : -diff;
    T half_abs  = abs_diff * T(0.5);
    if (tau >= half_abs) {
        // Full collapse: prox point = mean
        *da   = diff * T(0.5);    // za - (za+zb)/2
        *db   = -diff * T(0.5);   // zb - (za+zb)/2
        *span = T(0);
    } else {
        // Partial: lower pin pushed up by tau, upper pushed down by tau
        T sign = diff >= T(0) ? T(1) : T(-1);
        *da   = sign * tau;
        *db   = -sign * tau;
        *span = abs_diff - T(2) * tau;
    }
}

template <typename T>
__global__ void stwlEdgeMoreauKernel(
    const T*             __restrict__ pin_x,    // pin_pos x-half [num_pins]
    const T*             __restrict__ pin_y,    // pin_pos y-half
    const T*             __restrict__ lam_x,    // lambda x-half [num_pins]
    const T*             __restrict__ lam_y,    // lambda y-half
    const int*           __restrict__ edge_pa,  // [num_edges], -1 = Steiner
    const int*           __restrict__ edge_pb,
    const T*             __restrict__ edge_sx,  // frozen Steiner x for A side
    const T*             __restrict__ edge_sy,
    const T*             __restrict__ edge_tx,  // frozen Steiner x for B side
    const T*             __restrict__ edge_ty,
    const unsigned char* __restrict__ edge_isa, // 1 if A is Steiner
    const unsigned char* __restrict__ edge_isb, // 1 if B is Steiner
    const T*             __restrict__ edge_w,   // per-edge net weight
    const T*             __restrict__ edge_rho, // per-edge rho_e
    int                  num_edges,
    T*                   rho_d_x,              // output [num_pins], atomicAdd
    T*                   rho_d_y,
    T*                   partial_wl            // output [num_edges]
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_edges) return;

    T rho_e = edge_rho[e];
    T w     = edge_w[e];
    T tau   = w / rho_e;

    int pa   = edge_pa[e];
    int pb   = edge_pb[e];
    bool isa = (bool)edge_isa[e];
    bool isb = (bool)edge_isb[e];

    // -- X axis --
    T xa = isa ? edge_sx[e] : (pin_x[pa] + lam_x[pa] / rho_e);
    T xb = isb ? edge_tx[e] : (pin_x[pb] + lam_x[pb] / rho_e);
    T da_x, db_x, span_x;
    two_pin_prox_axis(xa, xb, tau, &da_x, &db_x, &span_x);
    T d2_x   = da_x * da_x + db_x * db_x;
    T lsq_x  = T(0);
    if (!isa) lsq_x += lam_x[pa] * lam_x[pa];
    if (!isb) lsq_x += lam_x[pb] * lam_x[pb];

    // -- Y axis --
    T ya = isa ? edge_sy[e] : (pin_y[pa] + lam_y[pa] / rho_e);
    T yb = isb ? edge_ty[e] : (pin_y[pb] + lam_y[pb] / rho_e);
    T da_y, db_y, span_y;
    two_pin_prox_axis(ya, yb, tau, &da_y, &db_y, &span_y);
    T d2_y   = da_y * da_y + db_y * db_y;
    T lsq_y  = T(0);
    if (!isa) lsq_y += lam_y[pa] * lam_y[pa];
    if (!isb) lsq_y += lam_y[pb] * lam_y[pb];

    // Scatter rho_e * d to real (non-Steiner) pins.
    if (!isa) {
        atomicAdd(&rho_d_x[pa], rho_e * da_x);
        atomicAdd(&rho_d_y[pa], rho_e * da_y);
    }
    if (!isb) {
        atomicAdd(&rho_d_x[pb], rho_e * db_x);
        atomicAdd(&rho_d_y[pb], rho_e * db_y);
    }

    // Moreau envelope energy for this edge (x + y):
    //   w * span + 0.5 * rho_e * ||d||^2 - ||lam||^2 / (2 * rho_e)
    partial_wl[e] =
        w * span_x + T(0.5) * rho_e * d2_x - lsq_x / (T(2) * rho_e) +
        w * span_y + T(0.5) * rho_e * d2_y - lsq_y / (T(2) * rho_e);
}

template <typename T>
int stwlEdgeMoreauCudaLauncher(
    const T*             pin_x,   const T*             pin_y,
    const T*             lam_x,   const T*             lam_y,
    const int*           edge_pa, const int*           edge_pb,
    const T*             edge_sx, const T*             edge_sy,
    const T*             edge_tx, const T*             edge_ty,
    const unsigned char* edge_isa, const unsigned char* edge_isb,
    const T*             edge_w,  const T*             edge_rho,
    int num_edges, int block_size,
    T* rho_d_x, T* rho_d_y, T* partial_wl) {
    if (num_edges <= 0) return 0;
    int grid = (num_edges + block_size - 1) / block_size;
    stwlEdgeMoreauKernel<T><<<grid, block_size>>>(
        pin_x, pin_y, lam_x, lam_y,
        edge_pa, edge_pb,
        edge_sx, edge_sy, edge_tx, edge_ty,
        edge_isa, edge_isb,
        edge_w, edge_rho,
        num_edges,
        rho_d_x, rho_d_y, partial_wl);
    return 0;
}

#define REGISTER_STWL_EDGE_LAUNCHER(T)                                     \
  template int stwlEdgeMoreauCudaLauncher<T>(                              \
      const T*, const T*, const T*, const T*, const int*, const int*,      \
      const T*, const T*, const T*, const T*,                              \
      const unsigned char*, const unsigned char*,                           \
      const T*, const T*, int, int, T*, T*, T*);

REGISTER_STWL_EDGE_LAUNCHER(float);
REGISTER_STWL_EDGE_LAUNCHER(double);

DREAMPLACE_END_NAMESPACE
