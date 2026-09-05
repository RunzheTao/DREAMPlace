/**
 * Per-net CUDA tail geometry: one block per net.
 * Degree <= 100 is guaranteed by net_mask_ignore_large_degrees.
 */
#include "alm_tail_geometry/src/alm_tail_geometry_common.h"
#include "utility/src/utils.cuh"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
__global__ void tailGeomNetKernel(
    const T* pin_pos, const int* flat_netpin, const int* netpin_start,
    const T* net_weights, const unsigned char* net_mask, const T* gamma_net,
    int num_nets, int num_pins, int mode, T alpha, int kmin, int kmax, T sigma,
    int pending, T* log_yp_x, T* log_ym_x, T* log_yp_y, T* log_ym_y,
    T* pin_grad, T* partial_wl) {
  int net = blockIdx.x;
  if (net >= num_nets || threadIdx.x != 0) {
    return;
  }
  int begin = netpin_start[net];
  int end = netpin_start[net + 1];
  if (!net_mask[net] || end <= begin) {
    partial_wl[net] = 0;
    return;
  }

  T z[ALM_MAX_NET_DEGREE];
  T zm[ALM_MAX_NET_DEGREE];
  T yp[ALM_MAX_NET_DEGREE];
  T ym[ALM_MAX_NET_DEGREE];
  T g = gamma_net[net];
  T w = net_weights[net];
  T contrib = alm_tail::axis_forward(
      pin_pos, flat_netpin, begin, end, g, w, mode, alpha, kmin, kmax, sigma,
      pending, log_yp_x, log_ym_x, pin_grad, z, zm, yp, ym);
  contrib += alm_tail::axis_forward(
      pin_pos + num_pins, flat_netpin, begin, end, g, w, mode, alpha, kmin,
      kmax, sigma, pending, log_yp_y, log_ym_y, pin_grad + num_pins, z, zm, yp,
      ym);
  partial_wl[net] = contrib;
}

template <typename T>
int tailGeomForwardCudaLauncher(const T* pin_pos, const int* flat_netpin,
                                const int* netpin_start, const T* net_weights,
                                const unsigned char* net_mask,
                                const T* gamma_net, int num_nets, int num_pins,
                                int mode, T alpha, int kmin, int kmax, T sigma,
                                int pending, T* log_yp_x, T* log_ym_x,
                                T* log_yp_y, T* log_ym_y, T* pin_grad,
                                T* partial_wl) {
  tailGeomNetKernel<T><<<num_nets, 32>>>(
      pin_pos, flat_netpin, netpin_start, net_weights, net_mask, gamma_net,
      num_nets, num_pins, mode, alpha, kmin, kmax, sigma, pending, log_yp_x,
      log_ym_x, log_yp_y, log_ym_y, pin_grad, partial_wl);
  return 0;
}

#define REGISTER_TAIL_GEOM_LAUNCHER(T)                                         \
  template int tailGeomForwardCudaLauncher<T>(                                 \
      const T*, const int*, const int*, const T*, const unsigned char*,        \
      const T*, int, int, int, T, int, int, T, int, T*, T*, T*, T*, T*, T*);

REGISTER_TAIL_GEOM_LAUNCHER(float);
REGISTER_TAIL_GEOM_LAUNCHER(double);

DREAMPLACE_END_NAMESPACE
