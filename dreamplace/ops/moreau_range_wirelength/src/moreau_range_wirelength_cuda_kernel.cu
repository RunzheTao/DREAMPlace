/**
 * Per-net CUDA water-fill: one block per net, shared-memory sort.
 * Degree <= 100 is guaranteed by net_mask_ignore_large_degrees.
 */
#include <cfloat>
#include "moreau_range_wirelength/src/moreau_range_wirelength_common.h"
#include "utility/src/utils.cuh"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
__global__ void moreauNetKernel(const T* pin_pos, const T* lam,
                                const int* flat_netpin, const int* netpin_start,
                                const T* rho_net, const int* rho_pin_net,
                                const T* net_weights,
                                const unsigned char* net_mask, int num_nets,
                                int num_pins, int side_k, T* d, T* rho_pin,
                                T* partial_wl) {
  int net = blockIdx.x;
  if (net >= num_nets) {
    return;
  }
  extern __shared__ unsigned char smem[];
  T* z = reinterpret_cast<T*>(smem);
  T* dloc = z + ALM_MAX_NET_DEGREE;
  T* ascending = dloc + ALM_MAX_NET_DEGREE;
  T* desc = ascending + ALM_MAX_NET_DEGREE;
  T* d_sorted = desc + ALM_MAX_NET_DEGREE;
  int* order = reinterpret_cast<int*>(d_sorted + ALM_MAX_NET_DEGREE);

  int begin = netpin_start[net];
  int end = netpin_start[net + 1];
  const T* x = pin_pos;
  const T* y = pin_pos + num_pins;
  const T* lam_x = lam;
  const T* lam_y = lam + num_pins;
  T* dx = d;
  T* dy = d + num_pins;
  T* rho_x = rho_pin;
  T* rho_y = rho_pin + num_pins;

  if (threadIdx.x == 0) {
    if (!net_mask[net] || end <= begin) {
      for (int j = begin; j < end; ++j) {
        int pin = flat_netpin[j];
        dx[pin] = 0;
        dy[pin] = 0;
        rho_x[pin] = rho_net[rho_pin_net[pin]];
        rho_y[pin] = rho_x[pin];
      }
      partial_wl[net] = 0;
    } else {
      T rho_e = rho_net[net];
      T w = net_weights[net];
      T contrib = alm_moreau::net_axis_forward(
          x, lam_x, flat_netpin, begin, end, rho_e, w, rho_net, rho_pin_net,
          dx, rho_x, z, dloc, order, ascending, desc, d_sorted, side_k);
      contrib += alm_moreau::net_axis_forward(
          y, lam_y, flat_netpin, begin, end, rho_e, w, rho_net, rho_pin_net,
          dy, rho_y, z, dloc, order, ascending, desc, d_sorted, side_k);
      partial_wl[net] = contrib;
    }
  }
}

template <typename T>
int moreauForwardCudaLauncher(const T* pin_pos, const T* lam,
                              const int* flat_netpin, const int* netpin_start,
                              const T* rho_net, const int* rho_pin_net,
                              const T* net_weights,
                              const unsigned char* net_mask, int num_nets,
                              int num_pins, int side_k, T* d, T* rho_pin,
                              T* partial_wl) {
  size_t shmem = ALM_MAX_NET_DEGREE * (5 * sizeof(T) + sizeof(int));
  moreauNetKernel<T><<<num_nets, 32, shmem>>>(
      pin_pos, lam, flat_netpin, netpin_start, rho_net, rho_pin_net,
      net_weights, net_mask, num_nets, num_pins, side_k, d, rho_pin,
      partial_wl);
  return 0;
}

#define REGISTER_MOREAU_LAUNCHER(T)                                            \
  template int moreauForwardCudaLauncher<T>(                                   \
      const T*, const T*, const int*, const int*, const T*, const int*,         \
      const T*, const unsigned char*, int, int, int, T*, T*, T*);

REGISTER_MOREAU_LAUNCHER(float);
REGISTER_MOREAU_LAUNCHER(double);

DREAMPLACE_END_NAMESPACE
