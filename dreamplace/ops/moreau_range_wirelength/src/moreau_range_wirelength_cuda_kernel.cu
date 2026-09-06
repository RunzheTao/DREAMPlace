/**
 * Degree-bucketed CUDA water-fill.  Every net still runs the locked sequential
 * arithmetic in net_axis_forward; only independent nets are packed together.
 * Degree <= 100 is guaranteed by net_mask_ignore_large_degrees.
 */
#include <cfloat>
#include <cmath>
#include <cstdint>
#include "moreau_range_wirelength/src/moreau_range_wirelength_common.h"
#include "utility/src/utils.cuh"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
__device__ inline void moreauProcessNet(
    int net, const T* pin_pos, const T* lam, const int* flat_netpin,
    const int* netpin_start, const T* rho_net, const int* rho_pin_net,
    const T* net_weights, const unsigned char* net_mask, int num_pins,
    int side_k, T* d, T* rho_pin, T* partial_wl, T* z, T* dloc,
    int* order, T* ascending, T* desc, T* d_sorted) {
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

  if (!net_mask[net] || end <= begin) {
    partial_wl[net] = 0;
    return;
  }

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

template <typename T>
__global__ void moreauFillRhoPinKernel(const T* rho_net,
                                       const int* rho_pin_net, int num_pins,
                                       T* d, T* rho_pin) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int numel = 2 * num_pins;
  if (i < numel) {
    int pin = i < num_pins ? i : i - num_pins;
    d[i] = 0;
    rho_pin[i] = rho_net[rho_pin_net[pin]];
  }
}

template <typename T>
__global__ void moreauSmallNetKernel(
    const int* net_ids, int num_bucket_nets, const T* pin_pos, const T* lam,
    const int* flat_netpin, const int* netpin_start, const T* rho_net,
    const int* rho_pin_net, const T* net_weights,
    const unsigned char* net_mask, int num_pins, int side_k, T* d,
    T* rho_pin, T* partial_wl) {
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= num_bucket_nets) return;
  T z[8], dloc[8], ascending[8], desc[8], d_sorted[8];
  int order[8];
  moreauProcessNet(net_ids[slot], pin_pos, lam, flat_netpin, netpin_start,
                   rho_net, rho_pin_net, net_weights, net_mask, num_pins,
                   side_k, d, rho_pin, partial_wl, z, dloc, order, ascending,
                   desc, d_sorted);
}

template <typename T>
__global__ void moreauNetKernel(const T* pin_pos, const T* lam,
                                const int* flat_netpin, const int* netpin_start,
                                const T* rho_net, const int* rho_pin_net,
                                const T* net_weights,
                                const unsigned char* net_mask, int num_nets,
                                int num_pins, int side_k, T* d, T* rho_pin,
                                T* partial_wl, const int* net_ids,
                                int num_bucket_nets) {
  int slot = blockIdx.x;
  if (slot >= num_bucket_nets) return;
  // A null id list is the frozen one-block-per-net reference path used only
  // by CUDA regression tests.
  int net = net_ids ? net_ids[slot] : slot;
  extern __shared__ unsigned char smem[];
  T* z = reinterpret_cast<T*>(smem);
  T* dloc = z + ALM_MAX_NET_DEGREE;
  T* ascending = dloc + ALM_MAX_NET_DEGREE;
  T* desc = ascending + ALM_MAX_NET_DEGREE;
  T* d_sorted = desc + ALM_MAX_NET_DEGREE;
  int* order = reinterpret_cast<int*>(d_sorted + ALM_MAX_NET_DEGREE);

  if (threadIdx.x == 0) {
    moreauProcessNet(net, pin_pos, lam, flat_netpin, netpin_start, rho_net,
                     rho_pin_net, net_weights, net_mask, num_pins, side_k, d,
                     rho_pin, partial_wl, z, dloc, order, ascending, desc,
                     d_sorted);
  }
}

template <typename T>
__global__ void moreauMediumNetKernel(
    const int* net_ids, int num_bucket_nets, const T* pin_pos, const T* lam,
    const int* flat_netpin, const int* netpin_start, const T* rho_net,
    const int* rho_pin_net, const T* net_weights,
    const unsigned char* net_mask, int num_pins, int side_k, T* d,
    T* rho_pin, T* partial_wl) {
  constexpr int kDegree = 100;
  constexpr int kWarpsPerBlock = 8;
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int slot = blockIdx.x * kWarpsPerBlock + warp;
  if (lane != 0 || slot >= num_bucket_nets) return;

  extern __shared__ unsigned char smem[];
  T* values = reinterpret_cast<T*>(smem);
  int* orders = reinterpret_cast<int*>(
      values + kWarpsPerBlock * 5 * kDegree);
  T* z = values + (warp * 5 + 0) * kDegree;
  T* dloc = values + (warp * 5 + 1) * kDegree;
  T* ascending = values + (warp * 5 + 2) * kDegree;
  T* desc = values + (warp * 5 + 3) * kDegree;
  T* d_sorted = values + (warp * 5 + 4) * kDegree;
  int* order = orders + warp * kDegree;
  moreauProcessNet(net_ids[slot], pin_pos, lam, flat_netpin, netpin_start,
                   rho_net, rho_pin_net, net_weights, net_mask, num_pins,
                   side_k, d, rho_pin, partial_wl, z, dloc, order, ascending,
                   desc, d_sorted);
}

template <typename T>
int moreauForwardCudaLauncher(const T* pin_pos, const T* lam,
                              const int* flat_netpin, const int* netpin_start,
                              const T* rho_net, const int* rho_pin_net,
                              const T* net_weights,
                              const unsigned char* net_mask, int num_nets,
                              const int* small_net_ids, int num_small_nets,
                              const int* medium_net_ids, int num_medium_nets,
                              const int* large_net_ids, int num_large_nets,
                              int num_pins, int side_k, T* d, T* rho_pin,
                              T* partial_wl) {
  constexpr int kSmallThreads = 128;
  constexpr int kMediumThreads = 256;
  constexpr int kWarpsPerBlock = 8;
  constexpr int kFillThreads = 256;
  if (num_pins > 0) {
    int fill_blocks = (2 * num_pins + kFillThreads - 1) / kFillThreads;
    moreauFillRhoPinKernel<T><<<fill_blocks, kFillThreads>>>(
        rho_net, rho_pin_net, num_pins, d, rho_pin);
  }
  if (num_small_nets > 0) {
    int blocks = (num_small_nets + kSmallThreads - 1) / kSmallThreads;
    moreauSmallNetKernel<T><<<blocks, kSmallThreads>>>(
        small_net_ids, num_small_nets, pin_pos, lam, flat_netpin,
        netpin_start, rho_net, rho_pin_net, net_weights, net_mask, num_pins,
        side_k, d, rho_pin, partial_wl);
  }
  if (num_medium_nets > 0) {
    int blocks = (num_medium_nets + kWarpsPerBlock - 1) / kWarpsPerBlock;
    size_t shmem = kWarpsPerBlock * 100 * (5 * sizeof(T) + sizeof(int));
    moreauMediumNetKernel<T><<<blocks, kMediumThreads, shmem>>>(
        medium_net_ids, num_medium_nets, pin_pos, lam, flat_netpin,
        netpin_start, rho_net, rho_pin_net, net_weights, net_mask, num_pins,
        side_k, d, rho_pin, partial_wl);
  }
  if (num_large_nets > 0) {
    size_t shmem = ALM_MAX_NET_DEGREE * (5 * sizeof(T) + sizeof(int));
    moreauNetKernel<T><<<num_large_nets, 32, shmem>>>(
        pin_pos, lam, flat_netpin, netpin_start, rho_net, rho_pin_net,
        net_weights, net_mask, num_nets, num_pins, side_k, d, rho_pin,
        partial_wl, large_net_ids, num_large_nets);
  }
  return 0;
}

template <typename T>
int moreauReferenceForwardCudaLauncher(
    const T* pin_pos, const T* lam, const int* flat_netpin,
    const int* netpin_start, const T* rho_net, const int* rho_pin_net,
    const T* net_weights, const unsigned char* net_mask, int num_nets,
    int num_pins, int side_k, T* d, T* rho_pin, T* partial_wl) {
  constexpr int kFillThreads = 256;
  if (num_pins > 0) {
    int fill_blocks = (2 * num_pins + kFillThreads - 1) / kFillThreads;
    moreauFillRhoPinKernel<T><<<fill_blocks, kFillThreads>>>(
        rho_net, rho_pin_net, num_pins, d, rho_pin);
  }
  if (num_nets > 0) {
    size_t shmem = ALM_MAX_NET_DEGREE * (5 * sizeof(T) + sizeof(int));
    moreauNetKernel<T><<<num_nets, 32, shmem>>>(
        pin_pos, lam, flat_netpin, netpin_start, rho_net, rho_pin_net,
        net_weights, net_mask, num_nets, num_pins, side_k, d, rho_pin,
        partial_wl, nullptr, num_nets);
  }
  return 0;
}

template <typename T>
__global__ void moreauBackwardCudaKernel(const T* scale, const T* rho_pin,
                                         const T* d, int numel, T* grad_pin) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < numel) {
    T scaled_rho = scale[0] * rho_pin[i];
    grad_pin[i] = scaled_rho * d[i];
  }
}

template <typename T>
int moreauBackwardCudaLauncher(const T* scale, const T* rho_pin, const T* d,
                               int numel, T* grad_pin) {
  constexpr int kThreads = 256;
  if (numel > 0) {
    int blocks = (numel + kThreads - 1) / kThreads;
    moreauBackwardCudaKernel<T><<<blocks, kThreads>>>(
        scale, rho_pin, d, numel, grad_pin);
  }
  return 0;
}

__device__ inline uint64_t moreauPositiveDoubleBits(double value) {
  return static_cast<uint64_t>(__double_as_longlong(value));
}

template <typename T>
__global__ void moreauAbsmaxCudaKernel(const T* partial_wl, int num_nets,
                                       int64_t* state) {
  constexpr int kThreads = 256;
  __shared__ uint64_t max_bits[kThreads];
  int tid = threadIdx.x;
  uint64_t local_max_bits = 0;
  int stride_all = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + tid; i < num_nets;
       i += stride_all) {
    double magnitude = fabs(static_cast<double>(partial_wl[i]));
    // Positive finite IEEE-754 bit patterns are monotonically ordered.  Use
    // +Inf as a sentinel for every non-finite input so the single 8-byte D2H
    // result carries both absmax and the finite-input contract.
    uint64_t bits = isfinite(magnitude)
        ? moreauPositiveDoubleBits(magnitude)
        : UINT64_C(0x7ff0000000000000);
    local_max_bits = bits > local_max_bits ? bits : local_max_bits;
  }
  max_bits[tid] = local_max_bits;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride && max_bits[tid + stride] > max_bits[tid]) {
      max_bits[tid] = max_bits[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicMax(reinterpret_cast<unsigned long long*>(state),
              static_cast<unsigned long long>(max_bits[0]));
  }
}

template <typename T>
__global__ void moreauIntegerSumCudaKernel(const T* partial_wl, int num_nets,
                                           int64_t scale, int64_t* sum) {
  constexpr int kThreads = 256;
  __shared__ int64_t sums[kThreads];
  int tid = threadIdx.x;
  int64_t local_sum = 0;
  int stride_all = blockDim.x * gridDim.x;
  for (int i = blockIdx.x * blockDim.x + tid; i < num_nets;
       i += stride_all) {
    local_sum += static_cast<int64_t>(
        static_cast<double>(partial_wl[i]) *
        static_cast<double>(scale));
  }
  sums[tid] = local_sum;
  __syncthreads();
  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sums[tid] += sums[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(sum),
              static_cast<unsigned long long>(sums[0]));
  }
}

template <typename T>
__global__ void moreauFinalizeWlCudaKernel(const int64_t* sum, int64_t scale,
                                           T* wl) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    wl[0] = static_cast<T>(
        static_cast<double>(sum[0]) / static_cast<double>(scale));
  }
}

template <typename T>
int moreauAbsmaxCudaLauncher(const T* partial_wl, int num_nets,
                             int64_t* absmax_bits) {
  constexpr int kThreads = 256;
  int blocks = (num_nets + kThreads - 1) / kThreads;
  blocks = blocks < 256 ? blocks : 256;
  moreauAbsmaxCudaKernel<T><<<blocks, kThreads>>>(
      partial_wl, num_nets, absmax_bits);
  return 0;
}

template <typename T>
int moreauIntegerReduceCudaLauncher(const T* partial_wl, int num_nets,
                                    int64_t scale, int64_t* sum, T* wl) {
  constexpr int kThreads = 256;
  int blocks = (num_nets + kThreads - 1) / kThreads;
  blocks = blocks < 256 ? blocks : 256;
  moreauIntegerSumCudaKernel<T><<<blocks, kThreads>>>(
      partial_wl, num_nets, scale, sum);
  moreauFinalizeWlCudaKernel<T><<<1, 1>>>(sum, scale, wl);
  return 0;
}

#define REGISTER_MOREAU_LAUNCHER(T)                                            \
  template int moreauForwardCudaLauncher<T>(                                   \
      const T*, const T*, const int*, const int*, const T*, const int*,         \
      const T*, const unsigned char*, int, const int*, int, const int*, int,     \
      const int*, int, int, int, T*, T*, T*);

REGISTER_MOREAU_LAUNCHER(float);
REGISTER_MOREAU_LAUNCHER(double);

#define REGISTER_MOREAU_REFERENCE_LAUNCHER(T)                                  \
  template int moreauReferenceForwardCudaLauncher<T>(                          \
      const T*, const T*, const int*, const int*, const T*, const int*,         \
      const T*, const unsigned char*, int, int, int, T*, T*, T*);

REGISTER_MOREAU_REFERENCE_LAUNCHER(float);
REGISTER_MOREAU_REFERENCE_LAUNCHER(double);

#define REGISTER_MOREAU_BACKWARD_LAUNCHER(T)                                   \
  template int moreauBackwardCudaLauncher<T>(                                  \
      const T*, const T*, const T*, int, T*);

REGISTER_MOREAU_BACKWARD_LAUNCHER(float);
REGISTER_MOREAU_BACKWARD_LAUNCHER(double);

#define REGISTER_MOREAU_REDUCTION_LAUNCHERS(T)                                 \
  template int moreauAbsmaxCudaLauncher<T>(                                    \
      const T*, int, int64_t*);                                                 \
  template int moreauIntegerReduceCudaLauncher<T>(                             \
      const T*, int, int64_t, int64_t*, T*);

REGISTER_MOREAU_REDUCTION_LAUNCHERS(float);
REGISTER_MOREAU_REDUCTION_LAUNCHERS(double);

DREAMPLACE_END_NAMESPACE
