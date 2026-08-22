/**
 * Per-cell CUDA scatter for footprint-triangle density.
 * Deterministic path copies electric_density_map_cuda_kernel.cu
 * (unsigned long long fixed-point + AtomicAddCUDA).
 */
#include <math.h>
#include "triangle_density/src/triangle_density_common.h"
#include "utility/src/utils.cuh"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T, typename AtomicOp>
__global__ void triangleScatterKernel(
    const T* x, const T* y, const T* size_x, const T* size_y, const T* areas,
    int begin, int end, T xl, T yl, T xh, T yh, T bin_size_x, T bin_size_y,
    T r, int num_bins_x, int num_bins_y, AtomicOp atomic_add_op,
    typename AtomicOp::type* density) {
  int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= end) {
    return;
  }
  T clx = x[i] - size_x[i] * static_cast<T>(0.5);
  T chx = x[i] + size_x[i] * static_cast<T>(0.5);
  T cly = y[i] - size_y[i] * static_cast<T>(0.5);
  T chy = y[i] + size_y[i] * static_cast<T>(0.5);
  T inv_x = 1 / bin_size_x;
  T inv_y = 1 / bin_size_y;
  int ax, bx, ay, by;
  alm_density::bin_range(clx, chx, xl, r, inv_x, num_bins_x, &ax, &bx);
  alm_density::bin_range(cly, chy, yl, r, inv_y, num_bins_y, &ay, &by);
  T area = areas[i];

  for (int pass_x = 0; pass_x < 3; ++pass_x) {
    int ix_lo = 0;
    int ix_hi = 0;
    if (pass_x == 0) {
      ix_lo = 0;
      ix_hi = 1;
    } else if (pass_x == 1) {
      ix_lo = ax;
      ix_hi = bx;
    } else {
      ix_lo = (num_bins_x > 1) ? (num_bins_x - 1) : 0;
      ix_hi = ix_lo + (num_bins_x > 1 ? 1 : 0);
    }
    for (int bxi = ix_lo; bxi < ix_hi; ++bxi) {
      if (pass_x == 1 && (bxi == 0 || bxi == num_bins_x - 1)) {
        continue;
      }
      T e0x = alm_density::bin_edge(bxi, xl, bin_size_x, num_bins_x);
      T e1x = alm_density::bin_edge(bxi + 1, xl, bin_size_x, num_bins_x);
      T Wx = alm_density::bin_weight(bxi, num_bins_x, e0x, e1x, clx, chx, r);
      for (int pass_y = 0; pass_y < 3; ++pass_y) {
        int iy_lo = 0;
        int iy_hi = 0;
        if (pass_y == 0) {
          iy_lo = 0;
          iy_hi = 1;
        } else if (pass_y == 1) {
          iy_lo = ay;
          iy_hi = by;
        } else {
          iy_lo = (num_bins_y > 1) ? (num_bins_y - 1) : 0;
          iy_hi = iy_lo + (num_bins_y > 1 ? 1 : 0);
        }
        for (int byi = iy_lo; byi < iy_hi; ++byi) {
          if (pass_y == 1 && (byi == 0 || byi == num_bins_y - 1)) {
            continue;
          }
          T e0y = alm_density::bin_edge(byi, yl, bin_size_y, num_bins_y);
          T e1y = alm_density::bin_edge(byi + 1, yl, bin_size_y, num_bins_y);
          T Wy =
              alm_density::bin_weight(byi, num_bins_y, e0y, e1y, cly, chy, r);
          atomic_add_op(&density[bxi * num_bins_y + byi], area * Wx * Wy);
        }
      }
    }
  }
}

template <typename T>
__global__ void triangleForceKernel(
    const T* act, const T* x, const T* y, const T* size_x, const T* size_y,
    const T* areas, int begin, int end, T xl, T yl, T xh, T yh, T bin_size_x,
    T bin_size_y, T r, int num_bins_x, int num_bins_y, T* grad_x, T* grad_y) {
  int i = begin + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= end) {
    return;
  }
  T clx = x[i] - size_x[i] * static_cast<T>(0.5);
  T chx = x[i] + size_x[i] * static_cast<T>(0.5);
  T cly = y[i] - size_y[i] * static_cast<T>(0.5);
  T chy = y[i] + size_y[i] * static_cast<T>(0.5);
  T inv_x = 1 / bin_size_x;
  T inv_y = 1 / bin_size_y;
  int ax, bx, ay, by;
  alm_density::bin_range(clx, chx, xl, r, inv_x, num_bins_x, &ax, &bx);
  alm_density::bin_range(cly, chy, yl, r, inv_y, num_bins_y, &ay, &by);
  T area = areas[i];
  T acc_x = 0;
  T acc_y = 0;
  for (int pass_x = 0; pass_x < 3; ++pass_x) {
    int ix_lo = 0;
    int ix_hi = 0;
    if (pass_x == 0) {
      ix_lo = 0;
      ix_hi = 1;
    } else if (pass_x == 1) {
      ix_lo = ax;
      ix_hi = bx;
    } else {
      ix_lo = (num_bins_x > 1) ? (num_bins_x - 1) : 0;
      ix_hi = ix_lo + (num_bins_x > 1 ? 1 : 0);
    }
    for (int bxi = ix_lo; bxi < ix_hi; ++bxi) {
      if (pass_x == 1 && (bxi == 0 || bxi == num_bins_x - 1)) {
        continue;
      }
      T e0x = alm_density::bin_edge(bxi, xl, bin_size_x, num_bins_x);
      T e1x = alm_density::bin_edge(bxi + 1, xl, bin_size_x, num_bins_x);
      T Wx = alm_density::bin_weight(bxi, num_bins_x, e0x, e1x, clx, chx, r);
      T dWx = alm_density::dW_dcenter(bxi, num_bins_x, e0x, e1x, clx, chx, r);
      for (int pass_y = 0; pass_y < 3; ++pass_y) {
        int iy_lo = 0;
        int iy_hi = 0;
        if (pass_y == 0) {
          iy_lo = 0;
          iy_hi = 1;
        } else if (pass_y == 1) {
          iy_lo = ay;
          iy_hi = by;
        } else {
          iy_lo = (num_bins_y > 1) ? (num_bins_y - 1) : 0;
          iy_hi = iy_lo + (num_bins_y > 1 ? 1 : 0);
        }
        for (int byi = iy_lo; byi < iy_hi; ++byi) {
          if (pass_y == 1 && (byi == 0 || byi == num_bins_y - 1)) {
            continue;
          }
          T e0y = alm_density::bin_edge(byi, yl, bin_size_y, num_bins_y);
          T e1y = alm_density::bin_edge(byi + 1, yl, bin_size_y, num_bins_y);
          T Wy =
              alm_density::bin_weight(byi, num_bins_y, e0y, e1y, cly, chy, r);
          T dWy =
              alm_density::dW_dcenter(byi, num_bins_y, e0y, e1y, cly, chy, r);
          T a = act[bxi * num_bins_y + byi];
          acc_x += a * area * dWx * Wy;
          acc_y += a * area * Wx * dWy;
        }
      }
    }
  }
  grad_x[i] = acc_x;
  grad_y[i] = acc_y;
}

template <typename T, typename AtomicOp>
void launchScatterRange(const T* x, const T* y, const T* size_x, const T* size_y,
                        const T* areas, int begin, int end, T xl, T yl, T xh,
                        T yh, T bin_size_x, T bin_size_y, T r, int num_bins_x,
                        int num_bins_y, AtomicOp atomic_add_op,
                        typename AtomicOp::type* density) {
  int n = end - begin;
  if (n <= 0) {
    return;
  }
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  triangleScatterKernel<T, AtomicOp><<<blocks, threads>>>(
      x, y, size_x, size_y, areas, begin, end, xl, yl, xh, yh, bin_size_x,
      bin_size_y, r, num_bins_x, num_bins_y, atomic_add_op, density);
}

template <typename T>
int triangleDensityForwardCudaLauncher(
    const T* x, const T* y, const T* size_x, const T* size_y, const T* areas,
    int num_nodes, int num_movable_nodes, int num_filler_nodes, T xl, T yl,
    T xh, T yh, T bin_size_x, T bin_size_y, T r, int num_bins_x,
    int num_bins_y, int deterministic_flag, T* density) {
  int num_bins = num_bins_x * num_bins_y;
  if (deterministic_flag) {
    double diearea = (static_cast<double>(xh) - static_cast<double>(xl)) *
                     (static_cast<double>(yh) - static_cast<double>(yl));
    int integer_bits = max((int)ceil(log2(diearea)) + 1, 32);
    int fraction_bits = max(64 - integer_bits, 0);
    unsigned long long int scale_factor = (1UL << fraction_bits);
    unsigned long long int* scaled = NULL;
    allocateCUDA(scaled, num_bins, unsigned long long int);
    AtomicAddCUDA<unsigned long long int> atomic_add_op(scale_factor);
    int thread_count = 512;
    copyScaleArray<<<(num_bins + thread_count - 1) / thread_count,
                     thread_count>>>(scaled, density, scale_factor, num_bins);
    launchScatterRange(x, y, size_x, size_y, areas, 0, num_movable_nodes, xl,
                       yl, xh, yh, bin_size_x, bin_size_y, r, num_bins_x,
                       num_bins_y, atomic_add_op, scaled);
    if (num_filler_nodes) {
      launchScatterRange(x, y, size_x, size_y, areas,
                         num_nodes - num_filler_nodes, num_nodes, xl, yl, xh,
                         yh, bin_size_x, bin_size_y, r, num_bins_x, num_bins_y,
                         atomic_add_op, scaled);
    }
    copyScaleArray<<<(num_bins + thread_count - 1) / thread_count,
                     thread_count>>>(density, scaled, T(1.0 / scale_factor),
                                     num_bins);
    destroyCUDA(scaled);
  } else {
    AtomicAddCUDA<T> atomic_add_op;
    launchScatterRange(x, y, size_x, size_y, areas, 0, num_movable_nodes, xl,
                       yl, xh, yh, bin_size_x, bin_size_y, r, num_bins_x,
                       num_bins_y, atomic_add_op, density);
    if (num_filler_nodes) {
      launchScatterRange(x, y, size_x, size_y, areas,
                         num_nodes - num_filler_nodes, num_nodes, xl, yl, xh,
                         yh, bin_size_x, bin_size_y, r, num_bins_x, num_bins_y,
                         atomic_add_op, density);
    }
  }
  return 0;
}

template <typename T>
int triangleDensityBackwardCudaLauncher(
    const T* act, const T* x, const T* y, const T* size_x, const T* size_y,
    const T* areas, int num_nodes, int num_movable_nodes, int num_filler_nodes,
    T xl, T yl, T xh, T yh, T bin_size_x, T bin_size_y, T r, int num_bins_x,
    int num_bins_y, T* grad_x, T* grad_y) {
  auto launch = [&](int begin, int end) {
    int n = end - begin;
    if (n <= 0) {
      return;
    }
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    triangleForceKernel<T><<<blocks, threads>>>(
        act, x, y, size_x, size_y, areas, begin, end, xl, yl, xh, yh,
        bin_size_x, bin_size_y, r, num_bins_x, num_bins_y, grad_x, grad_y);
  };
  launch(0, num_movable_nodes);
  if (num_filler_nodes) {
    launch(num_nodes - num_filler_nodes, num_nodes);
  }
  return 0;
}

#define REGISTER_TRI_LAUNCHER(T)                                               \
  template int triangleDensityForwardCudaLauncher<T>(                          \
      const T*, const T*, const T*, const T*, const T*, int, int, int, T, T,   \
      T, T, T, T, T, int, int, int, T*);                                       \
  template int triangleDensityBackwardCudaLauncher<T>(                         \
      const T*, const T*, const T*, const T*, const T*, const T*, int, int,    \
      int, T, T, T, T, T, T, T, int, int, T*, T*);

REGISTER_TRI_LAUNCHER(float);
REGISTER_TRI_LAUNCHER(double);

DREAMPLACE_END_NAMESPACE
