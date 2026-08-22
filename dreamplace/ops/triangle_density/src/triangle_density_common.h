/**
 * footprint ⊛ triangle kernel, transplanted from proto/density_phr.py.
 * Do not re-derive: _left_clip + factored cubic correction, then boundary
 * absorption F(xl)->bin0 and 1-F(xh)->last bin.
 */
#ifndef DREAMPLACE_TRIANGLE_DENSITY_COMMON_H
#define DREAMPLACE_TRIANGLE_DENSITY_COMMON_H

#include "utility/src/namespace.h"

#ifdef __CUDACC__
#define ALM_HOST_DEVICE __host__ __device__
#else
#define ALM_HOST_DEVICE
#endif

DREAMPLACE_BEGIN_NAMESPACE
namespace alm_density {

template <typename T>
ALM_HOST_DEVICE inline T left_clip(T y, T lo, T hi) {
  if (y <= lo) {
    return lo;
  }
  if (y <= hi) {
    return y;
  }
  return hi;
}

template <typename T>
ALM_HOST_DEVICE inline T triangle_k(T u, T r) {
  T au = u >= 0 ? u : -u;
  if (au <= r) {
    return (r - au) / (r * r);
  }
  return 0;
}

template <typename T>
ALM_HOST_DEVICE inline T triangle_K(T y, T r) {
  T r2 = r * r;
  if (y <= -r) {
    return 0;
  }
  if (y <= 0) {
    T t = r + y;
    return t * t / (static_cast<T>(2) * r2);
  }
  if (y < r) {
    T t = r - y;
    return static_cast<T>(1) - t * t / (static_cast<T>(2) * r2);
  }
  return 1;
}

/// proto _footprint_cdf(query, cl, ch, radius)
template <typename T>
ALM_HOST_DEVICE inline T footprint_cdf(T query, T cl, T ch, T radius) {
  T width = ch - cl;
  bool degenerate = (width == static_cast<T>(0));
  T safe_width = degenerate ? static_cast<T>(1) : width;
  T hi = query - cl;
  T lo = query - ch;
  T zero = 0;
  T one = 1;
  T step = left_clip(hi / safe_width, zero, one);
  T rise_lo = left_clip(lo, -radius, zero);
  T rise_hi = left_clip(hi, -radius, zero);
  T fall_lo = left_clip(lo, zero, radius);
  T fall_hi = left_clip(hi, zero, radius);
  T a = radius + rise_lo;
  T b = radius + rise_hi;
  T c = radius - fall_lo;
  T d = radius - fall_hi;
  T correction =
      ((rise_hi - rise_lo) * (a * a + a * b + b * b) -
       (fall_hi - fall_lo) * (c * c + c * d + d * d)) /
      (static_cast<T>(6) * radius * radius * safe_width);
  if (degenerate) {
    return triangle_K(hi, radius);
  }
  return step + correction;
}

/// dF/dcenter.  cl = c - w/2, ch = c + w/2 so both edges move with c.
/// w>0: [K(q-ch) - K(q-cl)] / w
/// w=0: -k(q-c)
template <typename T>
ALM_HOST_DEVICE inline T dF_dcenter(T query, T cl, T ch, T radius) {
  T width = ch - cl;
  if (width == static_cast<T>(0)) {
    return -triangle_k(query - cl, radius);
  }
  return (triangle_K(query - ch, radius) - triangle_K(query - cl, radius)) /
         width;
}

/// Bin weight with absorbing domain edges[0]==xl, edges[n]==xh.
/// bin in [0, n_bins).
template <typename T>
ALM_HOST_DEVICE inline T bin_weight(int bin, int n_bins, T edge_lo, T edge_hi,
                                    T cl, T ch, T radius) {
  if (n_bins <= 0) {
    return 0;
  }
  if (n_bins == 1) {
    return 1;  // F(xh)-F(xl)+F(xl)+(1-F(xh))
  }
  if (bin == 0) {
    return footprint_cdf(edge_hi, cl, ch, radius);
  }
  if (bin == n_bins - 1) {
    return static_cast<T>(1) - footprint_cdf(edge_lo, cl, ch, radius);
  }
  return footprint_cdf(edge_hi, cl, ch, radius) -
         footprint_cdf(edge_lo, cl, ch, radius);
}

template <typename T>
ALM_HOST_DEVICE inline T dW_dcenter(int bin, int n_bins, T edge_lo, T edge_hi,
                                    T cl, T ch, T radius) {
  if (n_bins <= 0) {
    return 0;
  }
  if (n_bins == 1) {
    return 0;
  }
  if (bin == 0) {
    return dF_dcenter(edge_hi, cl, ch, radius);
  }
  if (bin == n_bins - 1) {
    return -dF_dcenter(edge_lo, cl, ch, radius);
  }
  return dF_dcenter(edge_hi, cl, ch, radius) -
         dF_dcenter(edge_lo, cl, ch, radius);
}

/// Support bins plus a one-bin halo.  Caller must also visit 0 and n-1.
template <typename T>
ALM_HOST_DEVICE inline void bin_range(T cl, T ch, T xl, T r, T inv_bin, int n,
                                      int* lo, int* hi) {
  T support_lo = cl - r;
  T support_hi = ch + r;
  int a = static_cast<int>((support_lo - xl) * inv_bin) - 1;
  int b = static_cast<int>((support_hi - xl) * inv_bin) + 2;
  if (a < 0) {
    a = 0;
  }
  if (b > n) {
    b = n;
  }
  if (a >= n) {
    a = n - 1;
    if (a < 0) {
      a = 0;
    }
  }
  if (b < a) {
    b = a;
  }
  *lo = a;
  *hi = b;
}

template <typename T>
ALM_HOST_DEVICE inline T bin_edge(int index, T xl, T bin_size, int n_bins) {
  if (index <= 0) {
    return xl;
  }
  if (index >= n_bins) {
    return xl + bin_size * static_cast<T>(n_bins);
  }
  return xl + bin_size * static_cast<T>(index);
}

}  // namespace alm_density
DREAMPLACE_END_NAMESPACE

#endif
