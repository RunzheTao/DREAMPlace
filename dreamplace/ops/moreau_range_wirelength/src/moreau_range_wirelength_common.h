/**
 * Host/device water-fill residual for Moreau range wirelength.
 * Arithmetic order is locked to proto/prox_range.py and
 * proto/envelope_wl.py::_reduced_shifted_coordinates.  Do not rewrite.
 */
#ifndef DREAMPLACE_MOREAU_RANGE_WIRELENGTH_COMMON_H
#define DREAMPLACE_MOREAU_RANGE_WIRELENGTH_COMMON_H

#include <algorithm>

#include "utility/src/namespace.h"

#ifdef __CUDACC__
#define ALM_HOST_DEVICE __host__ __device__
#else
#define ALM_HOST_DEVICE
#endif

#ifndef ALM_MAX_NET_DEGREE
#define ALM_MAX_NET_DEGREE 128
#endif

DREAMPLACE_BEGIN_NAMESPACE
namespace alm_moreau {

template <typename T>
ALM_HOST_DEVICE inline void fill_level(const T* ascending, int degree, T tau,
                                       int* k_out, T* off_out) {
  T volume = 0;
  for (int k = 1; k < degree; ++k) {
    T gap = ascending[k] - ascending[k - 1];
    T filled = volume + static_cast<T>(k) * gap;
    if (filled >= tau) {
      *k_out = k;
      *off_out = (tau - volume) / static_cast<T>(k);
      return;
    }
    volume = filled;
  }
  *k_out = degree;
  *off_out = (tau - volume) / static_cast<T>(degree);
}

template <typename T>
ALM_HOST_DEVICE inline void insertion_argsort(const T* z, int degree,
                                              int* order) {
  for (int i = 0; i < degree; ++i) {
    order[i] = i;
  }
  for (int i = 1; i < degree; ++i) {
    int key = order[i];
    T keyv = z[key];
    int j = i - 1;
    while (j >= 0 && z[order[j]] > keyv) {
      order[j + 1] = order[j];
      --j;
    }
    order[j + 1] = key;
  }
}

/// Preserve insertion-sort tie order while avoiding O(k^2) work on CPU nets.
/// CUDA and small CPU nets deliberately retain the original implementation.
template <typename T>
ALM_HOST_DEVICE inline void stable_argsort(const T* z, int degree, int* order) {
#if defined(__CUDA_ARCH__)
  insertion_argsort(z, degree, order);
#else
  if (degree <= 8) {
    insertion_argsort(z, degree, order);
    return;
  }
  for (int i = 0; i < degree; ++i) {
    if (z[i] != z[i]) {
      insertion_argsort(z, degree, order);
      return;
    }
  }
  for (int i = 0; i < degree; ++i) {
    order[i] = i;
  }
  std::sort(order, order + degree, [z](int lhs, int rhs) {
    if (z[lhs] < z[rhs]) return true;
    if (z[rhs] < z[lhs]) return false;
    return lhs < rhs;
  });
#endif
}

/// Residual d = z - prox_{tau R}(z) via volume scan (proto _prox_residual_core).
/// z is already reduce-before-shift centered.  Returns span of the prox point.
/// Workspace arrays must each hold ``degree`` elements.
template <typename T>
ALM_HOST_DEVICE inline T prox_residual_core(const T* z, int degree, T tau, T* d,
                                            int* order, T* ascending, T* desc,
                                            T* d_sorted) {
  if (degree <= 1 || tau == static_cast<T>(0)) {
    for (int i = 0; i < degree; ++i) {
      d[i] = 0;
    }
    return 0;
  }

  T mean = 0;
  for (int i = 0; i < degree; ++i) {
    mean += z[i];
  }
  mean /= static_cast<T>(degree);

  T upper_mass = 0;
  for (int i = 0; i < degree; ++i) {
    T dev = z[i] - mean;
    if (dev > 0) {
      upper_mass += dev;
    }
  }
  if (tau >= upper_mass) {
    for (int i = 0; i < degree; ++i) {
      d[i] = z[i] - mean;
    }
    return 0;  // collapse: span(p) = 0
  }

  stable_argsort(z, degree, order);
  for (int i = 0; i < degree; ++i) {
    ascending[i] = z[order[i]];
  }

  int k_lo = 0, k_hi = 0;
  T off_lo = 0, off_hi = 0;
  fill_level(ascending, degree, tau, &k_lo, &off_lo);
  for (int i = 0; i < degree; ++i) {
    desc[i] = -ascending[degree - 1 - i];
  }
  fill_level(desc, degree, tau, &k_hi, &off_hi);
  if (k_lo + k_hi > degree) {
    for (int i = 0; i < degree; ++i) {
      d[i] = z[i] - mean;
    }
    return 0;
  }

  for (int i = 0; i < degree; ++i) {
    d_sorted[i] = 0;
  }
  for (int i = 0; i < k_lo; ++i) {
    d_sorted[i] = (ascending[i] - ascending[k_lo - 1]) - off_lo;
  }
  int tail = degree - k_hi;
  for (int i = tail; i < degree; ++i) {
    d_sorted[i] = (ascending[i] - ascending[tail]) + off_hi;
  }
  for (int i = 0; i < degree; ++i) {
    d[order[i]] = d_sorted[i];
  }

  T pmin = z[0] - d[0];
  T pmax = pmin;
  for (int i = 1; i < degree; ++i) {
    T p = z[i] - d[i];
    pmin = p < pmin ? p : pmin;
    pmax = p > pmax ? p : pmax;
  }
  return pmax - pmin;
}

/// Spread low-side and high-side mass of dloc to the k_use extreme pins.
/// Modifies dloc in-place; writes new span(p=z-d) and ||d||^2 to outputs.
/// Called only when side_k >= 2 and degree >= 3.
template <typename T>
ALM_HOST_DEVICE inline void apply_side_k_spread(
    const T* z, int degree, int side_k, T* dloc, int* order,
    T* new_span_out, T* new_d2_out) {
  T M_lo = static_cast<T>(0), M_hi = static_cast<T>(0);
  for (int i = 0; i < degree; ++i) {
    if (dloc[i] < static_cast<T>(0)) {
      M_lo += dloc[i];
    } else {
      M_hi += dloc[i];
    }
  }
  for (int i = 0; i < degree; ++i) {
    dloc[i] = static_cast<T>(0);
  }
  stable_argsort(z, degree, order);
  int k_use = (side_k < degree) ? side_k : (degree - 1);
  T inv_k = static_cast<T>(1) / static_cast<T>(k_use);
  T lo_share = M_lo * inv_k;
  T hi_share = M_hi * inv_k;
  for (int i = 0; i < k_use; ++i) {
    dloc[order[i]] += lo_share;
    dloc[order[degree - 1 - i]] += hi_share;
  }
  T pmin = z[0] - dloc[0];
  T pmax = pmin;
  T d2 = static_cast<T>(0);
  for (int i = 0; i < degree; ++i) {
    T p = z[i] - dloc[i];
    if (p < pmin) pmin = p;
    if (p > pmax) pmax = p;
    d2 += dloc[i] * dloc[i];
  }
  *new_span_out = pmax - pmin;
  *new_d2_out = d2;
}

/// One-axis per-net: reduce-before-shift then water fill.
/// side_k=1 is bit-equivalent to the original path (no spread).
template <typename T>
ALM_HOST_DEVICE inline T net_axis_forward(
    const T* coord, const T* lam_axis, const int* flat_netpin, int begin,
    int end, T rho_e, T weight, const T* rho_net, const int* rho_pin_net,
    T* d_axis, T* rho_pin_axis, T* z, T* dloc, int* order, T* ascending,
    T* desc, T* d_sorted, int side_k = 1, int write_rho_pin = 1) {
  int degree = end - begin;
  if (degree <= 0) {
    return 0;
  }
  T pivot = coord[flat_netpin[begin]];
  T lam_sq = 0;
  for (int k = 0; k < degree; ++k) {
    int pin = flat_netpin[begin + k];
    T shift = lam_axis[pin] / rho_e;
    z[k] = (coord[pin] - pivot) + shift;  // reduce BEFORE shift
    lam_sq += lam_axis[pin] * lam_axis[pin];
  }
  T tau = weight / rho_e;
  T span = prox_residual_core(z, degree, tau, dloc, order, ascending, desc,
                              d_sorted);
  T d2 = static_cast<T>(0);
  if (side_k >= 2 && degree >= 3) {
    apply_side_k_spread(z, degree, side_k, dloc, order, &span, &d2);
  } else {
    for (int k = 0; k < degree; ++k) {
      d2 += dloc[k] * dloc[k];
    }
  }
  for (int k = 0; k < degree; ++k) {
    int pin = flat_netpin[begin + k];
    d_axis[pin] = dloc[k];
    if (write_rho_pin) {
      rho_pin_axis[pin] = rho_net[rho_pin_net[pin]];
    }
  }
  return weight * span + static_cast<T>(0.5) * rho_e * d2 -
         lam_sq / (static_cast<T>(2) * rho_e);
}

}  // namespace alm_moreau
DREAMPLACE_END_NAMESPACE

#endif
