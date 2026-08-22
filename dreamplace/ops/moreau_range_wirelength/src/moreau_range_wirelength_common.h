/**
 * Host/device water-fill residual for Moreau range wirelength.
 * Arithmetic order is locked to proto/prox_range.py and
 * proto/envelope_wl.py::_reduced_shifted_coordinates.  Do not rewrite.
 */
#ifndef DREAMPLACE_MOREAU_RANGE_WIRELENGTH_COMMON_H
#define DREAMPLACE_MOREAU_RANGE_WIRELENGTH_COMMON_H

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

  insertion_argsort(z, degree, order);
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

/// One-axis per-net: reduce-before-shift then water fill.
template <typename T>
ALM_HOST_DEVICE inline T net_axis_forward(
    const T* coord, const T* lam_axis, const int* flat_netpin, int begin,
    int end, T rho_e, T weight, T* d_axis, T* z, T* dloc, int* order,
    T* ascending, T* desc, T* d_sorted) {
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
  T d2 = 0;
  for (int k = 0; k < degree; ++k) {
    int pin = flat_netpin[begin + k];
    d_axis[pin] = dloc[k];
    d2 += dloc[k] * dloc[k];
  }
  return weight * span + static_cast<T>(0.5) * rho_e * d2 -
         lam_sq / (static_cast<T>(2) * rho_e);
}

}  // namespace alm_moreau
DREAMPLACE_END_NAMESPACE

#endif
