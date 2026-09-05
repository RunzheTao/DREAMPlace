/**
 * Per-net LSE / α-entmax / entropy-PD tail. Arithmetic matches the S1-G
 * Python prototype (degree-grouped softmax / 24-step entmax / KL dual).
 * Each pin belongs to one net, so pin gradients are assigned, not accumulated.
 */
#ifndef DREAMPLACE_ALM_TAIL_GEOMETRY_COMMON_H
#define DREAMPLACE_ALM_TAIL_GEOMETRY_COMMON_H

#include <cmath>
#include "utility/src/namespace.h"

#ifdef __CUDACC__
#define ALM_TG_HD __host__ __device__
#else
#define ALM_TG_HD
#endif

#ifndef ALM_MAX_NET_DEGREE
#define ALM_MAX_NET_DEGREE 128
#endif

#define ALM_TG_LSE 0
#define ALM_TG_ENTMAX 1
#define ALM_TG_ENTROPY 2

DREAMPLACE_BEGIN_NAMESPACE
namespace alm_tail {

template <typename T>
ALM_TG_HD inline T clamp_pos(T v) {
  return v > static_cast<T>(1e-30) ? v : static_cast<T>(1e-30);
}

template <typename T>
ALM_TG_HD inline T lse_value(const T* z, int k, T gamma) {
  T zmax = z[0];
  for (int i = 1; i < k; ++i) {
    zmax = z[i] > zmax ? z[i] : zmax;
  }
  T acc = 0;
  T inv = 1 / gamma;
  for (int i = 0; i < k; ++i) {
    acc += exp((z[i] - zmax) * inv);
  }
  return zmax + gamma * log(clamp_pos(acc));
}

template <typename T>
ALM_TG_HD inline void softmax(const T* z, int k, T gamma, T* p) {
  T zmax = z[0];
  for (int i = 1; i < k; ++i) {
    zmax = z[i] > zmax ? z[i] : zmax;
  }
  T acc = 0;
  T inv = 1 / gamma;
  for (int i = 0; i < k; ++i) {
    p[i] = exp((z[i] - zmax) * inv);
    acc += p[i];
  }
  T scale = 1 / clamp_pos(acc);
  for (int i = 0; i < k; ++i) {
    p[i] *= scale;
  }
}

template <typename T>
ALM_TG_HD inline void entmax(const T* z, int k, T alpha, T* p) {
  T power = 1 / (alpha - 1);
  T zmax = z[0];
  for (int i = 1; i < k; ++i) {
    zmax = z[i] > zmax ? z[i] : zmax;
  }
  T lo = zmax - 1;
  T hi = zmax;
  for (int it = 0; it < 24; ++it) {
    T mid = static_cast<T>(0.5) * (lo + hi);
    T total = 0;
    for (int i = 0; i < k; ++i) {
      T v = z[i] - mid;
      if (v > 0) {
        total += pow(v, power);
      }
    }
    if (total >= 1) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  T tau = static_cast<T>(0.5) * (lo + hi);
  T acc = 0;
  for (int i = 0; i < k; ++i) {
    T v = z[i] - tau;
    p[i] = v > 0 ? pow(v, power) : 0;
    acc += p[i];
  }
  T scale = 1 / clamp_pos(acc);
  for (int i = 0; i < k; ++i) {
    p[i] *= scale;
  }
}

template <typename T>
ALM_TG_HD inline T tsallis_omega(const T* p, int k, T alpha) {
  T acc = 0;
  for (int i = 0; i < k; ++i) {
    acc += pow(p[i], alpha);
  }
  return (acc - 1) / (alpha * (alpha - 1));
}

template <typename T>
ALM_TG_HD inline T entropy(const T* p, int k) {
  T acc = 0;
  for (int i = 0; i < k; ++i) {
    T pi = clamp_pos(p[i]);
    acc -= pi * log(pi);
  }
  return acc;
}

template <typename T>
ALM_TG_HD inline void logsumexp_normalize(T* ell, int k) {
  T m = ell[0];
  for (int i = 1; i < k; ++i) {
    m = ell[i] > m ? ell[i] : m;
  }
  T acc = 0;
  for (int i = 0; i < k; ++i) {
    acc += exp(ell[i] - m);
  }
  T shift = m + log(clamp_pos(acc));
  for (int i = 0; i < k; ++i) {
    ell[i] -= shift;
  }
}

/// One axis: write pin grads, optionally refresh entropy dual, return w*value.
template <typename T>
ALM_TG_HD inline T axis_forward(const T* coord, const int* flat_netpin,
                                int begin, int end, T gamma, T weight,
                                int mode, T alpha, int kmin, int kmax,
                                T sigma, int pending, T* log_yp, T* log_ym,
                                T* d_axis, T* z, T* zm, T* yp, T* ym) {
  int k = end - begin;
  if (k <= 1 || k > ALM_MAX_NET_DEGREE || weight == 0 || gamma <= 0) {
    for (int j = begin; j < end; ++j) {
      d_axis[flat_netpin[j]] = 0;
    }
    return 0;
  }
  for (int i = 0; i < k; ++i) {
    z[i] = coord[flat_netpin[begin + i]];
    zm[i] = -z[i];
  }

  T val = 0;
  int use_entmax =
      (mode == ALM_TG_ENTMAX) && (k >= kmin) && (k <= kmax);

  if (mode == ALM_TG_ENTROPY) {
    if (pending) {
      T scale = sigma / gamma;
      T den = 1 + sigma;
      for (int i = 0; i < k; ++i) {
        yp[i] = (log_yp[begin + i] + scale * z[i]) / den;
        ym[i] = (log_ym[begin + i] + scale * zm[i]) / den;
      }
      logsumexp_normalize(yp, k);
      logsumexp_normalize(ym, k);
      for (int i = 0; i < k; ++i) {
        log_yp[begin + i] = yp[i];
        log_ym[begin + i] = ym[i];
      }
    }
    for (int i = 0; i < k; ++i) {
      yp[i] = exp(log_yp[begin + i]);
      ym[i] = exp(log_ym[begin + i]);
    }
    T acc = 0;
    for (int i = 0; i < k; ++i) {
      acc += yp[i] * z[i] + ym[i] * zm[i];
    }
    val = acc + gamma * (entropy(yp, k) + entropy(ym, k));
  } else if (use_entmax) {
    for (int i = 0; i < k; ++i) {
      z[i] /= gamma;
      zm[i] /= gamma;
    }
    entmax(z, k, alpha, yp);
    entmax(zm, k, alpha, ym);
    T acc = 0;
    for (int i = 0; i < k; ++i) {
      acc += yp[i] * z[i] + ym[i] * zm[i];
    }
    val = gamma * (acc - tsallis_omega(yp, k, alpha) -
                   tsallis_omega(ym, k, alpha));
  } else {
    softmax(z, k, gamma, yp);
    softmax(zm, k, gamma, ym);
    val = lse_value(z, k, gamma) + lse_value(zm, k, gamma);
  }

  for (int i = 0; i < k; ++i) {
    d_axis[flat_netpin[begin + i]] = weight * (yp[i] - ym[i]);
  }
  return weight * val;
}

}  // namespace alm_tail
DREAMPLACE_END_NAMESPACE

#endif
