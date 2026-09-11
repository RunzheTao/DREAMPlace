/**
 * CPU forward for Moreau range wirelength (x then y, 2P layout).
 *
 * Quality-preserving vs the original all-net schedule(dynamic, 8) launch:
 *   - empty_like + contiguous fill of d (and rho_pin unless reused)
 *   - degree buckets with 8 / 100 / 128 stacks
 *   - WA-sized static chunks on <=8, dynamic on the tail
 *   - degree-2 specialize with the same FP order as net_axis_forward
 *   - per-net partial_wl reduced in net-index order (matches the historical
 *     1-thread sum; multi-thread wl is now deterministic)
 */
#include "moreau_range_wirelength/src/moreau_range_wirelength_common.h"
#include "utility/src/torch.h"
#include "utility/src/utils.h"

#include <algorithm>

DREAMPLACE_BEGIN_NAMESPACE

/// Degree-2 axis with the same FP order as net_axis_forward + prox_residual_core.
template <typename T>
inline T netAxisForwardDeg2(const T* coord, const T* lam_axis, int pin0, int pin1,
                            T rho_e, T weight, const T* rho_net,
                            const int* rho_pin_net, T* d_axis, T* rho_pin_axis,
                            int write_rho_pin) {
  T pivot = coord[pin0];
  T shift0 = lam_axis[pin0] / rho_e;
  T z0 = (coord[pin0] - pivot) + shift0;
  T shift1 = lam_axis[pin1] / rho_e;
  T z1 = (coord[pin1] - pivot) + shift1;
  T lam_sq = lam_axis[pin0] * lam_axis[pin0];
  lam_sq += lam_axis[pin1] * lam_axis[pin1];
  T tau = weight / rho_e;

  T d0 = 0;
  T d1 = 0;
  T span = 0;
  if (tau != static_cast<T>(0)) {
    T mean = 0;
    mean += z0;
    mean += z1;
    mean /= static_cast<T>(2);
    T upper_mass = 0;
    T dev0 = z0 - mean;
    if (dev0 > 0) {
      upper_mass += dev0;
    }
    T dev1 = z1 - mean;
    if (dev1 > 0) {
      upper_mass += dev1;
    }
    if (tau >= upper_mass) {
      d0 = z0 - mean;
      d1 = z1 - mean;
    } else {
      T z[2] = {z0, z1};
      T dloc[2];
      T ascending[2];
      T desc[2];
      T d_sorted[2];
      int order[2];
      span = alm_moreau::prox_residual_core(z, 2, tau, dloc, order, ascending,
                                            desc, d_sorted);
      d0 = dloc[0];
      d1 = dloc[1];
    }
  }

  T d2 = d0 * d0;
  d2 += d1 * d1;
  d_axis[pin0] = d0;
  d_axis[pin1] = d1;
  if (write_rho_pin) {
    rho_pin_axis[pin0] = rho_net[rho_pin_net[pin0]];
    rho_pin_axis[pin1] = rho_net[rho_pin_net[pin1]];
  }
  return weight * span + static_cast<T>(0.5) * rho_e * d2 -
         lam_sq / (static_cast<T>(2) * rho_e);
}

template <typename T>
void moreauFillOutputs(const T* rho_net, const int* rho_pin_net, int num_pins,
                       int num_threads, int write_rho, T* d, T* rho_pin) {
  const int n = 2 * num_pins;
#pragma omp parallel for num_threads(num_threads) schedule(static)
  for (int i = 0; i < n; ++i) {
    d[i] = 0;
    if (write_rho) {
      int pin = (i < num_pins) ? i : (i - num_pins);
      rho_pin[i] = rho_net[rho_pin_net[pin]];
    }
  }
}

template <typename T, int kCap>
inline void processNet(int net, const T* x, const T* y, const T* lam_x,
                       const T* lam_y, const int* flat_netpin,
                       const int* netpin_start, const T* rho_net,
                       const int* rho_pin_net, const T* net_weights,
                       const unsigned char* net_mask, int side_k,
                       int write_rho, T* dx, T* dy, T* rho_x, T* rho_y, T* z,
                       T* dloc, int* order, T* ascending, T* desc, T* d_sorted,
                       T* partial_x, T* partial_y) {
  int begin = netpin_start[net];
  int end = netpin_start[net + 1];
  if (!net_mask[net] || end <= begin) {
    partial_x[net] = 0;
    partial_y[net] = 0;
    return;
  }
  int degree = end - begin;
  if (degree > kCap) {
    partial_x[net] = 0;
    partial_y[net] = 0;
    return;
  }
  T rho_e = rho_net[net];
  T w = net_weights[net];
  if (degree == 2) {
    int pin0 = flat_netpin[begin];
    int pin1 = flat_netpin[begin + 1];
    partial_x[net] = netAxisForwardDeg2(x, lam_x, pin0, pin1, rho_e, w, rho_net,
                                        rho_pin_net, dx, rho_x, write_rho);
    partial_y[net] = netAxisForwardDeg2(y, lam_y, pin0, pin1, rho_e, w, rho_net,
                                        rho_pin_net, dy, rho_y, write_rho);
  } else {
    partial_x[net] = alm_moreau::net_axis_forward(
        x, lam_x, flat_netpin, begin, end, rho_e, w, rho_net, rho_pin_net, dx,
        rho_x, z, dloc, order, ascending, desc, d_sorted, side_k, write_rho);
    partial_y[net] = alm_moreau::net_axis_forward(
        y, lam_y, flat_netpin, begin, end, rho_e, w, rho_net, rho_pin_net, dy,
        rho_y, z, dloc, order, ascending, desc, d_sorted, side_k, write_rho);
  }
}

template <typename T>
void moreauForwardLauncher(const T* pin_pos, const T* lam, const int* flat_netpin,
                           const int* netpin_start, const T* rho_net,
                           const int* rho_pin_net, const T* net_weights,
                           const unsigned char* net_mask, int num_nets,
                           int num_pins, int num_threads, int side_k,
                           int write_rho, const int* small_ids, int n_small,
                           const int* med_ids, int n_med, const int* large_ids,
                           int n_large, T* d, T* rho_pin, T* partial_x,
                           T* partial_y, T* wl_out) {
  moreauFillOutputs(rho_net, rho_pin_net, num_pins, num_threads, write_rho, d,
                    rho_pin);

  const T* x = pin_pos;
  const T* y = pin_pos + num_pins;
  const T* lam_x = lam;
  const T* lam_y = lam + num_pins;
  T* dx = d;
  T* dy = d + num_pins;
  T* rho_x = rho_pin;
  T* rho_y = rho_pin + num_pins;

  const int chunk_small =
      std::max(n_small / std::max(num_threads, 1) / 16, 1);
  const bool have_buckets = (n_small + n_med + n_large) > 0;

#pragma omp parallel num_threads(num_threads)
  {
    T z8[8], dloc8[8], asc8[8], desc8[8], ds8[8];
    int ord8[8];
    T z100[100], dloc100[100], asc100[100], desc100[100], ds100[100];
    int ord100[100];
    T z128[ALM_MAX_NET_DEGREE], dloc128[ALM_MAX_NET_DEGREE];
    T asc128[ALM_MAX_NET_DEGREE], desc128[ALM_MAX_NET_DEGREE];
    T ds128[ALM_MAX_NET_DEGREE];
    int ord128[ALM_MAX_NET_DEGREE];

    if (have_buckets) {
#pragma omp for nowait schedule(static, chunk_small)
      for (int i = 0; i < n_small; ++i) {
        processNet<T, 8>(small_ids[i], x, y, lam_x, lam_y, flat_netpin,
                         netpin_start, rho_net, rho_pin_net, net_weights,
                         net_mask, side_k, write_rho, dx, dy, rho_x, rho_y, z8,
                         dloc8, ord8, asc8, desc8, ds8, partial_x, partial_y);
      }
#pragma omp for nowait schedule(dynamic, 8)
      for (int i = 0; i < n_med; ++i) {
        processNet<T, 100>(med_ids[i], x, y, lam_x, lam_y, flat_netpin,
                           netpin_start, rho_net, rho_pin_net, net_weights,
                           net_mask, side_k, write_rho, dx, dy, rho_x, rho_y,
                           z100, dloc100, ord100, asc100, desc100, ds100,
                           partial_x, partial_y);
      }
#pragma omp for schedule(dynamic, 8)
      for (int i = 0; i < n_large; ++i) {
        processNet<T, ALM_MAX_NET_DEGREE>(
            large_ids[i], x, y, lam_x, lam_y, flat_netpin, netpin_start,
            rho_net, rho_pin_net, net_weights, net_mask, side_k, write_rho, dx,
            dy, rho_x, rho_y, z128, dloc128, ord128, asc128, desc128, ds128,
            partial_x, partial_y);
      }
    } else {
#pragma omp for schedule(static)
      for (int net = 0; net < num_nets; ++net) {
        processNet<T, ALM_MAX_NET_DEGREE>(
            net, x, y, lam_x, lam_y, flat_netpin, netpin_start, rho_net,
            rho_pin_net, net_weights, net_mask, side_k, write_rho, dx, dy,
            rho_x, rho_y, z128, dloc128, ord128, asc128, desc128, ds128,
            partial_x, partial_y);
      }
    }
  }

  // Same left-associated order as the original 1-thread loop:
  // wl += axis_x; wl += axis_y; for net 0 .. N-1.
  T wl = 0;
  for (int net = 0; net < num_nets; ++net) {
    wl += partial_x[net];
    wl += partial_y[net];
  }
  *wl_out = wl;
}

std::vector<at::Tensor> moreau_range_wirelength_forward(
    at::Tensor pin_pos, at::Tensor lam, at::Tensor flat_netpin,
    at::Tensor netpin_start, at::Tensor rho_net, at::Tensor rho_pin_net,
    at::Tensor net_weights, at::Tensor net_mask, at::Tensor small_net_ids,
    at::Tensor medium_net_ids, at::Tensor large_net_ids, int side_k,
    at::Tensor reuse_rho_pin, int fill_rho_pin) {
  CHECK_FLAT_CPU(pin_pos);
  CHECK_EVEN(pin_pos);
  CHECK_CONTIGUOUS(pin_pos);
  CHECK_FLAT_CPU(lam);
  CHECK_CONTIGUOUS(lam);
  CHECK_FLAT_CPU(flat_netpin);
  CHECK_CONTIGUOUS(flat_netpin);
  CHECK_FLAT_CPU(netpin_start);
  CHECK_CONTIGUOUS(netpin_start);
  CHECK_FLAT_CPU(rho_net);
  CHECK_CONTIGUOUS(rho_net);
  CHECK_FLAT_CPU(rho_pin_net);
  CHECK_CONTIGUOUS(rho_pin_net);
  CHECK_FLAT_CPU(net_weights);
  CHECK_CONTIGUOUS(net_weights);
  CHECK_FLAT_CPU(net_mask);
  CHECK_CONTIGUOUS(net_mask);
  AT_ASSERTM(pin_pos.numel() == lam.numel(), "pin_pos and lam must match");

  int num_pins = pin_pos.numel() / 2;
  int num_nets = netpin_start.numel() - 1;
  AT_ASSERTM(rho_pin_net.numel() == num_pins,
             "rho_pin_net must have one entry per pin");

  at::Tensor rho_pin;
  int write_rho = fill_rho_pin;
  if (reuse_rho_pin.defined() && reuse_rho_pin.numel() == pin_pos.numel()) {
    CHECK_FLAT_CPU(reuse_rho_pin);
    CHECK_CONTIGUOUS(reuse_rho_pin);
    AT_ASSERTM(reuse_rho_pin.scalar_type() == pin_pos.scalar_type(),
               "reuse_rho_pin dtype must match pin_pos");
    AT_ASSERTM(reuse_rho_pin.device() == pin_pos.device(),
               "reuse_rho_pin device must match pin_pos");
    rho_pin = reuse_rho_pin;
  } else {
    rho_pin = at::empty_like(pin_pos);
    write_rho = 1;
  }
  at::Tensor d = at::empty_like(pin_pos);
  at::Tensor wl = at::zeros({}, pin_pos.options());
  at::Tensor partial_xy = at::zeros({2 * num_nets}, pin_pos.options());

  const int* small_ptr = nullptr;
  const int* med_ptr = nullptr;
  const int* large_ptr = nullptr;
  int n_small = 0;
  int n_med = 0;
  int n_large = 0;
  if (small_net_ids.defined() && small_net_ids.numel() > 0) {
    CHECK_FLAT_CPU(small_net_ids);
    CHECK_CONTIGUOUS(small_net_ids);
    small_ptr = DREAMPLACE_TENSOR_DATA_PTR(small_net_ids, int);
    n_small = static_cast<int>(small_net_ids.numel());
  }
  if (medium_net_ids.defined() && medium_net_ids.numel() > 0) {
    CHECK_FLAT_CPU(medium_net_ids);
    CHECK_CONTIGUOUS(medium_net_ids);
    med_ptr = DREAMPLACE_TENSOR_DATA_PTR(medium_net_ids, int);
    n_med = static_cast<int>(medium_net_ids.numel());
  }
  if (large_net_ids.defined() && large_net_ids.numel() > 0) {
    CHECK_FLAT_CPU(large_net_ids);
    CHECK_CONTIGUOUS(large_net_ids);
    large_ptr = DREAMPLACE_TENSOR_DATA_PTR(large_net_ids, int);
    n_large = static_cast<int>(large_net_ids.numel());
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      pin_pos, "moreauForwardLauncher", [&] {
        moreauForwardLauncher<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(pin_pos, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(lam, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(flat_netpin, int),
            DREAMPLACE_TENSOR_DATA_PTR(netpin_start, int),
            DREAMPLACE_TENSOR_DATA_PTR(rho_net, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rho_pin_net, int),
            DREAMPLACE_TENSOR_DATA_PTR(net_weights, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(net_mask, unsigned char), num_nets,
            num_pins, at::get_num_threads(), side_k, write_rho, small_ptr,
            n_small, med_ptr, n_med, large_ptr, n_large,
            DREAMPLACE_TENSOR_DATA_PTR(d, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rho_pin, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(partial_xy, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(partial_xy, scalar_t) + num_nets,
            DREAMPLACE_TENSOR_DATA_PTR(wl, scalar_t));
      });
  return {wl, d, rho_pin};
}

template <typename T>
void moreauBackwardLauncher(const T* scale, const T* rho_pin, const T* d,
                            int64_t n, int num_threads, T* grad_pin) {
  const T value = *scale;
#pragma omp parallel for num_threads(num_threads) schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    // Match Python's left-associated ``scale * rho_pin * d``.
    grad_pin[i] = (value * rho_pin[i]) * d[i];
  }
}

at::Tensor moreau_range_wirelength_backward(at::Tensor scale, at::Tensor rho_pin,
                                            at::Tensor d) {
  CHECK_FLAT_CPU(rho_pin);
  CHECK_CONTIGUOUS(rho_pin);
  CHECK_FLAT_CPU(d);
  CHECK_CONTIGUOUS(d);
  AT_ASSERTM(!scale.is_cuda(), "scale must be on CPU");
  AT_ASSERTM(scale.is_contiguous(), "scale must be contiguous");
  AT_ASSERTM(scale.numel() == 1, "scale must contain one value");
  AT_ASSERTM(rho_pin.numel() == d.numel(), "rho_pin and d must match");
  AT_ASSERTM(scale.scalar_type() == d.scalar_type() &&
                 rho_pin.scalar_type() == d.scalar_type(),
             "scale, rho_pin and d must have the same dtype");
  at::Tensor grad_pin = at::empty_like(d);
  DREAMPLACE_DISPATCH_FLOATING_TYPES(d, "moreauBackwardLauncher", [&] {
    moreauBackwardLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(scale, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(rho_pin, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(d, scalar_t), d.numel(),
        at::get_num_threads(), DREAMPLACE_TENSOR_DATA_PTR(grad_pin, scalar_t));
  });
  return grad_pin;
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::moreau_range_wirelength_forward,
        "Moreau range wirelength forward (CPU)");
  m.def("backward", &DREAMPLACE_NAMESPACE::moreau_range_wirelength_backward,
        "Moreau range wirelength backward (CPU)");
}
