/**
 * CUDA binding for Moreau range wirelength.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <cuda_runtime.h>
#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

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
                              T* partial_wl);

template <typename T>
int moreauBackwardCudaLauncher(const T* scale, const T* rho_pin, const T* d,
                               int numel, T* grad_pin);

template <typename T>
int moreauReferenceForwardCudaLauncher(
    const T* pin_pos, const T* lam, const int* flat_netpin,
    const int* netpin_start, const T* rho_net, const int* rho_pin_net,
    const T* net_weights, const unsigned char* net_mask, int num_nets,
    int num_pins, int side_k, T* d, T* rho_pin, T* partial_wl);

template <typename T>
int moreauAbsmaxCudaLauncher(const T* partial_wl, int num_nets,
                             int64_t* absmax_bits);

template <typename T>
int moreauIntegerReduceCudaLauncher(const T* partial_wl, int num_nets,
                                    int64_t scale, int64_t* sum, T* wl);

long moreau_fixed_point_scale(double absmax, int num_nets) {
  // Copied verbatim from 045ca8e
  // moreau_range_wirelength_cuda.cpp:82-86 (the old host reduction).
  int integer_bits =
      std::max(static_cast<int>(std::ceil(std::log2(absmax * num_nets + 1.0))) + 1,
               32);
  int fraction_bits = std::max(64 - integer_bits, 0);
  long scale = 1L << fraction_bits;
  return scale;
}

at::Tensor moreau_host_reference_reduce(at::Tensor partial_wl) {
  int num_nets = partial_wl.numel();
  if (num_nets == 0) {
    return at::zeros({}, partial_wl.options());
  }
  at::Tensor cpu = partial_wl.cpu();
  double absmax = 0;
  DREAMPLACE_DISPATCH_FLOATING_TYPES(cpu, "moreauDetAbsmax", [&] {
    const scalar_t* p = DREAMPLACE_TENSOR_DATA_PTR(cpu, scalar_t);
    for (int i = 0; i < num_nets; ++i) {
      double v = std::abs(static_cast<double>(p[i]));
      if (v > absmax) {
        absmax = v;
      }
    }
  });
  long scale = moreau_fixed_point_scale(absmax, num_nets);
  long acc = 0;
  DREAMPLACE_DISPATCH_FLOATING_TYPES(cpu, "moreauDetSum", [&] {
    const scalar_t* p = DREAMPLACE_TENSOR_DATA_PTR(cpu, scalar_t);
    for (int i = 0; i < num_nets; ++i) {
      acc += static_cast<long>(static_cast<double>(p[i]) * scale);
    }
  });
  return at::scalar_tensor(
      static_cast<double>(acc) / static_cast<double>(scale),
      partial_wl.options());
}

template <typename T>
at::Tensor moreau_deterministic_reduce_cuda(at::Tensor partial_wl) {
  int num_nets = partial_wl.numel();
  if (num_nets == 0) {
    return at::zeros({}, partial_wl.options());
  }

  at::Tensor absmax_state = at::zeros(
      {1}, partial_wl.options().dtype(at::kLong));
  moreauAbsmaxCudaLauncher<T>(
      DREAMPLACE_TENSOR_DATA_PTR(partial_wl, T), num_nets,
      DREAMPLACE_TENSOR_DATA_PTR(absmax_state, int64_t));

  // This is the only device-to-host transfer in the production reduction:
  // one synchronizing 8-byte scalar carrying absmax or the non-finite sentinel.
  int64_t absmax_bits = 0;
  cudaError_t copy_status = cudaMemcpy(
      &absmax_bits, DREAMPLACE_TENSOR_DATA_PTR(absmax_state, int64_t),
      sizeof(absmax_bits), cudaMemcpyDeviceToHost);
  TORCH_CHECK(copy_status == cudaSuccess,
              "Moreau absmax D2H failed: ", cudaGetErrorString(copy_status));
  double absmax = 0;
  std::memcpy(&absmax, &absmax_bits, sizeof(absmax));

  TORCH_CHECK(std::isfinite(absmax),
              "non-finite absmax before scale; absmax=",
              absmax, ", num_nets=", num_nets);
  const double int64_upper = 9223372036854775808.0;
  // scale >= 1, so absmax >= 2^63 cannot be converted to int64 under any
  // scale and must be rejected before the copied 045ca8e scale expression.
  // A bound on one item alone would not bound absmax*num_nets for arbitrary
  // N (for example, absmax around 2^62 with an enormous N could reach Inf).
  // Here 0 < num_nets <= INT_MAX < 2^31, so absmax < 2^63 gives
  // absmax*num_nets + 1 < 2^94.  Thus log2/ceil are finite and their result
  // is in int range before moreau_fixed_point_scale casts it to int.
  TORCH_CHECK(absmax < int64_upper,
              "item out of int64 range before scale; absmax=", absmax,
              ", num_nets=", num_nets);
  long scale = moreau_fixed_point_scale(absmax, num_nets);
  // Multiplication by the power-of-two scale is exact in double unless it
  // overflows to infinity, which is rejected before any integer conversion.
  double m = absmax * static_cast<double>(scale);
  TORCH_CHECK(std::isfinite(m),
              "Moreau deterministic reduction scaled absmax overflow; "
              "absmax=", absmax, ", num_nets=", num_nets,
              ", scale=", scale);
  TORCH_CHECK(m < int64_upper,
              "Moreau deterministic reduction scaled item out of int64 "
              "range; absmax=", absmax, ", num_nets=", num_nets,
              ", scale=", scale);
  const int64_t max_scaled_abs = static_cast<int64_t>(std::ceil(m));
  const int64_t net_count = static_cast<int64_t>(num_nets);
  TORCH_CHECK(
      max_scaled_abs <= std::numeric_limits<int64_t>::max() / net_count,
      "Moreau deterministic reduction int64 capacity violated; absmax=",
      absmax, ", num_nets=", num_nets, ", scale=", scale);

  // Integer-capacity proof: for every element x_i,
  // |x_i * scale| <= m <= M where M=ceil(m), so truncation to int64 gives
  // |v_i| <= M.  For any subset (and hence every thread-local or reduction-
  // tree intermediate), |sum v_i| <= N*M <= INT64_MAX.  Thus neither the
  // reduction tree nor the final atomic sum can overflow signed int64.
  // The review counterexample A=0x1.5555555555556p+61, N=3 has scale=1 and
  // M > INT64_MAX/3, so this integer check fails fast.
  at::Tensor sum = at::zeros(
      {1}, partial_wl.options().dtype(at::kLong));
  at::Tensor wl = at::empty({}, partial_wl.options());
  moreauIntegerReduceCudaLauncher<T>(
      DREAMPLACE_TENSOR_DATA_PTR(partial_wl, T), num_nets,
      static_cast<int64_t>(scale), DREAMPLACE_TENSOR_DATA_PTR(sum, int64_t),
      DREAMPLACE_TENSOR_DATA_PTR(wl, T));
  return wl;
}

std::vector<at::Tensor> moreau_range_wirelength_forward(
    at::Tensor pin_pos, at::Tensor lam, at::Tensor flat_netpin,
    at::Tensor netpin_start, at::Tensor rho_net, at::Tensor rho_pin_net,
    at::Tensor net_weights, at::Tensor net_mask, at::Tensor small_net_ids,
    at::Tensor medium_net_ids, at::Tensor large_net_ids,
    int deterministic_flag, int side_k) {
  CHECK_FLAT_CUDA(pin_pos);
  CHECK_EVEN(pin_pos);
  CHECK_CONTIGUOUS(pin_pos);
  CHECK_FLAT_CUDA(lam);
  CHECK_CONTIGUOUS(lam);
  CHECK_FLAT_CUDA(flat_netpin);
  CHECK_CONTIGUOUS(flat_netpin);
  CHECK_FLAT_CUDA(netpin_start);
  CHECK_CONTIGUOUS(netpin_start);
  CHECK_FLAT_CUDA(rho_net);
  CHECK_CONTIGUOUS(rho_net);
  CHECK_FLAT_CUDA(rho_pin_net);
  CHECK_CONTIGUOUS(rho_pin_net);
  CHECK_FLAT_CUDA(net_weights);
  CHECK_CONTIGUOUS(net_weights);
  CHECK_FLAT_CUDA(net_mask);
  CHECK_CONTIGUOUS(net_mask);
  CHECK_FLAT_CUDA(small_net_ids);
  CHECK_CONTIGUOUS(small_net_ids);
  CHECK_FLAT_CUDA(medium_net_ids);
  CHECK_CONTIGUOUS(medium_net_ids);
  CHECK_FLAT_CUDA(large_net_ids);
  CHECK_CONTIGUOUS(large_net_ids);

  int num_pins = pin_pos.numel() / 2;
  int num_nets = netpin_start.numel() - 1;
  AT_ASSERTM(rho_pin_net.numel() == num_pins,
             "rho_pin_net must have one entry per pin");
  at::Tensor d = at::empty_like(pin_pos);
  at::Tensor rho_pin = at::empty_like(pin_pos);
  at::Tensor partial_wl = at::empty({num_nets}, pin_pos.options());

  // Avoid every native launch for empty inputs.  The historical host
  // deterministic reduction returns scalar zero for an empty partial list.
  if (num_pins == 0 || num_nets == 0) {
    return {at::zeros({}, pin_pos.options()), d, rho_pin};
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      pin_pos, "moreauForwardCudaLauncher", [&] {
        moreauForwardCudaLauncher<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(pin_pos, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(lam, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(flat_netpin, int),
            DREAMPLACE_TENSOR_DATA_PTR(netpin_start, int),
            DREAMPLACE_TENSOR_DATA_PTR(rho_net, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rho_pin_net, int),
            DREAMPLACE_TENSOR_DATA_PTR(net_weights, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(net_mask, unsigned char), num_nets,
            DREAMPLACE_TENSOR_DATA_PTR(small_net_ids, int),
            small_net_ids.numel(),
            DREAMPLACE_TENSOR_DATA_PTR(medium_net_ids, int),
            medium_net_ids.numel(),
            DREAMPLACE_TENSOR_DATA_PTR(large_net_ids, int),
            large_net_ids.numel(), num_pins, side_k,
            DREAMPLACE_TENSOR_DATA_PTR(d, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rho_pin, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(partial_wl, scalar_t));
      });

  at::Tensor wl;
  if (deterministic_flag) {
    DREAMPLACE_DISPATCH_FLOATING_TYPES(
        partial_wl, "moreauDeterministicReduceCuda", [&] {
          wl = moreau_deterministic_reduce_cuda<scalar_t>(partial_wl);
        });
  } else {
    wl = partial_wl.sum();
  }
  return {wl, d, rho_pin};
}

std::vector<at::Tensor> moreau_range_wirelength_forward_reference_for_test(
    at::Tensor pin_pos, at::Tensor lam, at::Tensor flat_netpin,
    at::Tensor netpin_start, at::Tensor rho_net, at::Tensor rho_pin_net,
    at::Tensor net_weights, at::Tensor net_mask, int deterministic_flag,
    int side_k) {
  CHECK_FLAT_CUDA(pin_pos);
  CHECK_EVEN(pin_pos);
  CHECK_CONTIGUOUS(pin_pos);
  CHECK_FLAT_CUDA(lam);
  CHECK_CONTIGUOUS(lam);
  CHECK_FLAT_CUDA(flat_netpin);
  CHECK_CONTIGUOUS(flat_netpin);
  CHECK_FLAT_CUDA(netpin_start);
  CHECK_CONTIGUOUS(netpin_start);
  CHECK_FLAT_CUDA(rho_net);
  CHECK_CONTIGUOUS(rho_net);
  CHECK_FLAT_CUDA(rho_pin_net);
  CHECK_CONTIGUOUS(rho_pin_net);
  CHECK_FLAT_CUDA(net_weights);
  CHECK_CONTIGUOUS(net_weights);
  CHECK_FLAT_CUDA(net_mask);
  CHECK_CONTIGUOUS(net_mask);

  int num_pins = pin_pos.numel() / 2;
  int num_nets = netpin_start.numel() - 1;
  at::Tensor d = at::empty_like(pin_pos);
  at::Tensor rho_pin = at::empty_like(pin_pos);
  at::Tensor partial_wl = at::empty({num_nets}, pin_pos.options());
  if (num_pins == 0 || num_nets == 0) {
    return {at::zeros({}, pin_pos.options()), d, rho_pin};
  }

  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      pin_pos, "moreauReferenceForwardCudaLauncher", [&] {
        moreauReferenceForwardCudaLauncher<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(pin_pos, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(lam, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(flat_netpin, int),
            DREAMPLACE_TENSOR_DATA_PTR(netpin_start, int),
            DREAMPLACE_TENSOR_DATA_PTR(rho_net, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rho_pin_net, int),
            DREAMPLACE_TENSOR_DATA_PTR(net_weights, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(net_mask, unsigned char), num_nets,
            num_pins, side_k, DREAMPLACE_TENSOR_DATA_PTR(d, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rho_pin, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(partial_wl, scalar_t));
      });
  at::Tensor wl = deterministic_flag
      ? moreau_host_reference_reduce(partial_wl)
      : partial_wl.sum();
  return {wl, d, rho_pin};
}

at::Tensor moreau_range_wirelength_deterministic_reduce_for_test(
    at::Tensor partial_wl) {
  CHECK_FLAT_CUDA(partial_wl);
  CHECK_CONTIGUOUS(partial_wl);
  at::Tensor wl;
  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      partial_wl, "moreauDeterministicReduceCudaTest", [&] {
        wl = moreau_deterministic_reduce_cuda<scalar_t>(partial_wl);
      });
  return wl;
}

at::Tensor moreau_range_wirelength_backward(
    at::Tensor scale, at::Tensor rho_pin, at::Tensor d) {
  CHECK_CUDA(scale);
  CHECK_CONTIGUOUS(scale);
  CHECK_FLAT_CUDA(rho_pin);
  CHECK_CONTIGUOUS(rho_pin);
  CHECK_FLAT_CUDA(d);
  CHECK_CONTIGUOUS(d);
  AT_ASSERTM(scale.numel() == 1, "scale must be scalar");
  AT_ASSERTM(rho_pin.numel() == d.numel(), "rho_pin and d must match");

  at::Tensor grad_pin = at::empty_like(d);
  DREAMPLACE_DISPATCH_FLOATING_TYPES(d, "moreauBackwardCudaLauncher", [&] {
    moreauBackwardCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(scale, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(rho_pin, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(d, scalar_t), d.numel(),
        DREAMPLACE_TENSOR_DATA_PTR(grad_pin, scalar_t));
  });
  return grad_pin;
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::moreau_range_wirelength_forward,
        "Moreau range wirelength forward (CUDA)");
  m.def("backward", &DREAMPLACE_NAMESPACE::moreau_range_wirelength_backward,
        "Moreau range wirelength backward (CUDA)");
  m.def("_forward_reference_for_test",
        &DREAMPLACE_NAMESPACE::moreau_range_wirelength_forward_reference_for_test,
        "Frozen one-block-per-net Moreau reference (CUDA tests only)");
  m.def("_deterministic_reduce_for_test",
        &DREAMPLACE_NAMESPACE::moreau_range_wirelength_deterministic_reduce_for_test,
        "Production deterministic reduction (CUDA tests only)");
  m.def("_host_reference_reduce_for_test",
        &DREAMPLACE_NAMESPACE::moreau_host_reference_reduce,
        "Historical host deterministic reduction (CUDA tests only)");
}
