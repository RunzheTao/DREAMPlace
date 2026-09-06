/**
 * CUDA binding for Moreau range wirelength.
 */
#include <algorithm>
#include <cmath>
#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
int moreauForwardCudaLauncher(const T* pin_pos, const T* lam,
                              const int* flat_netpin, const int* netpin_start,
                              const T* rho_net, const int* rho_pin_net,
                              const T* net_weights,
                              const unsigned char* net_mask, int num_nets,
                              int num_pins, int side_k, T* d, T* rho_pin,
                              T* partial_wl);

std::vector<at::Tensor> moreau_range_wirelength_forward(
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
  AT_ASSERTM(rho_pin_net.numel() == num_pins,
             "rho_pin_net must have one entry per pin");
  at::Tensor d = at::zeros_like(pin_pos);
  at::Tensor rho_pin = at::zeros_like(pin_pos);
  at::Tensor partial_wl = at::zeros({num_nets}, pin_pos.options());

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
            num_pins, side_k, DREAMPLACE_TENSOR_DATA_PTR(d, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rho_pin, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(partial_wl, scalar_t));
      });

  at::Tensor wl;
  if (deterministic_flag) {
    // Fixed-point reduction of the per-net contributions (same pattern as
    // electric_density_map).  Scale is chosen from the magnitude of |wl|.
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
    int integer_bits =
        std::max(static_cast<int>(std::ceil(std::log2(absmax * num_nets + 1.0))) + 1,
                 32);
    int fraction_bits = std::max(64 - integer_bits, 0);
    long scale = 1L << fraction_bits;
    long acc = 0;
    DREAMPLACE_DISPATCH_FLOATING_TYPES(cpu, "moreauDetSum", [&] {
      const scalar_t* p = DREAMPLACE_TENSOR_DATA_PTR(cpu, scalar_t);
      for (int i = 0; i < num_nets; ++i) {
        acc += static_cast<long>(static_cast<double>(p[i]) * scale);
      }
    });
    wl = at::scalar_tensor(static_cast<double>(acc) / static_cast<double>(scale),
                           pin_pos.options());
  } else {
    wl = partial_wl.sum();
  }
  return {wl, d, rho_pin};
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::moreau_range_wirelength_forward,
        "Moreau range wirelength forward (CUDA)");
}
