/**
 * CUDA binding for S1-G tail geometry.
 */
#include <algorithm>
#include <cmath>
#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
int tailGeomForwardCudaLauncher(const T* pin_pos, const int* flat_netpin,
                                const int* netpin_start, const T* net_weights,
                                const unsigned char* net_mask,
                                const T* gamma_net, int num_nets, int num_pins,
                                int mode, T alpha, int kmin, int kmax, T sigma,
                                int pending, T* log_yp_x, T* log_ym_x,
                                T* log_yp_y, T* log_ym_y, T* pin_grad,
                                T* partial_wl);

std::vector<at::Tensor> alm_tail_geometry_forward(
    at::Tensor pin_pos, at::Tensor flat_netpin, at::Tensor netpin_start,
    at::Tensor net_weights, at::Tensor net_mask, at::Tensor gamma_net,
    int mode, double alpha, int kmin, int kmax, double sigma, int pending,
    at::Tensor log_yp_x, at::Tensor log_ym_x, at::Tensor log_yp_y,
    at::Tensor log_ym_y, int deterministic_flag) {
  CHECK_FLAT_CUDA(pin_pos);
  CHECK_EVEN(pin_pos);
  CHECK_CONTIGUOUS(pin_pos);
  CHECK_FLAT_CUDA(flat_netpin);
  CHECK_CONTIGUOUS(flat_netpin);
  CHECK_FLAT_CUDA(netpin_start);
  CHECK_CONTIGUOUS(netpin_start);
  CHECK_FLAT_CUDA(net_weights);
  CHECK_CONTIGUOUS(net_weights);
  CHECK_FLAT_CUDA(net_mask);
  CHECK_CONTIGUOUS(net_mask);
  CHECK_FLAT_CUDA(gamma_net);
  CHECK_CONTIGUOUS(gamma_net);

  int num_pins = pin_pos.numel() / 2;
  int num_nets = netpin_start.numel() - 1;
  at::Tensor pin_grad = at::zeros_like(pin_pos);
  at::Tensor partial_wl = at::zeros({num_nets}, pin_pos.options());

  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      pin_pos, "tailGeomForwardCudaLauncher", [&] {
        tailGeomForwardCudaLauncher<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(pin_pos, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(flat_netpin, int),
            DREAMPLACE_TENSOR_DATA_PTR(netpin_start, int),
            DREAMPLACE_TENSOR_DATA_PTR(net_weights, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(net_mask, unsigned char),
            DREAMPLACE_TENSOR_DATA_PTR(gamma_net, scalar_t), num_nets, num_pins,
            mode, static_cast<scalar_t>(alpha), kmin, kmax,
            static_cast<scalar_t>(sigma), pending,
            log_yp_x.defined() && log_yp_x.numel()
                ? DREAMPLACE_TENSOR_DATA_PTR(log_yp_x, scalar_t)
                : nullptr,
            log_ym_x.defined() && log_ym_x.numel()
                ? DREAMPLACE_TENSOR_DATA_PTR(log_ym_x, scalar_t)
                : nullptr,
            log_yp_y.defined() && log_yp_y.numel()
                ? DREAMPLACE_TENSOR_DATA_PTR(log_yp_y, scalar_t)
                : nullptr,
            log_ym_y.defined() && log_ym_y.numel()
                ? DREAMPLACE_TENSOR_DATA_PTR(log_ym_y, scalar_t)
                : nullptr,
            DREAMPLACE_TENSOR_DATA_PTR(pin_grad, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(partial_wl, scalar_t));
      });

  at::Tensor wl;
  if (deterministic_flag) {
    at::Tensor cpu = partial_wl.cpu();
    double absmax = 0;
    DREAMPLACE_DISPATCH_FLOATING_TYPES(cpu, "tailGeomDetAbsmax", [&] {
      const scalar_t* p = DREAMPLACE_TENSOR_DATA_PTR(cpu, scalar_t);
      for (int i = 0; i < num_nets; ++i) {
        double v = std::abs(static_cast<double>(p[i]));
        if (v > absmax) {
          absmax = v;
        }
      }
    });
    int integer_bits = std::max(
        static_cast<int>(std::ceil(std::log2(absmax * num_nets + 1.0))) + 1, 32);
    int fraction_bits = std::max(64 - integer_bits, 0);
    long scale = 1L << fraction_bits;
    long acc = 0;
    DREAMPLACE_DISPATCH_FLOATING_TYPES(cpu, "tailGeomDetSum", [&] {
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
  return {wl, pin_grad};
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::alm_tail_geometry_forward,
        "ALM tail geometry forward (CUDA)");
}
