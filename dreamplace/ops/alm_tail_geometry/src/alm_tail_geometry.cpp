/**
 * CPU forward for S1-G tail geometry (x then y, 2P layout).
 */
#include "alm_tail_geometry/src/alm_tail_geometry_common.h"
#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
void tailGeomForwardLauncher(const T* pin_pos, const int* flat_netpin,
                             const int* netpin_start, const T* net_weights,
                             const unsigned char* net_mask, const T* gamma_net,
                             int num_nets, int num_pins, int num_threads,
                             int mode, T alpha, int kmin, int kmax, T sigma,
                             int pending, T* log_yp_x, T* log_ym_x, T* log_yp_y,
                             T* log_ym_y, T* pin_grad, T* wl_out) {
  T wl = 0;
#pragma omp parallel num_threads(num_threads)
  {
    T z[ALM_MAX_NET_DEGREE];
    T zm[ALM_MAX_NET_DEGREE];
    T yp[ALM_MAX_NET_DEGREE];
    T ym[ALM_MAX_NET_DEGREE];
    T local_wl = 0;
    const T* x = pin_pos;
    const T* y = pin_pos + num_pins;
    T* dx = pin_grad;
    T* dy = pin_grad + num_pins;

#pragma omp for schedule(dynamic, 8)
    for (int net = 0; net < num_nets; ++net) {
      int begin = netpin_start[net];
      int end = netpin_start[net + 1];
      if (!net_mask[net] || end <= begin) {
        continue;
      }
      T g = gamma_net[net];
      T w = net_weights[net];
      local_wl += alm_tail::axis_forward(
          x, flat_netpin, begin, end, g, w, mode, alpha, kmin, kmax, sigma,
          pending, log_yp_x, log_ym_x, dx, z, zm, yp, ym);
      local_wl += alm_tail::axis_forward(
          y, flat_netpin, begin, end, g, w, mode, alpha, kmin, kmax, sigma,
          pending, log_yp_y, log_ym_y, dy, z, zm, yp, ym);
    }
#pragma omp atomic
    wl += local_wl;
  }
  *wl_out = wl;
}

std::vector<at::Tensor> alm_tail_geometry_forward(
    at::Tensor pin_pos, at::Tensor flat_netpin, at::Tensor netpin_start,
    at::Tensor net_weights, at::Tensor net_mask, at::Tensor gamma_net,
    int mode, double alpha, int kmin, int kmax, double sigma, int pending,
    at::Tensor log_yp_x, at::Tensor log_ym_x, at::Tensor log_yp_y,
    at::Tensor log_ym_y) {
  CHECK_FLAT_CPU(pin_pos);
  CHECK_EVEN(pin_pos);
  CHECK_CONTIGUOUS(pin_pos);
  CHECK_FLAT_CPU(flat_netpin);
  CHECK_CONTIGUOUS(flat_netpin);
  CHECK_FLAT_CPU(netpin_start);
  CHECK_CONTIGUOUS(netpin_start);
  CHECK_FLAT_CPU(net_weights);
  CHECK_CONTIGUOUS(net_weights);
  CHECK_FLAT_CPU(net_mask);
  CHECK_CONTIGUOUS(net_mask);
  CHECK_FLAT_CPU(gamma_net);
  CHECK_CONTIGUOUS(gamma_net);

  int num_pins = pin_pos.numel() / 2;
  int num_nets = netpin_start.numel() - 1;
  at::Tensor pin_grad = at::zeros_like(pin_pos);
  at::Tensor wl = at::zeros({}, pin_pos.options());

  DREAMPLACE_DISPATCH_FLOATING_TYPES(
      pin_pos, "tailGeomForwardLauncher", [&] {
        tailGeomForwardLauncher<scalar_t>(
            DREAMPLACE_TENSOR_DATA_PTR(pin_pos, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(flat_netpin, int),
            DREAMPLACE_TENSOR_DATA_PTR(netpin_start, int),
            DREAMPLACE_TENSOR_DATA_PTR(net_weights, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(net_mask, unsigned char),
            DREAMPLACE_TENSOR_DATA_PTR(gamma_net, scalar_t), num_nets, num_pins,
            at::get_num_threads(), mode, static_cast<scalar_t>(alpha), kmin,
            kmax, static_cast<scalar_t>(sigma), pending,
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
            DREAMPLACE_TENSOR_DATA_PTR(wl, scalar_t));
      });
  return {wl, pin_grad};
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::alm_tail_geometry_forward,
        "ALM tail geometry forward (CPU)");
}
