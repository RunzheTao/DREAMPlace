/**
 * CPU forward for Moreau range wirelength (x then y, 2P layout).
 */
#include "moreau_range_wirelength/src/moreau_range_wirelength_common.h"
#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
void moreauForwardLauncher(const T* pin_pos, const T* lam, const int* flat_netpin,
                           const int* netpin_start, const T* rho_net,
                           const int* rho_pin_net,
                           const T* net_weights, const unsigned char* net_mask,
                           int num_nets, int num_pins, int num_threads, int side_k,
                           T* d, T* rho_pin, T* wl_out) {
  T wl = 0;
#pragma omp parallel num_threads(num_threads)
  {
    T z[ALM_MAX_NET_DEGREE];
    T dloc[ALM_MAX_NET_DEGREE];
    T ascending[ALM_MAX_NET_DEGREE];
    T desc[ALM_MAX_NET_DEGREE];
    T d_sorted[ALM_MAX_NET_DEGREE];
    int order[ALM_MAX_NET_DEGREE];
    T local_wl = 0;
    const T* x = pin_pos;
    const T* y = pin_pos + num_pins;
    const T* lam_x = lam;
    const T* lam_y = lam + num_pins;
    T* dx = d;
    T* dy = d + num_pins;
    T* rho_x = rho_pin;
    T* rho_y = rho_pin + num_pins;

#pragma omp for schedule(dynamic, 8)
    for (int net = 0; net < num_nets; ++net) {
      int begin = netpin_start[net];
      int end = netpin_start[net + 1];
      if (!net_mask[net] || end <= begin) {
        for (int j = begin; j < end; ++j) {
          int pin = flat_netpin[j];
          dx[pin] = 0;
          dy[pin] = 0;
          rho_x[pin] = rho_net[rho_pin_net[pin]];
          rho_y[pin] = rho_x[pin];
        }
        continue;
      }
      T rho_e = rho_net[net];
      T w = net_weights[net];
      local_wl += alm_moreau::net_axis_forward(
          x, lam_x, flat_netpin, begin, end, rho_e, w, rho_net, rho_pin_net,
          dx, rho_x, z, dloc, order, ascending, desc, d_sorted, side_k);
      local_wl += alm_moreau::net_axis_forward(
          y, lam_y, flat_netpin, begin, end, rho_e, w, rho_net, rho_pin_net,
          dy, rho_y, z, dloc, order, ascending, desc, d_sorted, side_k);
    }
#pragma omp atomic
    wl += local_wl;
  }
  *wl_out = wl;
}

std::vector<at::Tensor> moreau_range_wirelength_forward(
    at::Tensor pin_pos, at::Tensor lam, at::Tensor flat_netpin,
    at::Tensor netpin_start, at::Tensor rho_net, at::Tensor rho_pin_net,
    at::Tensor net_weights, at::Tensor net_mask, int side_k) {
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
  at::Tensor d = at::zeros_like(pin_pos);
  at::Tensor rho_pin = at::zeros_like(pin_pos);
  at::Tensor wl = at::zeros({}, pin_pos.options());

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
            num_pins, at::get_num_threads(), side_k,
            DREAMPLACE_TENSOR_DATA_PTR(d, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(rho_pin, scalar_t),
            DREAMPLACE_TENSOR_DATA_PTR(wl, scalar_t));
      });
  return {wl, d, rho_pin};
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::moreau_range_wirelength_forward,
        "Moreau range wirelength forward (CPU)");
}
