/**
 * CUDA binding for footprint-triangle density.
 */
#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T>
int triangleDensityForwardCudaLauncher(
    const T* x, const T* y, const T* size_x, const T* size_y, const T* areas,
    int num_nodes, int num_movable_nodes, int num_filler_nodes, T xl, T yl,
    T xh, T yh, T bin_size_x, T bin_size_y, T r, int num_bins_x,
    int num_bins_y, int deterministic_flag, T* density);

template <typename T>
int triangleDensityBackwardCudaLauncher(
    const T* act, const T* x, const T* y, const T* size_x, const T* size_y,
    const T* areas, int num_nodes, int num_movable_nodes, int num_filler_nodes,
    T xl, T yl, T xh, T yh, T bin_size_x, T bin_size_y, T r, int num_bins_x,
    int num_bins_y, T* grad_x, T* grad_y);

at::Tensor triangle_density_forward(
    at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y,
    at::Tensor areas, double xl, double yl, double xh, double yh,
    double bin_size_x, double bin_size_y, double r, int num_bins_x,
    int num_bins_y, int num_movable_nodes, int num_filler_nodes,
    int deterministic_flag) {
  CHECK_FLAT_CUDA(pos);
  CHECK_EVEN(pos);
  CHECK_CONTIGUOUS(pos);
  CHECK_FLAT_CUDA(node_size_x);
  CHECK_CONTIGUOUS(node_size_x);
  CHECK_FLAT_CUDA(node_size_y);
  CHECK_CONTIGUOUS(node_size_y);
  CHECK_FLAT_CUDA(areas);
  CHECK_CONTIGUOUS(areas);

  int num_nodes = pos.numel() / 2;
  int num_bins = num_bins_x * num_bins_y;
  at::Tensor density_map = at::zeros({num_bins}, pos.options());

  DREAMPLACE_DISPATCH_FLOATING_TYPES(pos, "triangleDensityForwardCuda", [&] {
    triangleDensityForwardCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t) + num_nodes,
        DREAMPLACE_TENSOR_DATA_PTR(node_size_x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(node_size_y, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(areas, scalar_t), num_nodes,
        num_movable_nodes, num_filler_nodes, static_cast<scalar_t>(xl),
        static_cast<scalar_t>(yl), static_cast<scalar_t>(xh),
        static_cast<scalar_t>(yh), static_cast<scalar_t>(bin_size_x),
        static_cast<scalar_t>(bin_size_y), static_cast<scalar_t>(r), num_bins_x,
        num_bins_y, deterministic_flag,
        DREAMPLACE_TENSOR_DATA_PTR(density_map, scalar_t));
  });
  return density_map;
}

at::Tensor triangle_density_backward(
    at::Tensor act, at::Tensor pos, at::Tensor node_size_x,
    at::Tensor node_size_y, at::Tensor areas, double xl, double yl, double xh,
    double yh, double bin_size_x, double bin_size_y, double r, int num_bins_x,
    int num_bins_y, int num_movable_nodes, int num_filler_nodes) {
  CHECK_FLAT_CUDA(pos);
  CHECK_EVEN(pos);
  CHECK_CONTIGUOUS(pos);
  CHECK_FLAT_CUDA(act);
  CHECK_CONTIGUOUS(act);

  int num_nodes = pos.numel() / 2;
  at::Tensor grad = at::zeros_like(pos);

  DREAMPLACE_DISPATCH_FLOATING_TYPES(pos, "triangleDensityBackwardCuda", [&] {
    triangleDensityBackwardCudaLauncher<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(act, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t) + num_nodes,
        DREAMPLACE_TENSOR_DATA_PTR(node_size_x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(node_size_y, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(areas, scalar_t), num_nodes,
        num_movable_nodes, num_filler_nodes, static_cast<scalar_t>(xl),
        static_cast<scalar_t>(yl), static_cast<scalar_t>(xh),
        static_cast<scalar_t>(yh), static_cast<scalar_t>(bin_size_x),
        static_cast<scalar_t>(bin_size_y), static_cast<scalar_t>(r), num_bins_x,
        num_bins_y, DREAMPLACE_TENSOR_DATA_PTR(grad, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(grad, scalar_t) + num_nodes);
  });
  return grad;
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::triangle_density_forward,
        "triangle density forward (CUDA)");
  m.def("backward", &DREAMPLACE_NAMESPACE::triangle_density_backward,
        "triangle density backward (CUDA)");
}
