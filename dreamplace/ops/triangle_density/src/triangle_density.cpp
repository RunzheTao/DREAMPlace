/**
 * CPU footprint-triangle density scatter and act-weighted force.
 * Deterministic accumulation copies electric_density_map.cpp:117-148.
 */
#include <cmath>
#include <vector>

#include "triangle_density/src/triangle_density_common.h"
#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

template <typename T, typename AtomicOp>
void scatter_cells(const T* x, const T* y, const T* size_x, const T* size_y,
                   const T* areas, int begin, int end, T xl, T yl, T xh, T yh,
                   T bin_size_x, T bin_size_y, T r, int num_bins_x,
                   int num_bins_y, int num_threads, AtomicOp atomic_add_op,
                   typename AtomicOp::type* density) {
  T inv_x = 1 / bin_size_x;
  T inv_y = 1 / bin_size_y;
#pragma omp parallel for num_threads(num_threads) schedule(dynamic, 16)
  for (int i = begin; i < end; ++i) {
    T clx = x[i] - size_x[i] * static_cast<T>(0.5);
    T chx = x[i] + size_x[i] * static_cast<T>(0.5);
    T cly = y[i] - size_y[i] * static_cast<T>(0.5);
    T chy = y[i] + size_y[i] * static_cast<T>(0.5);
    int ax, bx, ay, by;
    alm_density::bin_range(clx, chx, xl, r, inv_x, num_bins_x, &ax, &bx);
    alm_density::bin_range(cly, chy, yl, r, inv_y, num_bins_y, &ay, &by);
    T area = areas[i];
    auto visit_x = [&](int bxi) {
      T e0x = alm_density::bin_edge(bxi, xl, bin_size_x, num_bins_x);
      T e1x = alm_density::bin_edge(bxi + 1, xl, bin_size_x, num_bins_x);
      T Wx = alm_density::bin_weight(bxi, num_bins_x, e0x, e1x, clx, chx, r);
      auto visit_y = [&](int byi) {
        T e0y = alm_density::bin_edge(byi, yl, bin_size_y, num_bins_y);
        T e1y = alm_density::bin_edge(byi + 1, yl, bin_size_y, num_bins_y);
        T Wy = alm_density::bin_weight(byi, num_bins_y, e0y, e1y, cly, chy, r);
        atomic_add_op(&density[bxi * num_bins_y + byi], area * Wx * Wy);
      };
      visit_y(0);
      for (int iy = ay; iy < by; ++iy) {
        if (iy != 0 && iy != num_bins_y - 1) {
          visit_y(iy);
        }
      }
      if (num_bins_y > 1) {
        visit_y(num_bins_y - 1);
      }
    };
    visit_x(0);
    for (int ix = ax; ix < bx; ++ix) {
      if (ix != 0 && ix != num_bins_x - 1) {
        visit_x(ix);
      }
    }
    if (num_bins_x > 1) {
      visit_x(num_bins_x - 1);
    }
  }
}

at::Tensor triangle_density_forward(
    at::Tensor pos, at::Tensor node_size_x, at::Tensor node_size_y,
    at::Tensor areas, double xl, double yl, double xh, double yh,
    double bin_size_x, double bin_size_y, double r, int num_bins_x,
    int num_bins_y, int num_movable_nodes, int num_filler_nodes,
    int deterministic_flag) {
  CHECK_FLAT_CPU(pos);
  CHECK_EVEN(pos);
  CHECK_CONTIGUOUS(pos);
  CHECK_FLAT_CPU(node_size_x);
  CHECK_CONTIGUOUS(node_size_x);
  CHECK_FLAT_CPU(node_size_y);
  CHECK_CONTIGUOUS(node_size_y);
  CHECK_FLAT_CPU(areas);
  CHECK_CONTIGUOUS(areas);

  int num_nodes = pos.numel() / 2;
  int num_bins = num_bins_x * num_bins_y;
  at::Tensor density_map = at::zeros({num_bins}, pos.options());

  double diearea = (xh - xl) * (yh - yl);
  int integer_bits =
      DREAMPLACE_STD_NAMESPACE::max((int)ceil(log2(diearea)) + 1, 32);
  int fraction_bits = DREAMPLACE_STD_NAMESPACE::max(64 - integer_bits, 0);
  long scale_factor = (1L << fraction_bits);
  int num_threads = at::get_num_threads();

#define CALL_DENSITY(begin, end, atomic_op, buf)                               \
  scatter_cells<scalar_t>(                                                     \
      DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t),                               \
      DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t) + num_nodes,                   \
      DREAMPLACE_TENSOR_DATA_PTR(node_size_x, scalar_t),                       \
      DREAMPLACE_TENSOR_DATA_PTR(node_size_y, scalar_t),                       \
      DREAMPLACE_TENSOR_DATA_PTR(areas, scalar_t), begin, end,                 \
      static_cast<scalar_t>(xl), static_cast<scalar_t>(yl),                    \
      static_cast<scalar_t>(xh), static_cast<scalar_t>(yh),                    \
      static_cast<scalar_t>(bin_size_x), static_cast<scalar_t>(bin_size_y),    \
      static_cast<scalar_t>(r), num_bins_x, num_bins_y, num_threads,           \
      atomic_op, buf)

  DREAMPLACE_DISPATCH_FLOATING_TYPES(pos, "triangleDensityForward", [&] {
    if (deterministic_flag) {
      std::vector<long> buf(num_bins, 0);
      AtomicAdd<long> atomic_add_op(scale_factor);
      CALL_DENSITY(0, num_movable_nodes, atomic_add_op, buf.data());
      if (num_filler_nodes) {
        CALL_DENSITY(num_nodes - num_filler_nodes, num_nodes, atomic_add_op,
                     buf.data());
      }
      scaleAdd(DREAMPLACE_TENSOR_DATA_PTR(density_map, scalar_t), buf.data(),
               1.0 / scale_factor, num_bins, num_threads);
    } else {
      auto buf = DREAMPLACE_TENSOR_DATA_PTR(density_map, scalar_t);
      AtomicAdd<scalar_t> atomic_add_op;
      CALL_DENSITY(0, num_movable_nodes, atomic_add_op, buf);
      if (num_filler_nodes) {
        CALL_DENSITY(num_nodes - num_filler_nodes, num_nodes, atomic_add_op,
                     buf);
      }
    }
  });
#undef CALL_DENSITY
  return density_map;
}

template <typename T>
void force_cells(const T* x, const T* y, const T* size_x, const T* size_y,
                 const T* areas, const T* act, int begin, int end, T xl, T yl,
                 T xh, T yh, T bin_size_x, T bin_size_y, T r, int num_bins_x,
                 int num_bins_y, int num_threads, T* gx, T* gy) {
  T inv_x = 1 / bin_size_x;
  T inv_y = 1 / bin_size_y;
#pragma omp parallel for num_threads(num_threads) schedule(dynamic, 16)
  for (int i = begin; i < end; ++i) {
    T clx = x[i] - size_x[i] * static_cast<T>(0.5);
    T chx = x[i] + size_x[i] * static_cast<T>(0.5);
    T cly = y[i] - size_y[i] * static_cast<T>(0.5);
    T chy = y[i] + size_y[i] * static_cast<T>(0.5);
    int ax, bx, ay, by;
    alm_density::bin_range(clx, chx, xl, r, inv_x, num_bins_x, &ax, &bx);
    alm_density::bin_range(cly, chy, yl, r, inv_y, num_bins_y, &ay, &by);
    T area = areas[i];
    T acc_x = 0;
    T acc_y = 0;
    for (int pass_x = 0; pass_x < 3; ++pass_x) {
      int ix_lo = 0;
      int ix_hi = 0;
      if (pass_x == 0) {
        ix_lo = 0;
        ix_hi = 1;
      } else if (pass_x == 1) {
        ix_lo = ax;
        ix_hi = bx;
      } else if (num_bins_x > 1) {
        ix_lo = num_bins_x - 1;
        ix_hi = num_bins_x;
      }
      for (int bxi = ix_lo; bxi < ix_hi; ++bxi) {
        if (pass_x == 1 && (bxi == 0 || bxi == num_bins_x - 1)) {
          continue;
        }
        T e0x = alm_density::bin_edge(bxi, xl, bin_size_x, num_bins_x);
        T e1x = alm_density::bin_edge(bxi + 1, xl, bin_size_x, num_bins_x);
        T Wx = alm_density::bin_weight(bxi, num_bins_x, e0x, e1x, clx, chx, r);
        T dWx = alm_density::dW_dcenter(bxi, num_bins_x, e0x, e1x, clx, chx, r);
        for (int pass_y = 0; pass_y < 3; ++pass_y) {
          int iy_lo = 0;
          int iy_hi = 0;
          if (pass_y == 0) {
            iy_lo = 0;
            iy_hi = 1;
          } else if (pass_y == 1) {
            iy_lo = ay;
            iy_hi = by;
          } else if (num_bins_y > 1) {
            iy_lo = num_bins_y - 1;
            iy_hi = num_bins_y;
          }
          for (int byi = iy_lo; byi < iy_hi; ++byi) {
            if (pass_y == 1 && (byi == 0 || byi == num_bins_y - 1)) {
              continue;
            }
            T e0y = alm_density::bin_edge(byi, yl, bin_size_y, num_bins_y);
            T e1y = alm_density::bin_edge(byi + 1, yl, bin_size_y, num_bins_y);
            T Wy =
                alm_density::bin_weight(byi, num_bins_y, e0y, e1y, cly, chy, r);
            T dWy =
                alm_density::dW_dcenter(byi, num_bins_y, e0y, e1y, cly, chy, r);
            T a = act[bxi * num_bins_y + byi];
            acc_x += a * area * dWx * Wy;
            acc_y += a * area * Wx * dWy;
          }
        }
      }
    }
    gx[i] = acc_x;
    gy[i] = acc_y;
  }
}

at::Tensor triangle_density_backward(
    at::Tensor act, at::Tensor pos, at::Tensor node_size_x,
    at::Tensor node_size_y, at::Tensor areas, double xl, double yl, double xh,
    double yh, double bin_size_x, double bin_size_y, double r, int num_bins_x,
    int num_bins_y, int num_movable_nodes, int num_filler_nodes) {
  CHECK_FLAT_CPU(pos);
  CHECK_EVEN(pos);
  CHECK_CONTIGUOUS(pos);
  CHECK_FLAT_CPU(act);
  CHECK_CONTIGUOUS(act);

  int num_nodes = pos.numel() / 2;
  at::Tensor grad = at::zeros_like(pos);
  int num_threads = at::get_num_threads();

  DREAMPLACE_DISPATCH_FLOATING_TYPES(pos, "triangleDensityBackward", [&] {
    const scalar_t* x = DREAMPLACE_TENSOR_DATA_PTR(pos, scalar_t);
    force_cells<scalar_t>(
        x, x + num_nodes, DREAMPLACE_TENSOR_DATA_PTR(node_size_x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(node_size_y, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(areas, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(act, scalar_t), 0, num_movable_nodes,
        static_cast<scalar_t>(xl), static_cast<scalar_t>(yl),
        static_cast<scalar_t>(xh), static_cast<scalar_t>(yh),
        static_cast<scalar_t>(bin_size_x), static_cast<scalar_t>(bin_size_y),
        static_cast<scalar_t>(r), num_bins_x, num_bins_y, num_threads,
        DREAMPLACE_TENSOR_DATA_PTR(grad, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(grad, scalar_t) + num_nodes);
    if (num_filler_nodes) {
      force_cells<scalar_t>(
          x, x + num_nodes, DREAMPLACE_TENSOR_DATA_PTR(node_size_x, scalar_t),
          DREAMPLACE_TENSOR_DATA_PTR(node_size_y, scalar_t),
          DREAMPLACE_TENSOR_DATA_PTR(areas, scalar_t),
          DREAMPLACE_TENSOR_DATA_PTR(act, scalar_t),
          num_nodes - num_filler_nodes, num_nodes, static_cast<scalar_t>(xl),
          static_cast<scalar_t>(yl), static_cast<scalar_t>(xh),
          static_cast<scalar_t>(yh), static_cast<scalar_t>(bin_size_x),
          static_cast<scalar_t>(bin_size_y), static_cast<scalar_t>(r),
          num_bins_x, num_bins_y, num_threads,
          DREAMPLACE_TENSOR_DATA_PTR(grad, scalar_t),
          DREAMPLACE_TENSOR_DATA_PTR(grad, scalar_t) + num_nodes);
    }
  });
  return grad;
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::triangle_density_forward,
        "triangle density forward (CPU)");
  m.def("backward", &DREAMPLACE_NAMESPACE::triangle_density_backward,
        "triangle density backward (CPU)");
}
