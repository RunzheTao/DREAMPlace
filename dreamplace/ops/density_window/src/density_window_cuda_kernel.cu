#include "density_window_common.h"

#include <cuda_runtime.h>

namespace dreamplace {
namespace density_window {

__global__ void finest_residual_kernel(int nwin, int dim, int ncell, int nfix, int nx,
                                       int ny, double xl, double xh, double yl, double yh,
                                       double s, double delta, double rho_t, double s_min,
                                       const double* x, const double* y, const double* w,
                                       const double* h, const int* macro,
                                       const double* fx, const double* fy,
                                       const double* fw, const double* fh, double* g0) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nwin) {
        return;
    }
    WindowProblem p;
    p.dim = dim;
    p.xl = xl;
    p.xh = xh;
    p.yl = yl;
    p.yh = yh;
    p.s_min = s_min;
    p.rho_t = rho_t;
    p.nscale = 1;
    p.levels[0].s = s;
    p.levels[0].delta = delta;
    p.levels[0].nx = nx;
    p.levels[0].ny = ny;
    p.levels[0].nwin = nwin;
    p.levels[0].dim = dim;
    int ix = 0;
    int iy = 0;
    unflatten(i, nx, ny, dim, &ix, &iy);
    double ux = window_origin(xl, ix, delta);
    double uy = (dim == 1) ? 0.0 : window_origin(yl, iy, delta);
    g0[i] = residual_soft(p, 0, ux, uy, x, y, w, h, macro, ncell, fx, fy, fw, fh, nfix);
}

__global__ void jt_b0_kernel(int ncell, int nwin, int dim, double xl, double yl, int nx,
                             int ny, double s, double delta, double s_min, double rho_t,
                             const double* x, const double* y, const double* w,
                             const double* h, const int* macro, const double* b0,
                             double* gx, double* gy) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncell) {
        return;
    }
    double accx = 0;
    double accy = 0;
    const double ww = w[c];
    const double hh = (dim == 2 && h) ? h[c] : 1.0;
    const double wt = cell_density_weight(ww, hh, s_min, rho_t, macro ? macro[c] : 0);
    for (int i = 0; i < nwin; ++i) {
        const double bi = b0[i];
        if (bi == 0.0) {
            continue;
        }
        int ix = 0;
        int iy = 0;
        unflatten(i, nx, ny, dim, &ix, &iy);
        double ux = window_origin(xl, ix, delta);
        double uy = (dim == 1) ? 0.0 : window_origin(yl, iy, delta);
        if (dim == 1) {
            accx += bi * wt * d_soft_overlap_dx(x[c], ww, ux, s, delta);
        } else {
            const double Lx = soft_overlap_1d(x[c], ww, ux, s, delta);
            const double Ly = soft_overlap_1d(y[c], hh, uy, s, delta);
            const double dLx = d_soft_overlap_dx(x[c], ww, ux, s, delta);
            const double dLy = d_soft_overlap_dx(y[c], hh, uy, s, delta);
            accx += bi * wt * dLx * Ly;
            accy += bi * wt * Lx * dLy;
        }
    }
    gx[c] = accx;
    if (dim == 2 && gy) {
        gy[c] = accy;
    }
}

void launch_finest_residual_cuda(int nwin, int dim, int ncell, int nfix, int nx, int ny,
                                 double xl, double xh, double yl, double yh, double s,
                                 double delta, double rho_t, double s_min, const double* x,
                                 const double* y, const double* w, const double* h,
                                 const int* macro, const double* fx, const double* fy,
                                 const double* fw, const double* fh, double* g0) {
    int block = 128;
    int grid = (nwin + block - 1) / block;
    if (nwin <= 0) {
        return;
    }
    finest_residual_kernel<<<grid, block>>>(nwin, dim, ncell, nfix, nx, ny, xl, xh, yl,
                                            yh, s, delta, rho_t, s_min, x, y, w, h,
                                            macro, fx, fy, fw, fh, g0);
}

__global__ void csr_apply_kernel(int n_out, const int* row_ptr, const int* cols,
                                 const double* vals, const double* xin, double* xout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) {
        return;
    }
    double acc = 0;
    const int b = row_ptr[i];
    const int e = row_ptr[i + 1];
    for (int t = b; t < e; ++t) {
        acc += vals[t] * xin[cols[t]];
    }
    xout[i] = acc;
}

__device__ inline void atomic_add_double(double* address, double val) {
#if __CUDA_ARCH__ >= 600
    atomicAdd(address, val);
#else
    unsigned long long int* ptr =
        reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *ptr;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(ptr, assumed,
                        __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
}

__global__ void csr_apply_T_kernel(int n_coarse, const int* row_ptr, const int* cols,
                                   const double* vals, const double* bin, double* bout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_coarse) {
        return;
    }
    const double bc = bin[i];
    if (bc == 0.0) {
        return;
    }
    const int b = row_ptr[i];
    const int e = row_ptr[i + 1];
    for (int t = b; t < e; ++t) {
        atomic_add_double(bout + cols[t], vals[t] * bc);
    }
}

void launch_csr_apply_cuda(int n_out, const int* row_ptr, const int* cols,
                           const double* vals, const double* xin, double* xout) {
    if (n_out <= 0) {
        return;
    }
    int block = 128;
    int grid = (n_out + block - 1) / block;
    csr_apply_kernel<<<grid, block>>>(n_out, row_ptr, cols, vals, xin, xout);
}

void launch_csr_apply_T_cuda(int n_coarse, int n_fine, const int* row_ptr, const int* cols,
                             const double* vals, const double* bin, double* bout) {
    (void)n_fine;
    if (n_coarse <= 0) {
        return;
    }
    int block = 128;
    int grid = (n_coarse + block - 1) / block;
    csr_apply_T_kernel<<<grid, block>>>(n_coarse, row_ptr, cols, vals, bin, bout);
}

void launch_jt_b0_cuda(int ncell, int nwin, int dim, double xl, double yl, int nx, int ny,
                       double s, double delta, double s_min, double rho_t, const double* x,
                       const double* y, const double* w, const double* h, const int* macro,
                       const double* b0, double* gx, double* gy) {
    int block = 128;
    int grid = (ncell + block - 1) / block;
    if (ncell <= 0) {
        return;
    }
    jt_b0_kernel<<<grid, block>>>(ncell, nwin, dim, xl, yl, nx, ny, s, delta, s_min,
                                  rho_t, x, y, w, h, macro, b0, gx, gy);
}

}  // namespace density_window
}  // namespace dreamplace
