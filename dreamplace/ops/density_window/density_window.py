"""Python glue for the density-window C++/CUDA operators.

Residual, C_j / C_j^T, W6.1 integral, and gradients live in src/.
This file only dispatches and packages results.
"""

from __future__ import print_function

try:
    import dreamplace.ops.density_window.density_window_cpp as density_window_cpp
except ImportError:
    density_window_cpp = None

try:
    import dreamplace.configure as configure
    _cuda = configure.compile_configurations.get("CUDA_FOUND") == "TRUE"
except Exception:
    _cuda = False

if _cuda:
    try:
        import dreamplace.ops.density_window.density_window_cuda as density_window_cuda
    except ImportError:
        density_window_cuda = None
else:
    density_window_cuda = None


def _require_cpp():
    if density_window_cpp is None:
        raise ImportError(
            "density_window_cpp is not built; compile dreamplace/ops/density_window")
    return density_window_cpp


def evaluate_hierarchy(dim, xl, xh, yl, yh, s_min, rho_t, x, w, y=None, h=None,
                       macro=None, fix=None):
    cpp = _require_cpp()
    y = y or []
    h = h or []
    macro = macro or []
    fx = fy = fw = fh = []
    if fix:
        fx, fy, fw, fh = fix
    return cpp.evaluate_hierarchy(int(dim), float(xl), float(xh), float(yl), float(yh),
                                  float(s_min), float(rho_t), list(x), list(y), list(w),
                                  list(h), list(macro), list(fx), list(fy), list(fw),
                                  list(fh))


def metrics(dim, xl, xh, yl, yh, s_min, rho_t, x, w, y=None, h=None, macro=None,
            fix=None):
    cpp = _require_cpp()
    y = y or []
    h = h or []
    macro = macro or []
    fx = fy = fw = fh = []
    if fix:
        fx, fy, fw, fh = fix
    return cpp.metrics(int(dim), float(xl), float(xh), float(yl), float(yh),
                       float(s_min), float(rho_t), list(x), list(y), list(w), list(h),
                       list(macro), list(fx), list(fy), list(fw), list(fh))


class DensityWindow(object):
    """Prototype handle. Not wired into official placer scoring."""

    def __init__(self, dim, xl, xh, yl, yh, s_min, rho_t=1.0):
        self.dim = int(dim)
        self.xl = float(xl)
        self.xh = float(xh)
        self.yl = float(yl)
        self.yh = float(yh)
        self.s_min = float(s_min)
        self.rho_t = float(rho_t)

    def residuals(self, x, w, y=None, h=None, macro=None, fix=None):
        return evaluate_hierarchy(self.dim, self.xl, self.xh, self.yl, self.yh,
                                  self.s_min, self.rho_t, x, w, y, h, macro, fix)

    def metrics(self, x, w, y=None, h=None, macro=None, fix=None):
        return metrics(self.dim, self.xl, self.xh, self.yl, self.yh, self.s_min,
                       self.rho_t, x, w, y, h, macro, fix)
