##
# @file   electric_constraint.py
# @brief  D23 constraint-side density field on the electric exact kernel.
#
# Route (d)-py per the frozen spec `docs/dev/phase3_d23_kernel_spec.md`:
#   forward  = static reuse of the protected ElectricDensityMapFunction.forward
#              (deterministic C++/CUDA accumulation, bit-identical to the gate),
#   backward = new pure-PyTorch gather-style act-weighted VJP (movable-only,
#              per-node independent reduction, no scatter/atomic => deterministic).
#
# This file adds no C++/CUDA op and touches neither electric_overflow.py nor src/.
#

import torch
from torch import nn
from torch.autograd import Function

import dreamplace.ops.electric_potential.electric_overflow as electric_overflow


def _bin_edges(lo, bin_size, num_bins, dtype, device):
    idx = torch.arange(num_bins, dtype=dtype, device=device)
    left = lo + idx * bin_size
    return left, left + bin_size


def _box_1d(x, r, dim):
    """Symmetric zero-padded normalised box filter, width 2r+1, along `dim`.

    cumsum + slice difference (no scatter), then a scalar 1/(2r+1) multiply.
    The AVG normalisation is the frozen convention (spec 2 / PF2 ruling): the
    interior DC gain is 1, so the two terms of K live on the same scale and the
    theta anneal is a true interpolation rather than a gain ramp.
    """
    n = x.size(dim)
    pad = [r, r, 0, 0] if dim in (-1, x.dim() - 1) else [0, 0, r, r]
    c = torch.cumsum(torch.nn.functional.pad(x, pad), dim=dim)
    zeros_shape = list(c.shape)
    zeros_shape[dim] = 1
    c = torch.cat(
        [torch.zeros(zeros_shape, dtype=c.dtype, device=c.device), c], dim=dim)
    out = torch.narrow(c, dim, 2 * r + 1, n) - torch.narrow(c, dim, 0, n)
    return out * (1.0 / (2 * r + 1))


def _S_bar(m, r):
    """Separable normalised box filter applied on both axes."""
    return _box_1d(_box_1d(m, r, -1), r, -2)


def metric_apply(v, theta, radius, num_bins_x, num_bins_y):
    """K_theta = (1 - theta) I + theta * S_bar_R^2, applied to a flat bin vector.

    theta == 0 or radius == 0 returns the input object unchanged, so the legacy
    path is bit-identical (and allocation-identical) to the pre-D25 code.
    """
    if theta == 0.0 or radius == 0:
        return v
    m = v.view(num_bins_x, num_bins_y)
    smoothed = _S_bar(_S_bar(m, radius), radius)
    return ((1.0 - theta) * m + theta * smoothed).reshape(-1)


class ElectricConstraintFunction(Function):
    """PHR value/residual on the electric exact kernel; act-weighted VJP."""

    @staticmethod
    def forward(ctx, pos, nu, sigma, op, thresh, theta=0.0, radius=0):
        # D_ex = movable + fixed, exactly the gate's own map (spec 2.1).
        density_map = electric_overflow.ElectricDensityMapFunction.forward(
            pos, op.node_size_x_clamped, op.node_size_y_clamped, op.offset_x,
            op.offset_y, op.ratio, op.bin_center_x, op.bin_center_y,
            op.initial_density_map, op.target_density, op.xl, op.yl, op.xh,
            op.yh, op.bin_size_x, op.bin_size_y, op.num_movable_nodes,
            op.num_filler_nodes, op.padding, op.padding_mask, op.num_bins_x,
            op.num_bins_y, op.num_movable_impacted_bins_x,
            op.num_movable_impacted_bins_y, op.num_filler_impacted_bins_x,
            op.num_filler_impacted_bins_y, op.deterministic_flag,
            op.sorted_node_map)
        num_bins = op.num_bins_x * op.num_bins_y
        bin_area = op.bin_size_x * op.bin_size_y
        if thresh is None:
            # canonical g (spec 2.1): single fp32 path, bit-identical to the gate.
            # g is the value RETURNED (s_fc / last_g read it), so S_fc == ov holds
            # regardless of theta -- the metric only reshapes the act/force path.
            g = density_map.view(num_bins) - op.target_density * bin_area
        else:
            # S1 (alm.cap_util_scale, spec phase3_r15_prereg_draft.md 7.2): static
            # per-bin threshold vector, constructed once by the caller
            # (PlaceObjALM.cap_util_thresh) and handed through unchanged here.
            g = density_map.view(num_bins) - thresh

        # D25: g~ = K(g); act~ = [nu + sigma*g~]+   (spec 4)
        g_metric = metric_apply(g, theta, radius, op.num_bins_x, op.num_bins_y)

        sigma_t = torch.as_tensor(sigma, dtype=g.dtype, device=g.device)
        nu_flat = nu.view(num_bins)
        act = torch.clamp(nu_flat + sigma_t * g_metric, min=0)
        val = (act.square().sum() - nu_flat.square().sum()) / (2 * sigma_t)

        ctx.save_for_backward(act, pos)
        ctx.op = op
        ctx.theta = float(theta)
        ctx.radius = int(radius)
        ctx.mark_non_differentiable(g)
        return val, g

    @staticmethod
    def backward(ctx, dval, dg):
        if dg is not None and bool(torch.any(dg != 0)):
            raise RuntimeError(
                "the residual output g is marked non-differentiable; "
                "backpropagate through val and use g.detach() elsewhere")
        act, pos = ctx.saved_tensors
        op = ctx.op
        # D25: force = J_g^T ( K(act~) ).  K is symmetric, so this is exactly
        # the gradient of val w.r.t. pos through g~ = K(g).
        act_metric = metric_apply(act, ctx.theta, ctx.radius,
                                  op.num_bins_x, op.num_bins_y)
        grad = _act_weighted_force(act_metric, pos, op)
        scale = dval.to(dtype=grad.dtype, device=grad.device)
        return grad * scale, None, None, None, None, None, None


def _act_weighted_force(act, pos, op):
    """f_i = r_i * sum_{k,h} dpx_k * py_h * act[k,h]  (spec 2.2), movable only.

    Gathers a padded per-node window of bins, so every node reduces its own
    contribution independently: no scatter, no atomics, deterministic by
    construction.
    """
    n_mov = int(op.num_movable_nodes)
    num_nodes = pos.numel() // 2
    dtype, device = pos.dtype, pos.device
    nbx, nby = int(op.num_bins_x), int(op.num_bins_y)
    bsx, bsy = float(op.bin_size_x), float(op.bin_size_y)
    xl, yl = float(op.xl), float(op.yl)

    grad = torch.zeros_like(pos)
    if n_mov <= 0:
        return grad

    sxc = op.node_size_x_clamped[:n_mov]
    syc = op.node_size_y_clamped[:n_mov]
    nx = pos[:n_mov] + op.offset_x[:n_mov]
    ny = pos[num_nodes:num_nodes + n_mov] + op.offset_y[:n_mov]
    ratio = op.ratio[:n_mov]

    # Window bounds mirror electric_density_map.cpp:282-291 (exclusive upper).
    kxl = torch.floor((nx - xl) / bsx).long()
    kxh = torch.floor((nx + sxc - xl) / bsx).long() + 1
    kyl = torch.floor((ny - yl) / bsy).long()
    kyh = torch.floor((ny + syc - yl) / bsy).long() + 1

    Kx = int(torch.ceil(sxc.max() / bsx).item()) + 1
    Ky = int(torch.ceil(syc.max() / bsy).item()) + 1
    span_x = int((kxh - kxl).max().item())
    span_y = int((kyh - kyl).max().item())
    # Spec 2.2 / F6: assert the bound rather than silently truncating.
    assert span_x <= Kx, (
        "D23 Kmax truncation in x: span %d > Kx %d" % (span_x, Kx))
    assert span_y <= Ky, (
        "D23 Kmax truncation in y: span %d > Ky %d" % (span_y, Ky))

    left_x, right_x = _bin_edges(xl, bsx, nbx, dtype, device)
    left_y, right_y = _bin_edges(yl, bsy, nby, dtype, device)

    ox = torch.arange(Kx, device=device).view(1, Kx)
    oy = torch.arange(Ky, device=device).view(1, Ky)
    kx = kxl.view(-1, 1) + ox                       # [n, Kx]
    ky = kyl.view(-1, 1) + oy                       # [n, Ky]
    inx = (kx >= 0) & (kx < nbx) & (kx < kxh.view(-1, 1))
    iny = (ky >= 0) & (ky < nby) & (ky < kyh.view(-1, 1))
    kxc = kx.clamp(0, nbx - 1)
    kyc = ky.clamp(0, nby - 1)

    nx_ = nx.view(-1, 1)
    ny_ = ny.view(-1, 1)
    sx_ = sxc.view(-1, 1)
    sy_ = syc.view(-1, 1)

    # px per density_function.h:16 -- no max(0, .) clamp.
    px = torch.minimum(nx_ + sx_, right_x[kxc]) - torch.maximum(nx_, left_x[kxc])
    py = torch.minimum(ny_ + sy_, right_y[kyc]) - torch.maximum(ny_, left_y[kyc])
    px = torch.where(inx, px, torch.zeros_like(px))
    py = torch.where(iny, py, torch.zeros_like(py))

    # One-sided indicator convention (spec 2.2): kinks take the one-sided value.
    dpx = ((nx_ + sx_ < right_x[kxc]).to(dtype)
           - (nx_ > left_x[kxc]).to(dtype))
    dpy = ((ny_ + sy_ < right_y[kyc]).to(dtype)
           - (ny_ > left_y[kyc]).to(dtype))
    dpx = torch.where(inx, dpx, torch.zeros_like(dpx))
    dpy = torch.where(iny, dpy, torch.zeros_like(dpy))

    act2 = act.view(nbx, nby)
    # act over the node window: [n, Kx, Ky]
    win = act2[kxc.view(-1, Kx, 1), kyc.view(-1, 1, Ky)]

    fx = ratio * torch.einsum("nk,nkh,nh->n", dpx, win, py)
    fy = ratio * torch.einsum("nk,nkh,nh->n", px, win, dpy)

    grad[:n_mov] = fx
    grad[num_nodes:num_nodes + n_mov] = fy
    return grad


class ElectricConstraint(nn.Module):
    """Drop-in for TriangleDensity: forward(pos, nu, sigma, cap) -> (val, g)."""

    def __init__(self, overflow_op, num_movable_nodes, num_filler_nodes=0):
        super(ElectricConstraint, self).__init__()
        if int(overflow_op.padding) != 0:
            raise ValueError(
                "D23 requires padding == 0 (electric_overflow.py:110-112 "
                "masked_fill would break the S_fc == ov identity); got %r" %
                (overflow_op.padding,))
        if int(num_filler_nodes) != 0:
            raise ValueError(
                "D23 constraint numerator is movable-only; got "
                "num_filler_nodes=%r" % (num_filler_nodes,))
        self.op = overflow_op
        self.num_movable_nodes = int(num_movable_nodes)
        self.num_filler_nodes = 0
        self.cap = None
        self.rho_t_cap = None
        # S1 (alm.cap_util_scale): static residual-threshold vector, set once by
        # PlaceObjALM; None (default) reproduces the legacy scalar threshold.
        self.cap_util_thresh = None
        # D25 metric state; theta is re-set each outer round by the anneal.
        self.metric_theta = 0.0
        self.metric_radius = 0

    def set_metric(self, theta, radius):
        """D25: set the K parameters for the coming round (spec 4 anneal)."""
        theta = float(theta)
        radius = int(radius)
        if theta < 0.0 or theta > 1.0:
            raise ValueError("metric theta must lie in [0, 1]; got %r" % (theta,))
        if radius < 0:
            raise ValueError("metric radius must be >= 0; got %r" % (radius,))
        self.metric_theta = theta
        self.metric_radius = radius

    def forward(self, pos, nu, sigma, rho_t_cap=None):
        # rho_t_cap is accepted for call-site parity with TriangleDensity but is
        # not consumed here (it never was; the slot only carried a scalar the
        # gate's own target_density already encodes). S1's static threshold
        # vector, if any, lives on self.cap_util_thresh (set once by the caller).
        sigma_t = sigma if torch.is_tensor(sigma) else torch.as_tensor(
            sigma, dtype=pos.dtype, device=pos.device)
        return ElectricConstraintFunction.apply(
            pos, nu, sigma_t, self.op, self.cap_util_thresh,
            self.metric_theta, self.metric_radius)
