##
# @file   alm_slack_transport.py
# @brief  R14 D-P1: signed-Poisson slack-transport auxiliary field (filler-inclusive).
#
# Spec: docs/dev/phase3_r14_spec_draft.md v2.1-frozen sections 2.1-2.5.
# Pure Python: CIC/tent 2x2 deposition (deterministic segment-sum), frozen Neumann
# solve (4 dense matmuls over a DCT-II basis), 4-tap gather VJP, and the
# construction-time C_T spectral enumeration.  No C++, no CMakeLists edit.
#
# Everything here is built only from an opt-in constructor: nothing is
# constructed at import time (spec 5.1 ALMPlace mode branch contract, T-T11).
#

import contextlib
import logging
import math
import os

import torch
from torch import nn

# Spec 6 / commander ruling 9: the A-tier determinism contract.  CUDA float32
# scatter_add_/index_add_ is order-nondeterministic unless torch's deterministic
# mode is on, and cublas needs a pinned workspace for reproducible GEMM.  The
# env var is set by the launcher BEFORE torch touches CUDA; this module only
# verifies it and scopes the torch flag around the nondeterministic region.
DET_ENV_VAR = "CUBLAS_WORKSPACE_CONFIG"
DET_ENV_OK = (":4096:8", ":16:8")


def check_determinism_env():
    """Fail-fast on a missing/wrong cublas workspace contract (ruling 9 item 3).

    Must be called from the transport constructor.  No silent fallback: a wrong
    value would silently cost bitwise reproducibility of the whole campaign.
    """
    value = os.environ.get(DET_ENV_VAR)
    if value is None:
        raise ValueError(
            "transport_mode != legacy requires the determinism contract: "
            "%s must be set to one of %s before CUDA init "
            "(tools/run_dreamplace_placer.py sets it; use --det-env to force it "
            "for legacy diagnostics).  Got: unset" % (DET_ENV_VAR, DET_ENV_OK))
    if value not in DET_ENV_OK:
        raise ValueError(
            "%s must be one of %s, got %r" % (DET_ENV_VAR, DET_ENV_OK, value))
    return value


@contextlib.contextmanager
def deterministic_scatter():
    """Scope torch's deterministic mode around the nondeterministic region.

    Ruling 9 item 2 prefers scoped over global: save/set/restore around the
    scatter, so legacy code paths in the same process keep their original
    global state and cannot be perturbed by this module.
    """
    saved = torch.are_deterministic_algorithms_enabled()
    saved_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(saved, warn_only=saved_warn)


def dct2_matrix(n, dtype, device):
    """Q[u, j] = sqrt((2 - delta_u0)/N) * cos(pi*u*(j + 1/2)/N)   (spec 2.2)."""
    u = torch.arange(n, dtype=dtype, device=device).view(n, 1)
    j = torch.arange(n, dtype=dtype, device=device).view(1, n)
    q = torch.cos(math.pi * u * (j + 0.5) / n)
    scale = torch.full((n, 1), math.sqrt(2.0 / n), dtype=dtype, device=device)
    scale[0] = math.sqrt(1.0 / n)
    return q * scale


def eigenvalues(nx, ny, hx, hy, kappa, dtype, device):
    """Lambda[u,v] = 4sin^2(pi*u/(2Nx))/hx^2 + 4sin^2(pi*v/(2Ny))/hy^2 + kappa."""
    u = torch.arange(nx, dtype=dtype, device=device).view(nx, 1)
    v = torch.arange(ny, dtype=dtype, device=device).view(1, ny)
    return (4.0 * torch.sin(math.pi * u / (2.0 * nx)) ** 2 / (hx * hx) +
            4.0 * torch.sin(math.pi * v / (2.0 * ny)) ** 2 / (hy * hy) + kappa)


def compute_C_T(nx, ny, hx, hy, kappa, dtype=torch.float64, device="cpu"):
    """C_T := max d^T H+ d over EVERY nearest-neighbour edge (spec 2.4).

    Global enumeration, not interior (kernel-verify B2): the clamp/fold rule can
    reach boundary differences whose value exceeds every interior one.  Spec 2.4
    proves the continuous maximum is attained at nearest-neighbour edges (the
    quadratic form is convex in the tent parameter), so sweeping all horizontal
    and vertical edges is exhaustive.

    Green's function form, so the sweep is three dense matmuls rather than a
    per-edge loop:  d^T G d = G[a,a] + G[b,b] - 2 G[a,b].
    Unit-area convention ("d ~ 1/h", D02): the DIFFERENCING axis carries 1/h,
    matching the forward VJP prefactors a/hx (x taps) and a/hy (y taps).
    """
    qx = dct2_matrix(nx, dtype, device)
    qy = dct2_matrix(ny, dtype, device)
    lam = eigenvalues(nx, ny, hx, hy, kappa, dtype, device)
    inv = torch.zeros_like(lam)
    mask = lam > 0
    if kappa == 0.0:
        mask[0, 0] = False          # pure Neumann null space
    inv[mask] = 1.0 / lam[mask]

    ax, ay = qx * qx, qy * qy
    bx = qx[:, :-1] * qx[:, 1:]
    by = qy[:, :-1] * qy[:, 1:]
    gaa = ax.t() @ inv @ ay
    qh = (gaa[:-1, :] + gaa[1:, :] - 2.0 * (bx.t() @ inv @ ay)) / (hx * hx)
    qv = (gaa[:, :-1] + gaa[:, 1:] - 2.0 * (ax.t() @ inv @ by)) / (hy * hy)
    return float(torch.maximum(qh.max(), qv.max()))


class _TransportFunction(torch.autograd.Function):
    """E_T = 1/2 <e_bar, phi>, phi = H+ e_bar, with the 4-tap gather VJP."""

    @staticmethod
    def forward(ctx, pos, op):
        n = op.num_nodes
        idx = op.dep_idx
        cx = pos[idx] + op.half_size_x
        cy = pos[n + idx] + op.half_size_y

        u = (cx - op.xl) / op.hx - 0.5
        v = (cy - op.yl) / op.hy - 0.5
        k0 = torch.floor(u)
        h0 = torch.floor(v)
        fx = u - k0
        fy = v - h0
        k0 = k0.long()
        h0 = h0.long()

        # index clamp then accumulate (reflective fold), keeping sum(w) == 1
        kx = torch.stack([k0, k0 + 1, k0, k0 + 1], dim=1).clamp(0, op.nx - 1)
        ky = torch.stack([h0, h0, h0 + 1, h0 + 1], dim=1).clamp(0, op.ny - 1)
        w = torch.stack([(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                         (1.0 - fx) * fy, fx * fy], dim=1)

        contrib = w * op.deposit_area.view(-1, 1)
        bin_id = (kx * op.ny + ky).reshape(-1)
        with deterministic_scatter():
            dep = torch.zeros(op.nx * op.ny, dtype=pos.dtype, device=pos.device)
            dep.index_add_(0, bin_id, contrib.reshape(-1))

        # e = D^m + s_f*D^f + D^fix - tau*A_c ;  e_bar = e - mean(e)
        e = dep + op.fixed_map - op.tau_area
        e_bar = e - e.mean()

        ehat = op.qx @ e_bar.view(op.nx, op.ny) @ op.qy.t()
        phihat = ehat / op.lam_safe
        if op.kappa == 0.0:
            phihat[0, 0] = 0.0
        phi = op.qx.t() @ phihat @ op.qy

        energy = 0.5 * torch.dot(e_bar, phi.reshape(-1))
        ctx.save_for_backward(kx, ky, fx, fy, phi)
        ctx.op = op
        return energy

    @staticmethod
    def backward(ctx, grad_out):
        kx, ky, fx, fy, phi = ctx.saved_tensors
        op = ctx.op
        # Gather with the SAME clamped indices the forward used (VERIFIED-1).
        p00 = phi[kx[:, 0], ky[:, 0]]
        p10 = phi[kx[:, 1], ky[:, 1]]
        p01 = phi[kx[:, 2], ky[:, 2]]
        p11 = phi[kx[:, 3], ky[:, 3]]
        a = op.deposit_area
        gx = (a / op.hx) * ((1.0 - fy) * (p10 - p00) + fy * (p11 - p01))
        gy = (a / op.hy) * ((1.0 - fx) * (p01 - p00) + fx * (p11 - p10))

        n = op.num_nodes
        # dep_idx covers movable + filler only, so terminals never receive a
        # force -- no post-hoc zeroing needed.
        grad = torch.zeros(2 * n, dtype=phi.dtype, device=phi.device)
        grad[op.dep_idx] = gx
        grad[n + op.dep_idx] = gy
        return grad_out * grad, None


class ALMSlackTransport(nn.Module):
    """Filler-inclusive signed-Poisson slack transport (spec 2.1-2.4).

    Opt-in only: constructing this object is what builds the DCT basis, C_T and
    the coarse fixed map.  Nothing happens at import time.
    """

    def __init__(self, node_size_x, node_size_y, node_areas, xl, yl, xh, yh,
                 num_movable_nodes, num_terminals, num_filler_nodes, num_nodes,
                 num_bins, target_density, filler_scale, screen, fixed_map,
                 dtype=torch.float32, device="cpu"):
        super(ALMSlackTransport, self).__init__()
        check_determinism_env()

        self.nx = int(num_bins)
        self.ny = int(num_bins)
        self.xl, self.yl = float(xl), float(yl)
        self.hx = (float(xh) - float(xl)) / self.nx
        self.hy = (float(yh) - float(yl)) / self.ny
        self.num_nodes = int(num_nodes)
        self.num_movable_nodes = int(num_movable_nodes)
        self.num_phys = int(num_movable_nodes) + int(num_terminals)
        self.num_filler_nodes = int(num_filler_nodes)
        self.filler_scale = float(filler_scale)

        # kappa is dimensionless in config: kappa = kappa_tilde / min(hx,hy)^2
        self.kappa = float(screen) / (min(self.hx, self.hy) ** 2)

        # Deposition covers movable + filler; terminals come from the coarse
        # ElectricOverflow map instead (D01: big macros must not be point-deposited).
        # dep_idx is that node set, so terminals are excluded by construction on
        # both the forward and the gradient side.
        dep_idx = torch.cat([
            torch.arange(self.num_movable_nodes, dtype=torch.long, device=device),
            torch.arange(self.num_phys, self.num_nodes, dtype=torch.long,
                         device=device)])
        self.dep_idx = dep_idx
        area = node_areas.detach().to(dtype)[dep_idx].clone()
        # filler segment enters scaled by s_f (spec 2.3 forward: s_f * D^f)
        area[self.num_movable_nodes:] *= self.filler_scale
        self.deposit_area = area
        self.half_size_x = (node_size_x[dep_idx] * 0.5).to(dtype)
        self.half_size_y = (node_size_y[dep_idx] * 0.5).to(dtype)

        # CIC validity, dual-tier (commander ruling 10).  A single max-vs-0.5
        # test conflates two different failures: the structural validity bound
        # (a cell wider than one bin has 2-bin support per axis, so CIC assigns
        # it to the wrong domain) and the resolution quality of the bulk.  The
        # size distribution is heavy-tailed -- on adaptec1 the p99.9 is 39 while
        # the max is 77 -- so the tail must be judged separately from the body.
        sizes = torch.maximum(node_size_x[dep_idx], node_size_y[dep_idx])
        ratio = (sizes.detach().to(torch.float64).cpu() / min(self.hx, self.hy))
        max_ratio = float(ratio.max())

        def _p999(t):
            """Deterministic CPU p99.9 (nearest-rank), computed once."""
            s = t.sort().values
            return float(s[min(int(math.ceil(0.999 * t.numel())) - 1,
                               t.numel() - 1)])

        # Gate range is movable+filler per ruling 10.  The movable-only figure is
        # ALSO measured and logged: filler is 43% of the deposit set and sits at a
        # uniform low ratio, so including it dilutes the movable tail out of the
        # percentile (adaptec1@128: 0.3835 pooled vs 0.4674 movable-only).  Both
        # are reported so the guard's true margin stays auditable.
        p999 = _p999(ratio)
        p999_mov = _p999(ratio[:self.num_movable_nodes])
        if max_ratio > 1.0:
            raise ValueError(
                "CIC HARD-1 violated: max cell / min bin = %g > 1.0 "
                "(cell %g, bin %g).  A cell wider than one bin needs 2-bin "
                "support per axis; point deposition would assign it to the "
                "wrong domain." %
                (max_ratio, float(sizes.max()), min(self.hx, self.hy)))
        if p999 > 0.5:
            raise ValueError(
                "CIC HARD-2 violated: p99.9(cell / min bin) = %g > 0.5 "
                "(bin %g).  The bulk of the mass is not well resolved by point "
                "deposition." % (p999, min(self.hx, self.hy)))
        coarse_mask = ratio > 0.5
        n_coarse = int(coarse_mask.sum())
        if n_coarse:
            areas_all = node_areas.detach().to(torch.float64).cpu()[dep_idx.cpu()]
            share = float(areas_all[coarse_mask].sum() / areas_all.sum())
            logging.warning(
                "ALM transport CIC WARN: %d node(s) with ratio in (0.5, 1.0]; "
                "area share %.4f%% (max ratio %g, p99.9 %g pooled / %g movable)"
                % (n_coarse, 100.0 * share, max_ratio, p999, p999_mov))
        else:
            share = 0.0
        self.cic_max_ratio = max_ratio
        self.cic_p999_ratio = p999
        self.cic_p999_movable = p999_mov
        self.cic_coarse_count = n_coarse
        self.cic_coarse_area_share = share

        self.qx = dct2_matrix(self.nx, dtype, device)
        self.qy = dct2_matrix(self.ny, dtype, device)
        lam = eigenvalues(self.nx, self.ny, self.hx, self.hy, self.kappa,
                          dtype, device)
        self.lam_safe = lam.clone()
        if self.kappa == 0.0:
            self.lam_safe[0, 0] = 1.0       # divided out, phihat[0,0] forced to 0

        # C_T in float64 regardless of the run dtype: it is a construction-time
        # constant and its assertion band is 1e-3 wide.
        self.C_T = compute_C_T(self.nx, self.ny, self.hx, self.hy, self.kappa)
        if not (1.0 / math.pi - 1e-3 <= self.C_T <= 0.75):
            raise ValueError(
                "C_T = %.12f outside the assertion band [1/pi - 1e-3, 0.75]; "
                "geometry or dimensions are miswired" % self.C_T)

        self.fixed_map = fixed_map.detach().to(dtype).reshape(-1).clone()
        self.tau_area = float(target_density) * self.hx * self.hy
        logging.info(
            "ALM transport N_c=%d bin=%gx%g C_T=%.9f kappa=%g s_f=%g" %
            (self.nx, self.hx, self.hy, self.C_T, self.kappa, self.filler_scale))

    def forward(self, pos):
        return _TransportFunction.apply(pos, self)
