##
# @file   stwl_moreau.py
# @brief  Phase 4 F1: FLUTE Steiner-tree + 2-pin Moreau envelope.
#
# Public API
# ----------
# StwlEdgeMoreauFunction  -- autograd Function (wraps CUDA/CPU kernel)
# StwlEdgeMoreau          -- nn.Module; holds frozen edge tensors per outer
# FluteMM                 -- top-level helper: rebuild() + forward()
#
# Design contract (matches prereg §2):
#   • FLUTE runs on CPU at each outer-loop start (rebuild()).
#   • Edge Moreau runs on GPU at every inner step (forward()).
#   • rho_d = sum_e(rho_e * d_pin_from_edge) is scattered to pin indices.
#   • backward: grad_pin = dout_wl * rho_d  (already rho-weighted).
#   • Steiner nodes receive no lambda and no gradient write-back.
#   • mode=off: FluteMM.has_edges() is False; no overhead on hot path.
##

import logging
import os

import torch
from torch.autograd import Function
from torch import nn

import dreamplace.ops.stwl_moreau.stwl_moreau_flute_cpp as _flute_cpp
import dreamplace.configure as configure

if configure.compile_configurations["CUDA_FOUND"] == "TRUE":
    import dreamplace.ops.stwl_moreau.stwl_moreau_cuda as _edge_cuda
    _HAS_CUDA = True
else:
    _HAS_CUDA = False

import dreamplace.ops.stwl_moreau.stwl_moreau_cpp as _edge_cpp


# ---------------------------------------------------------------------------
# LUT discovery helpers
# ---------------------------------------------------------------------------

_LUT_CANDIDATES = [
    # Preferred: flute lut.ICCAD2015 (version-matched to thirdparty/flute code)
    (os.path.join(os.path.dirname(__file__),
                  "../../../../thirdparty/flute/lut.ICCAD2015/POWV9.dat"),
     os.path.join(os.path.dirname(__file__),
                  "../../../../thirdparty/flute/lut.ICCAD2015/POST9.dat")),
    # Fallback: installed copy (if "cmake --target install" copied LUTs)
    (os.path.join(os.path.dirname(__file__),
                  "../../../thirdparty/flute/lut.ICCAD2015/POWV9.dat"),
     os.path.join(os.path.dirname(__file__),
                  "../../../thirdparty/flute/lut.ICCAD2015/POST9.dat")),
]


def _find_lut_paths(powv_override=None, post_override=None):
    """Return (powv_path, post_path), searching known locations."""
    if powv_override and post_override:
        return powv_override, post_override
    for powv, post in _LUT_CANDIDATES:
        powv = os.path.abspath(powv)
        post = os.path.abspath(post)
        if os.path.isfile(powv) and os.path.isfile(post):
            return powv, post
    raise FileNotFoundError(
        "Could not find FLUTE LUT files (POWV9.dat / POST9.dat). "
        "Searched: %s" % [c[0] for c in _LUT_CANDIDATES])


# ---------------------------------------------------------------------------
# Autograd Function
# ---------------------------------------------------------------------------

class StwlEdgeMoreauFunction(Function):
    """Autograd wrapper for the CUDA/CPU 2-pin edge Moreau.

    forward(ctx, pin_pos, lam, edge_pa, edge_pb,
            edge_sx, edge_sy, edge_tx, edge_ty,
            edge_isa, edge_isb, edge_w, edge_rho)
    -> (wl, rho_d)

    rho_d is marked non-differentiable.
    grad(wl, pin_pos) = dout_wl * rho_d  (already rho-weighted).
    """

    @staticmethod
    def forward(ctx, pin_pos, lam,
                edge_pa, edge_pb,
                edge_sx, edge_sy, edge_tx, edge_ty,
                edge_isa, edge_isb,
                edge_w, edge_rho):
        if pin_pos.is_cuda and _HAS_CUDA:
            func = _edge_cuda.forward
        else:
            func = _edge_cpp.forward

        wl, rho_d = func(pin_pos, lam,
                         edge_pa, edge_pb,
                         edge_sx, edge_sy, edge_tx, edge_ty,
                         edge_isa, edge_isb,
                         edge_w, edge_rho)
        ctx.save_for_backward(rho_d)
        ctx.mark_non_differentiable(rho_d)
        return wl, rho_d

    @staticmethod
    def backward(ctx, dout_wl, dout_rho_d):
        if dout_rho_d is not None and bool(torch.any(dout_rho_d != 0)):
            raise RuntimeError(
                "rho_d is marked non-differentiable; "
                "backpropagate through wl only")
        rho_d, = ctx.saved_tensors
        scale = dout_wl.to(dtype=rho_d.dtype, device=rho_d.device)
        # grad_pin = scale * rho_d  (rho already baked in)
        grad_pin = scale * rho_d
        # Returns gradients for: pin_pos, lam, edge_pa, edge_pb,
        #   edge_sx, edge_sy, edge_tx, edge_ty, edge_isa, edge_isb,
        #   edge_w, edge_rho
        return grad_pin, None, None, None, None, None, None, None, None, None, None, None


# ---------------------------------------------------------------------------
# FluteMM: top-level class for Phase 4 F1
# ---------------------------------------------------------------------------

class FluteMM(nn.Module):
    """FLUTE MM Steiner tree + 2-pin Moreau envelope.

    Usage::

        op = FluteMM(flat_netpin, netpin_start, net_mask)
        # At each outer loop start:
        op.rebuild(pos_cpu, net_weights_cpu, rho_net_cpu, degree_counts_cpu)
        # At each inner step (autograd):
        wl, rho_d = op(pin_pos_gpu, lam_gpu)

    Parameters
    ----------
    flat_netpin : int32 CPU tensor
    netpin_start : int32 CPU tensor
    net_mask : uint8 CPU tensor
    kmin, kmax : int  -- degree range for FLUTE processing (inclusive)
    powv_path, post_path : str or None  -- LUT file paths (auto-detected if None)
    """

    def __init__(self, flat_netpin, netpin_start, net_mask,
                 kmin=4, kmax=9,
                 powv_path=None, post_path=None):
        super(FluteMM, self).__init__()
        self.flat_netpin   = flat_netpin.cpu()
        self.netpin_start  = netpin_start.cpu()
        self.net_mask      = net_mask.cpu()
        self.kmin          = int(kmin)
        self.kmax          = int(kmax)
        self.powv_path, self.post_path = _find_lut_paths(powv_path, post_path)

        # Edge tensors (GPU), set by rebuild(); None until first rebuild.
        self._edge_pa   = None
        self._edge_pb   = None
        self._edge_sx   = None
        self._edge_sy   = None
        self._edge_tx   = None
        self._edge_ty   = None
        self._edge_isa  = None
        self._edge_isb  = None
        self._edge_w    = None
        self._edge_rho  = None

        # Per-net and per-pin masks (CPU/GPU) for weight zeroing and λ zero.
        self._stwl_net_bool  = None   # bool [num_nets], CPU
        self._stwl_pin_mask  = None   # bool [2*num_pins], GPU

        self._num_edges = 0
        self._num_nets_rebuilt = 0
        self._num_edges_rebuilt = 0

    # ------------------------------------------------------------------
    def has_edges(self):
        return self._num_edges > 0

    # ------------------------------------------------------------------
    def rebuild(self, pin_pos_cpu, net_weights_cpu, rho_net_cpu,
                degree_counts_cpu, net_mask_override=None):
        """Build FLUTE trees for eligible nets.

        Parameters
        ----------
        pin_pos_cpu : float32 CPU tensor, [2*num_pins]
        net_weights_cpu : float32 CPU tensor, [num_nets]
        rho_net_cpu : float32 CPU tensor, [num_nets]
        degree_counts_cpu : int64 CPU tensor, [num_nets]
        net_mask_override : uint8 CPU tensor or None  -- override stored net_mask
        """
        nm = net_mask_override if net_mask_override is not None else self.net_mask

        # Eligible nets: active mask AND kmin <= degree <= kmax
        eligible = (
            (nm.bool()) &
            (degree_counts_cpu >= self.kmin) &
            (degree_counts_cpu <= self.kmax)
        )
        self._stwl_net_bool = eligible  # kept CPU

        # Build pin mask for λ zeroing (2*num_pins)
        num_pins = int(pin_pos_cpu.numel()) // 2
        counts   = (self.netpin_start[1:] - self.netpin_start[:-1]).to(torch.int64)
        pin_bool = torch.zeros(num_pins, dtype=torch.bool)
        flat     = self.flat_netpin.long()
        if int(flat.numel()) > 0 and int(eligible.any()):
            pin_bool[flat] = torch.repeat_interleave(eligible, counts)
        self._stwl_pin_mask = torch.cat([pin_bool, pin_bool])  # kept CPU for now

        n_eligible = int(eligible.sum())
        if n_eligible == 0:
            self._num_edges = 0
            self._edge_pa = torch.empty(0, dtype=torch.int32)
            return

        # Ensure tensors are CPU float32 for the C++ extension
        pp  = pin_pos_cpu.float().cpu().contiguous()
        nw  = net_weights_cpu.float().cpu().contiguous()
        rn  = rho_net_cpu.float().cpu().contiguous()
        e_b = eligible.to(torch.uint8).cpu().contiguous()
        nm_c = nm.to(torch.uint8).cpu().contiguous()

        results = _flute_cpp.flute_rebuild(
            pp, self.flat_netpin, self.netpin_start,
            nm_c, e_b, nw, rn,
            self.powv_path, self.post_path)

        ne = int(results[0].numel())
        self._num_edges = ne
        self._num_nets_rebuilt  = n_eligible
        self._num_edges_rebuilt = ne

        # Store as CPU tensors (transferred to GPU lazily in forward)
        (self._edge_pa, self._edge_pb,
         self._edge_sx, self._edge_sy,
         self._edge_tx, self._edge_ty,
         self._edge_isa, self._edge_isb,
         self._edge_w, self._edge_rho) = results

    # ------------------------------------------------------------------
    def _to_device(self, device, dtype):
        """Move edge tensors to target device/dtype (called once per outer)."""
        self._edge_pa  = self._edge_pa.to(device=device)
        self._edge_pb  = self._edge_pb.to(device=device)
        self._edge_sx  = self._edge_sx.to(device=device, dtype=dtype)
        self._edge_sy  = self._edge_sy.to(device=device, dtype=dtype)
        self._edge_tx  = self._edge_tx.to(device=device, dtype=dtype)
        self._edge_ty  = self._edge_ty.to(device=device, dtype=dtype)
        self._edge_isa = self._edge_isa.to(device=device)
        self._edge_isb = self._edge_isb.to(device=device)
        self._edge_w   = self._edge_w.to(device=device, dtype=dtype)
        self._edge_rho = self._edge_rho.to(device=device, dtype=dtype)

    # ------------------------------------------------------------------
    def forward(self, pin_pos, lam):
        """Compute edge Moreau WL and grad-proxy.

        Parameters
        ----------
        pin_pos : float tensor [2*num_pins], GPU or CPU
        lam     : float tensor [2*num_pins], same device

        Returns
        -------
        (wl, rho_d) where:
          wl     : scalar
          rho_d  : [2*num_pins], rho_e * d accumulated per pin
        """
        if self._num_edges == 0:
            zero = torch.zeros((), dtype=pin_pos.dtype, device=pin_pos.device)
            zero_d = torch.zeros_like(pin_pos)
            return zero, zero_d

        device = pin_pos.device
        dtype  = pin_pos.dtype

        # Transfer edge tensors to the correct device the first time they arrive.
        if self._edge_pa.device != device or self._edge_sx.dtype != dtype:
            self._to_device(device, dtype)

        return StwlEdgeMoreauFunction.apply(
            pin_pos, lam,
            self._edge_pa, self._edge_pb,
            self._edge_sx, self._edge_sy,
            self._edge_tx, self._edge_ty,
            self._edge_isa, self._edge_isb,
            self._edge_w, self._edge_rho)

    # ------------------------------------------------------------------
    def stwl_net_mask_bool(self):
        """Return CPU bool tensor [num_nets] marking eligible nets."""
        return self._stwl_net_bool

    def stwl_pin_mask_gpu(self, device, dtype=torch.bool):
        """Return GPU bool tensor [2*num_pins] for λ zeroing."""
        if self._stwl_pin_mask is None:
            return None
        return self._stwl_pin_mask.to(device=device, dtype=dtype)

    def weight_mask(self, num_nets, dtype, device):
        """float tensor [num_nets]: 0.0 for STWL nets, 1.0 otherwise."""
        if self._stwl_net_bool is None:
            return torch.ones(num_nets, dtype=dtype, device=device)
        m = torch.ones(num_nets, dtype=dtype, device=device)
        idx = self._stwl_net_bool.to(device=device)
        m[idx] = 0.0
        return m
