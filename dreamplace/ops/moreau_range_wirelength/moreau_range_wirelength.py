##
# @file   moreau_range_wirelength.py
# @brief  Python glue for the Moreau range wirelength C++/CUDA op.
#         Numerical kernel lives in src/; this file only dispatches and
#         applies the autograd contract from proto/envelope_wl.py.
#

import torch
from torch.autograd import Function
from torch import nn

import dreamplace.ops.moreau_range_wirelength.moreau_range_wirelength_cpp as moreau_range_wirelength_cpp
import dreamplace.configure as configure
if configure.compile_configurations["CUDA_FOUND"] == "TRUE":
    import dreamplace.ops.moreau_range_wirelength.moreau_range_wirelength_cuda as moreau_range_wirelength_cuda


def _rho_pin(rho_net, netpin_start, num_pins, pin_pos):
    counts = netpin_start[1:] - netpin_start[:-1]
    rho_by_pin = torch.repeat_interleave(rho_net, counts)
    return torch.cat([rho_by_pin, rho_by_pin], dim=0).to(dtype=pin_pos.dtype)


def _rho_pin_net_index(netpin_start):
    counts = netpin_start[1:] - netpin_start[:-1]
    net_ids = torch.arange(
        counts.numel(), dtype=torch.int32, device=counts.device)
    return torch.repeat_interleave(net_ids, counts).contiguous()


def _degree_buckets(netpin_start):
    """Build the static <=8, 9..100, and >100 net-index buckets once."""
    degrees = netpin_start[1:] - netpin_start[:-1]
    buckets = []
    for select in (degrees <= 8,
                   (degrees > 8) & (degrees <= 100),
                   degrees > 100):
        buckets.append(torch.nonzero(select, as_tuple=False).flatten().to(
            dtype=torch.int32).contiguous())
    return tuple(buckets)


class MoreauRangeWirelengthFunction(Function):
    @staticmethod
    def forward(ctx, pin_pos, lam, flat_netpin, netpin_start, rho_net,
                net_weights, net_mask, deterministic_flag, side_k=1,
                rho_pin_net=None, small_net_ids=None, medium_net_ids=None,
                large_net_ids=None):
        pin_pos_flat = pin_pos.view(pin_pos.numel())
        lam_flat = lam.view(lam.numel())
        if rho_pin_net is None:
            # Compatibility path for the historical 8/9-position apply API.
            # Keep its exact Python rho expansion; nn.Module passes the cached
            # final argument and never enters this per-forward path.
            rho_pin = _rho_pin(
                rho_net, netpin_start, pin_pos_flat.numel() // 2, pin_pos_flat)
            rho_pin_net = _rho_pin_net_index(netpin_start)
        else:
            rho_pin = None
        if pin_pos_flat.is_cuda:
            func = moreau_range_wirelength_cuda.forward
            if (small_net_ids is None or medium_net_ids is None
                    or large_net_ids is None):
                small_net_ids, medium_net_ids, large_net_ids = \
                    _degree_buckets(netpin_start)
            wl, d, native_rho_pin = func(
                pin_pos_flat, lam_flat, flat_netpin, netpin_start, rho_net,
                rho_pin_net, net_weights, net_mask, small_net_ids,
                medium_net_ids, large_net_ids, int(deterministic_flag),
                int(side_k))
        else:
            func = moreau_range_wirelength_cpp.forward
            wl, d, native_rho_pin = func(
                pin_pos_flat, lam_flat, flat_netpin, netpin_start, rho_net,
                rho_pin_net, net_weights, net_mask, int(side_k))
        if rho_pin is None:
            rho_pin = native_rho_pin
        ctx.save_for_backward(d, rho_pin)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(d)
        return wl, d

    @staticmethod
    def backward(ctx, dout_wl, dout_d):
        if dout_d is not None:
            if bool(torch.any(dout_d != 0)):
                raise RuntimeError(
                    "the residual output d is marked non-differentiable; "
                    "backpropagate through wl and use d.detach() elsewhere")
        if dout_wl is None:
            return (None,) * len(ctx.needs_input_grad)
        d, rho_pin = ctx.saved_tensors
        scale = dout_wl.to(dtype=d.dtype, device=d.device)
        if d.is_cuda:
            grad_pin = moreau_range_wirelength_cuda.backward(
                scale, rho_pin, d)
        else:
            grad_pin = scale * rho_pin * d
        grads = (grad_pin,) + (None,) * 12
        return grads[:len(ctx.needs_input_grad)]


class MoreauRangeWirelength(nn.Module):
    def __init__(self, flat_netpin, netpin_start, net_weights, net_mask,
                 deterministic_flag=1, side_k=1):
        super(MoreauRangeWirelength, self).__init__()
        self.flat_netpin = flat_netpin
        self.netpin_start = netpin_start
        self.net_weights = net_weights
        self.net_mask = net_mask
        self.deterministic_flag = int(deterministic_flag)
        self.side_k = int(side_k)
        # Static expansion index.  The native forward uses it while already
        # visiting every pin, eliminating the per-forward Python materialization.
        self.register_buffer(
            "rho_pin_net", _rho_pin_net_index(netpin_start),
            persistent=False)
        small, medium, large = _degree_buckets(netpin_start)
        self.register_buffer("small_net_ids", small, persistent=False)
        self.register_buffer("medium_net_ids", medium, persistent=False)
        self.register_buffer("large_net_ids", large, persistent=False)

    def forward(self, pin_pos, lam, rho_net):
        return MoreauRangeWirelengthFunction.apply(
            pin_pos, lam, self.flat_netpin, self.netpin_start, rho_net,
            self.net_weights, self.net_mask, self.deterministic_flag,
            self.side_k, self.rho_pin_net, self.small_net_ids,
            self.medium_net_ids, self.large_net_ids)
