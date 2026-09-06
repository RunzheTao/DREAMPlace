##
# @file   abacus_rs_legalize.py
# @brief  CPU-only cross-row Abacus legalization
#

import logging
import math
import numbers

import torch
from torch.autograd import Function

import dreamplace.ops.abacus_rs_legalize.abacus_rs_legalize_cpp as abacus_rs_legalize_cpp


class AbacusRSLegalizeFunction(Function):
    """Run the cross-row Abacus CPU implementation on validated tensors."""

    @staticmethod
    def forward(
        init_pos,
        pos,
        node_size_x,
        node_size_y,
        node_weights,
        flat_region_boxes,
        flat_region_boxes_start,
        node2fence_region_map,
        row_boxes,
        xl,
        yl,
        xh,
        yh,
        site_width,
        row_height,
        num_bins_x,
        num_bins_y,
        num_movable_nodes,
        num_terminal_NIs,
        num_filler_nodes,
    ):
        result, stats = abacus_rs_legalize_cpp.forward(
            init_pos,
            pos,
            node_size_x,
            node_size_y,
            node_weights,
            flat_region_boxes,
            flat_region_boxes_start,
            node2fence_region_map,
            row_boxes,
            xl,
            yl,
            xh,
            yh,
            site_width,
            row_height,
            num_bins_x,
            num_bins_y,
            num_movable_nodes,
            num_terminal_NIs,
            num_filler_nodes,
        )
        return result, stats


class AbacusRSLegalize(object):
    """Spindler-style Abacus with deterministic cross-row search.

    ``kmax=64`` limits row trials only after a feasible placement has been
    found.  If the first 64 candidate rows are infeasible, search continues
    until the first feasible row (or all rows are exhausted) and the extra
    trials are reported as ``rows_expanded_beyond_kmax``.
    """

    def __init__(self, node_size_x, node_size_y, node_weights,
                 flat_region_boxes, flat_region_boxes_start, node2fence_region_map,
                 row_boxes,
                 xl, yl, xh, yh, site_width, row_height, num_bins_x, num_bins_y,
                 num_movable_nodes, num_terminal_NIs, num_filler_nodes):
        super(AbacusRSLegalize, self).__init__()
        self.node_size_x = node_size_x
        self.node_size_y = node_size_y
        self.node_weights = node_weights
        self.flat_region_boxes = flat_region_boxes
        self.flat_region_boxes_start = flat_region_boxes_start
        self.node2fence_region_map = node2fence_region_map
        self.row_boxes = row_boxes
        self.xl = xl
        self.yl = yl
        self.xh = xh
        self.yh = yh
        self.site_width = site_width
        self.row_height = row_height
        self.num_bins_x = num_bins_x
        self.num_bins_y = num_bins_y
        self.num_movable_nodes = num_movable_nodes
        self.num_terminal_NIs = num_terminal_NIs
        self.num_filler_nodes = num_filler_nodes
        self.last_stats = None

    def forward(self, pos, init_pos):
        """Return a packed ``[x..., y...]`` position, or ``None`` on fallback."""
        self.last_stats = None
        if not isinstance(pos, torch.Tensor):
            logging.warning("AbacusRS requires pos to be a tensor; falling back")
            return None
        original_device = pos.device
        tensors = {
            "init_pos": init_pos,
            "pos": pos,
            "node_size_x": self.node_size_x,
            "node_size_y": self.node_size_y,
            "node_weights": self.node_weights,
            "flat_region_boxes": self.flat_region_boxes,
            "flat_region_boxes_start": self.flat_region_boxes_start,
            "node2fence_region_map": self.node2fence_region_map,
            "row_boxes": self.row_boxes,
        }
        for name, tensor in tensors.items():
            if not isinstance(tensor, torch.Tensor):
                logging.warning("AbacusRS requires %s to be a tensor; falling back", name)
                return None

        # The implementation is CPU-only, but the op boundary is device
        # agnostic: take owned contiguous CPU snapshots and restore the result
        # to the caller's original device without changing its dtype.
        cpu = {
            name: tensor.detach().to(device="cpu").contiguous()
            for name, tensor in tensors.items()
        }
        cpu["row_boxes"] = cpu["row_boxes"].reshape(-1).contiguous()
        init_pos = cpu["init_pos"]
        pos = cpu["pos"]
        node_size_x = cpu["node_size_x"]
        node_size_y = cpu["node_size_y"]
        node_weights = cpu["node_weights"]
        flat_region_boxes = cpu["flat_region_boxes"]
        flat_region_boxes_start = cpu["flat_region_boxes_start"]
        node2fence_region_map = cpu["node2fence_region_map"]
        row_boxes = cpu["row_boxes"]

        if flat_region_boxes_start.numel() > 1 or flat_region_boxes.numel() > 0:
            logging.warning("AbacusRS does not support fence regions; falling back")
            return None
        if (pos.dim() != 1 or init_pos.dim() != 1 or
                pos.numel() != init_pos.numel() or pos.numel() % 2 != 0):
            logging.warning("AbacusRS requires matching even-length one-dimensional position tensors; falling back")
            return None
        if pos.dtype not in (torch.float32, torch.float64) or init_pos.dtype != pos.dtype:
            logging.warning("AbacusRS requires matching float32 or float64 positions; falling back")
            return None

        total_nodes = pos.numel() // 2
        geometry = (node_size_x, node_size_y, node_weights)
        if any(tensor.dim() != 1 or tensor.dtype != pos.dtype or
               tensor.numel() < total_nodes for tensor in geometry):
            logging.warning(
                "AbacusRS requires one-dimensional geometry tensors with the "
                "position dtype and at least total_nodes entries; falling back")
            return None
        if (flat_region_boxes.dim() != 1 or
                flat_region_boxes.dtype != pos.dtype or
                flat_region_boxes.numel() % 4 != 0):
            logging.warning("AbacusRS received an invalid flat_region_boxes tensor; falling back")
            return None
        integer_dtypes = (torch.int32, torch.int64)
        if (flat_region_boxes_start.dim() != 1 or
                flat_region_boxes_start.dtype not in integer_dtypes or
                flat_region_boxes_start.numel() < 1 or
                node2fence_region_map.dim() != 1 or
                node2fence_region_map.dtype not in integer_dtypes or
                (node2fence_region_map.numel() not in (0,) and
                 node2fence_region_map.numel() < self.num_movable_nodes)):
            logging.warning("AbacusRS received an invalid integer map tensor; falling back")
            return None
        if (row_boxes.dim() != 1 or row_boxes.dtype != pos.dtype or
                row_boxes.numel() == 0 or row_boxes.numel() % 4 != 0 or
                row_boxes.numel() > 2147483647):
            logging.warning("AbacusRS requires nonempty [xl,yl,xh,yh] row boxes; falling back")
            return None
        counts = (self.num_movable_nodes, self.num_terminal_NIs,
                  self.num_filler_nodes, self.num_bins_x, self.num_bins_y)
        if (any(not isinstance(value, numbers.Integral) or
                value < 0 or value > 2147483647
                for value in counts) or
                total_nodes - self.num_terminal_NIs - self.num_filler_nodes <
                self.num_movable_nodes):
            logging.warning("AbacusRS received inconsistent or out-of-range counts; falling back")
            return None
        scalars = (self.xl, self.yl, self.xh, self.yh,
                   self.site_width, self.row_height)
        if not all(math.isfinite(float(value)) for value in scalars):
            logging.warning("AbacusRS requires finite die/site/row scalars; falling back")
            return None
        if not (self.xh > self.xl and self.yh > self.yl and
                self.site_width > 0 and self.row_height > 0):
            logging.warning("AbacusRS requires positive placement geometry; falling back")
            return None
        row_count = (self.yh - self.yl) / self.row_height
        if (not math.isfinite(row_count) or row_count < 1 or
                row_count > 2147483647 or
                abs(row_count - round(row_count)) > 1.0e-7):
            logging.warning("AbacusRS requires die height to be an integer number of rows; falling back")
            return None
        physical_nodes = total_nodes - self.num_terminal_NIs - self.num_filler_nodes
        physical_positions = (
            init_pos[:physical_nodes],
            init_pos[total_nodes:total_nodes + physical_nodes],
            pos[:physical_nodes],
            pos[total_nodes:total_nodes + physical_nodes],
        )
        if (not all(torch.isfinite(values).all().item()
                    for values in physical_positions) or
                not torch.isfinite(node_size_x[:physical_nodes]).all().item() or
                not torch.isfinite(node_size_y[:physical_nodes]).all().item() or
                not (node_size_x[:physical_nodes] > 0).all().item() or
                not (node_size_y[:physical_nodes] > 0).all().item() or
                not torch.isfinite(row_boxes).all().item()):
            logging.warning(
                "AbacusRS requires finite physical positions/rows and strictly "
                "positive physical node dimensions; falling back")
            return None
        try:
            result, stats_tensor = AbacusRSLegalizeFunction.forward(
                init_pos,
                pos,
                node_size_x=node_size_x,
                node_size_y=node_size_y,
                node_weights=node_weights,
                flat_region_boxes=flat_region_boxes,
                flat_region_boxes_start=flat_region_boxes_start,
                node2fence_region_map=node2fence_region_map,
                row_boxes=row_boxes,
                xl=self.xl,
                yl=self.yl,
                xh=self.xh,
                yh=self.yh,
                site_width=self.site_width,
                row_height=self.row_height,
                num_bins_x=self.num_bins_x,
                num_bins_y=self.num_bins_y,
                num_movable_nodes=self.num_movable_nodes,
                num_terminal_NIs=self.num_terminal_NIs,
                num_filler_nodes=self.num_filler_nodes,
            )
        except (RuntimeError, ValueError) as error:
            logging.warning("AbacusRS cannot handle this placement (%s); falling back", error)
            return None
        values = stats_tensor.tolist()
        self.last_stats = {
            "moved_cells": int(values[0]),
            "max_disp_h": float(values[1]),
            "mean_disp_h": float(values[2]),
            "rows_tried_mean": float(values[3]),
            "rows_tried_max": int(values[4]),
            "handled_cells": int(values[5]),
            "rows_expanded_beyond_kmax": int(values[6]),
            "segment_prune_checks": int(values[7]),
            "old_prunes": int(values[8]),
            "new_prunes": int(values[9]),
            "side_closures": int(values[10]),
            "degraded_trials": int(values[11]),
            "infeasible_fast_skips": int(values[12]),
            "multi_row_cells": int(values[13]),
            "multi_row_max_disp_h": float(values[14]),
            "multi_row_mean_disp_h": float(values[15]),
            "non_integral_row_height_cells": int(values[16]),
        }
        logging.info(
            "AbacusRS segment search stats: checks %d, old_prunes %d, "
            "new_prunes %d, side_closures %d, degraded_trials %d, "
            "infeasible_fast_skips %d",
            self.last_stats["segment_prune_checks"],
            self.last_stats["old_prunes"],
            self.last_stats["new_prunes"],
            self.last_stats["side_closures"],
            self.last_stats["degraded_trials"],
            self.last_stats["infeasible_fast_skips"],
        )
        logging.info(
            "AbacusRS multi-row stats: multi_row_cells %d, "
            "multi_row_max_disp_h %.6g, multi_row_mean_disp_h %.6g, "
            "non_integral_row_height_cells %d",
            self.last_stats["multi_row_cells"],
            self.last_stats["multi_row_max_disp_h"],
            self.last_stats["multi_row_mean_disp_h"],
            self.last_stats["non_integral_row_height_cells"],
        )
        return result.to(original_device)

    def __call__(self, init_pos, pos):
        """Match the argument order of ``GreedyLegalize.__call__``."""
        return self.forward(pos, init_pos)
