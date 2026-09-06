##
# @file   abacus_rs_legalize_unittest.py
# @brief  Unit tests for deterministic cross-row Abacus legalization
#

import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from decimal import Decimal, ROUND_FLOOR, localcontext
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dreamplace.ops.abacus_rs_legalize import abacus_rs_legalize
import dreamplace.BasicPlace as basic_place
sys.path.pop()


def make_op(size_x, size_y, xl, yl, xh, yh, site_width, row_height,
            num_movable_nodes, num_terminal_NIs=0, num_filler_nodes=0,
            row_boxes=None, device="cpu"):
    dtype = size_x.dtype
    if row_boxes is None:
        row_count = max(1, int(round((yh - yl) / row_height)))
        row_boxes = np.array([
            [xl, yl + row * row_height, xh, yl + (row + 1) * row_height]
            for row in range(row_count)
        ], dtype=dtype)
    tensor_dtype = torch.from_numpy(size_x).dtype
    return abacus_rs_legalize.AbacusRSLegalize(
        torch.from_numpy(size_x).to(device),
        torch.from_numpy(size_y).to(device),
        torch.ones(len(size_x), dtype=tensor_dtype, device=device),
        flat_region_boxes=torch.from_numpy(np.zeros(0, dtype=dtype)).to(device),
        flat_region_boxes_start=torch.from_numpy(
            np.array([0], dtype=np.int32)).to(device),
        node2fence_region_map=torch.from_numpy(
            np.zeros(0, dtype=np.int32)).to(device),
        row_boxes=torch.from_numpy(np.asarray(row_boxes, dtype=dtype)).to(device),
        xl=xl, yl=yl, xh=xh, yh=yh,
        site_width=site_width, row_height=row_height,
        num_bins_x=1, num_bins_y=64,
        num_movable_nodes=num_movable_nodes,
        num_terminal_NIs=num_terminal_NIs,
        num_filler_nodes=num_filler_nodes,
    )


def assert_legal(testcase, packed, size_x, size_y, movable, physical,
                 xl, yl, xh, yh, site_width, row_height):
    values = packed.detach().cpu().numpy()
    n = len(size_x)
    x = values[:n]
    y = values[n:]
    for i in range(movable):
        testcase.assertGreaterEqual(x[i] + 1e-8, xl)
        testcase.assertGreaterEqual(y[i] + 1e-8, yl)
        testcase.assertLessEqual(x[i] + size_x[i], xh + 1e-8)
        testcase.assertLessEqual(y[i] + size_y[i], yh + 1e-8)
        testcase.assertAlmostEqual((x[i] - xl) / site_width,
                                   round((x[i] - xl) / site_width), places=7)
        testcase.assertAlmostEqual((y[i] - yl) / row_height,
                                   round((y[i] - yl) / row_height), places=7)
    for i in range(movable):
        for j in range(i + 1, physical):
            overlap = (x[i] < x[j] + size_x[j] - 1e-8 and
                       x[j] < x[i] + size_x[i] - 1e-8 and
                       y[i] < y[j] + size_y[j] - 1e-8 and
                       y[j] < y[i] + size_y[i] - 1e-8)
            testcase.assertFalse(overlap, msg="overlap between nodes %d and %d" % (i, j))


def decimal_oracle(x_values, y_values, widths, row_boxes, yl, row_height,
                   site_width):
    """Independent full-enumeration high-precision oracle for movable cells."""
    with localcontext() as context:
        context.prec = 80
        d = lambda value: Decimal(str(float(value)))
        tol = Decimal("1e-9")
        row_height_d = d(row_height)
        site_width_d = d(site_width)
        yl_d = d(yl)
        row_count = int(round(
            (max(float(box[3]) for box in row_boxes) - float(yl)) /
            float(row_height)))
        rows = [[] for _ in range(row_count)]
        for box in row_boxes:
            row_ratio = (d(box[1]) - yl_d) / row_height_d
            row_id_decimal = row_ratio.to_integral_value(rounding=ROUND_FLOOR)
            if row_ratio != row_id_decimal:
                raise AssertionError("oracle row box is not row aligned")
            row_id = int(row_id_decimal)
            rows[row_id].append({
                "xl": d(box[0]), "xh": d(box[2]),
                "used": Decimal(0), "clusters": [],
            })
        for segments in rows:
            segments.sort(key=lambda segment: (segment["xl"], segment["xh"]))

        def cluster_cost(cluster):
            offset = cluster["x"] - cluster["mean"]
            return cluster["m2"] + cluster["e"] * offset * offset

        def clamp(value, lower, upper):
            return max(lower, min(value, upper))

        def merge(previous, current, segment):
            shifted_mean = current["mean"] - previous["width"]
            mean_delta = shifted_mean - previous["mean"]
            weight = previous["e"] + current["e"]
            merged = {
                "e": weight,
                "mean": previous["mean"] + mean_delta * current["e"] / weight,
                "m2": (previous["m2"] + current["m2"] + mean_delta * mean_delta *
                       previous["e"] * current["e"] / weight),
                "width": previous["width"] + current["width"],
                "members": previous["members"] + current["members"],
            }
            merged["x"] = clamp(
                merged["mean"], Decimal(0),
                segment["xh"] - segment["xl"] - merged["width"])
            return merged

        def trial_insert(segment, cell_id, vertical_cost):
            width = d(widths[cell_id])
            if segment["xh"] - segment["xl"] - segment["used"] + tol < width:
                return None
            local_x = d(x_values[cell_id]) - segment["xl"]
            current = {
                "e": Decimal(1), "mean": local_x, "m2": Decimal(0),
                "width": width, "members": [cell_id],
                "x": clamp(local_x, Decimal(0),
                           segment["xh"] - segment["xl"] - width),
            }
            old_cost = Decimal(0)
            remove_count = 0
            for previous in reversed(segment["clusters"]):
                if previous["x"] + previous["width"] <= current["x"] + tol:
                    break
                old_cost += cluster_cost(previous)
                current = merge(previous, current, segment)
                remove_count += 1
            return {
                "cost": cluster_cost(current) - old_cost + vertical_cost,
                "cluster": current, "remove_count": remove_count,
            }

        selected = [None] * len(x_values)
        trial_costs = []
        for cell_id in sorted(range(len(x_values)),
                              key=lambda index: (float(x_values[index]), index)):
            y = d(y_values[cell_id])
            best = None
            tried = 0
            # Independent oracle: materialize and globally sort all rows.  It
            # neither rounds a seed row nor reproduces the C++ two-cursor walk.
            row_ids = sorted(range(row_count), key=lambda row_id: (
                abs(yl_d + row_id * row_height_d - y), row_id))
            for current_row_order, row_id in enumerate(row_ids):
                dy = yl_d + row_id * row_height_d - y
                vertical_cost = dy * dy
                # Rows minimize (cost,row_order), exactly as C++ does.
                if best is not None and vertical_cost >= best["cost"]:
                    break
                tried += 1
                row_best = None
                for segment_id, segment in enumerate(rows[row_id]):
                    candidate = trial_insert(segment, cell_id, vertical_cost)
                    if candidate is None:
                        continue
                    candidate.update({"row": row_id, "segment": segment_id})
                    trial_costs.append((cell_id, row_id, segment_id,
                                        candidate["cost"]))
                    # Segments minimize the strict total order (cost,id).
                    if (row_best is None or
                            (candidate["cost"], segment_id) <
                            (row_best["cost"], row_best["segment"])):
                        row_best = candidate
                if row_best is not None:
                    row_best["row_order"] = current_row_order
                    if (best is None or
                            (row_best["cost"], current_row_order) <
                            (best["cost"], best["row_order"])):
                        best = row_best
                if tried >= 64 and best is not None:
                    break
            if best is None:
                raise AssertionError("oracle found no feasible segment")
            segment = rows[best["row"]][best["segment"]]
            if best["remove_count"]:
                del segment["clusters"][-best["remove_count"]:]
            segment["clusters"].append(best["cluster"])
            segment["used"] += d(widths[cell_id])
            selected[cell_id] = (best["row"], best["segment"])

        out_x = [None] * len(x_values)
        out_y = [None] * len(x_values)
        for row_id, segments in enumerate(rows):
            for segment in segments:
                previous_end = segment["xl"]
                for cluster in segment["clusters"]:
                    snapped = segment["xl"] + (
                        (cluster["x"] / site_width_d + tol)
                        .to_integral_value(rounding=ROUND_FLOOR) * site_width_d)
                    snapped = max(snapped, previous_end)
                    cursor = snapped
                    for cell_id in cluster["members"]:
                        out_x[cell_id] = cursor
                        out_y[cell_id] = yl_d + row_id * row_height_d
                        cursor += d(widths[cell_id])
                    previous_end = cursor
        cost = sum(
            (out_x[cell_id] - d(x_values[cell_id])) ** 2 +
            (out_y[cell_id] - d(y_values[cell_id])) ** 2
            for cell_id in range(len(x_values)))
        return selected, out_x, out_y, cost, trial_costs


class AbacusRSLegalizeOpTest(unittest.TestCase):
    def test_three_cell_cross_row(self):
        dtype = np.float64
        size_x = np.array([4, 4, 4], dtype=dtype)
        size_y = np.array([10, 10, 10], dtype=dtype)
        # x sorting is 0,2,3.  The first two cells form [0,4]; the third
        # cannot fit in row zero and is therefore placed in row one.
        initial = torch.from_numpy(np.array([0, 2, 3, 0, 0, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 10, 20, 1, 10, 3)
        result = op(initial, initial)
        expected = np.array([0, 4, 3, 0, 0, 10], dtype=dtype)
        np.testing.assert_array_equal(result.numpy(), expected)
        assert_legal(self, result, size_x, size_y, 3, 3, 0, 0, 10, 20, 1, 10)

    def test_random_200_cells(self):
        dtype = np.float64
        rng = np.random.RandomState(20260906)
        count = 200
        size_x = rng.randint(1, 5, size=count).astype(dtype)
        size_y = np.full(count, 10, dtype=dtype)
        x = rng.uniform(0, 99, size=count).astype(dtype)
        y = rng.uniform(0, 199, size=count).astype(dtype)
        initial = torch.from_numpy(np.concatenate((x, y)))
        op = make_op(size_x, size_y, 0, 0, 100, 200, 1, 10, count)
        result = op(initial, initial)
        repeat = op(initial, initial)
        torch.testing.assert_close(result, repeat, rtol=0, atol=0)
        assert_legal(self, result, size_x, size_y, count, count,
                     0, 0, 100, 200, 1, 10)

    def test_obstacle_splits_rows_into_segments(self):
        dtype = np.float64
        size_x = np.array([4, 4, 4], dtype=dtype)
        size_y = np.array([10, 10, 20], dtype=dtype)
        # Node 2 is fixed and blocks [4,8] in both rows.
        initial = torch.from_numpy(np.array([4, 4, 4, 0, 10, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 12, 20, 1, 10, 2)
        result = op(initial, initial)
        np.testing.assert_array_equal(result.numpy(),
                                      np.array([0, 0, 4, 0, 10, 0], dtype=dtype))
        assert_legal(self, result, size_x, size_y, 2, 3, 0, 0, 12, 20, 1, 10)

    def test_two_and_three_row_cells_mix_with_fixed_and_single_row_cells(self):
        dtype = np.float64
        size_x = np.array([3, 2, 2, 1], dtype=dtype)
        size_y = np.array([2, 3, 1, 3], dtype=dtype)
        # Multi-row node 0 occupies [2,5] in rows 0--1.  Fixed node 3 blocks
        # [5,6] in rows 0--2.  Multi-row node 1 occupies [7,9] in rows 1--3.
        # The later single-row Abacus pass must therefore move node 2 away
        # from node 0 while retaining a fully legal placement.
        initial = torch.from_numpy(np.array(
            [2, 7, 3, 5, 0.1, 1.1, 0, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 12, 6, 1, 1, 3)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(
            result.numpy(), np.array([2, 7, 3, 5, 0, 1, 2, 0], dtype=dtype))
        self.assertEqual(op.last_stats["multi_row_cells"], 2)
        self.assertAlmostEqual(op.last_stats["multi_row_max_disp_h"], 0.1)
        self.assertAlmostEqual(op.last_stats["multi_row_mean_disp_h"], 0.1)
        for node_id in (0, 1):
            self.assertEqual(result[len(size_x) + node_id].item() % 1, 0)
        assert_legal(self, result, size_x, size_y, 3, 4,
                     0, 0, 12, 6, 1, 1)

    def test_multi_row_cell_without_common_capacity_fails_cleanly(self):
        dtype = np.float64
        size_x = np.array([5], dtype=dtype)
        size_y = np.array([2], dtype=dtype)
        initial = torch.from_numpy(np.array([0, 0], dtype=dtype))
        before = initial.clone()
        op = make_op(size_x, size_y, 0, 0, 4, 2, 1, 1, 1)
        with self.assertLogs(level="WARNING") as captured:
            result = op(initial, initial)
        self.assertIsNone(result)
        torch.testing.assert_close(initial, before, rtol=0, atol=0)
        self.assertEqual(len(captured.output), 1)
        self.assertRegex(
            captured.output[0],
            r"no multi-row placement can accommodate cell id 0 row_span 2")

    def test_multi_row_cell_taller_than_die_reports_id_and_row_span(self):
        dtype = np.float64
        size_x = np.array([1], dtype=dtype)
        size_y = np.array([3], dtype=dtype)
        initial = torch.from_numpy(np.array([0, 0], dtype=dtype))
        before = initial.clone()
        op = make_op(size_x, size_y, 0, 0, 1, 2, 1, 1, 1)
        with self.assertLogs(level="WARNING") as captured:
            result = op(initial, initial)
        self.assertIsNone(result)
        torch.testing.assert_close(initial, before, rtol=0, atol=0)
        self.assertEqual(len(captured.output), 1)
        self.assertRegex(
            captured.output[0],
            r"no multi-row placement can accommodate cell id 0 row_span 3"
            r": cell is taller than the die")

    def test_multi_row_competition_respects_partial_height_fixed_obstacle(self):
        dtype = np.float64
        size_x = np.array([3, 3, 1], dtype=dtype)
        size_y = np.array([2, 2, 0.5], dtype=dtype)
        # Fixed node 2 projects [4,5] only onto non-bottom row 1 because its
        # y interval is [1.25,1.75].  Thus a two-row cell sees common intervals
        # [0,4] and [5,10].  Node 0 starts at x=5 and takes [5,8]; subtracting
        # that leaves [8,10], too short for node 1, so node 1 clamps to x=1 in
        # [0,4] instead of retaining its preferred x=5.
        initial = torch.from_numpy(np.array(
            [5, 5, 4, 0, 0, 1.25], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 10, 3, 1, 1, 2)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(
            result.numpy(), np.array([5, 1, 4, 0, 0, 1.25], dtype=dtype))
        assert_legal(self, result, size_x, size_y, 2, 3,
                     0, 0, 10, 3, 1, 1)

    def test_multi_row_uses_intersection_of_gapped_subrows(self):
        dtype = np.float64
        size_x = np.array([3], dtype=dtype)
        size_y = np.array([2], dtype=dtype)
        # Rows have gaps: [0,6] U [7,10] and [0,5] U [7,10].  Their only
        # common intervals are [0,5] and [7,10].  For width 3 and desired x=5,
        # the left interval clamps to x=2 (distance 3), while x=7 has distance
        # 2, so the exact two-row result is x=7.
        row_boxes = np.array([
            [0, 0, 6, 1],
            [7, 0, 10, 1],
            [0, 1, 5, 2],
            [7, 1, 10, 2],
        ], dtype=dtype)
        initial = torch.from_numpy(np.array([5, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 10, 2, 1, 1, 1,
                     row_boxes=row_boxes)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(
            result.numpy(), np.array([7, 0], dtype=dtype))
        assert_legal(self, result, size_x, size_y, 1, 1,
                     0, 0, 10, 2, 1, 1)

    def test_three_row_cell_at_die_top_clamps_to_last_start_row(self):
        dtype = np.float64
        size_x = np.array([2], dtype=dtype)
        size_y = np.array([3], dtype=dtype)
        # A six-row die permits starts 0..(6-3)=3.  The y=4.8 seed therefore
        # clamps to start row 3 before rounding; x=1 is already site aligned.
        initial = torch.from_numpy(np.array([1, 4.8], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 10, 6, 1, 1, 1)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(
            result.numpy(), np.array([1, 3], dtype=dtype))
        assert_legal(self, result, size_x, size_y, 1, 1,
                     0, 0, 10, 6, 1, 1)

    def test_multi_row_equal_cost_ring_prefers_lower_start_deterministically(self):
        dtype = np.float64
        size_x = np.array([2], dtype=dtype)
        size_y = np.array([2], dtype=dtype)
        # Start row 2 has no common interval: [0,2] intersects [3,5] empty.
        # In the |r-2|=1 ring, lower start 1 gives x=0 and upper start 3 gives
        # x=3.  From desired (1.5,2), both have horizontal cost 2.25 and
        # vertical cost 1, so the lower candidate encountered first wins:
        # exact result (0,1), identically on both invocations.
        row_boxes = np.array([
            [0, 0, 5, 1],
            [0, 1, 2, 2],
            [0, 2, 2, 3],
            [3, 3, 5, 4],
            [3, 4, 5, 5],
        ], dtype=dtype)
        initial = torch.from_numpy(np.array([1.5, 2], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 5, 5, 1, 1, 1,
                     row_boxes=row_boxes)
        result = op(initial, initial)
        repeat = op(initial, initial)
        self.assertIsNotNone(result)
        self.assertIsNotNone(repeat)
        expected = np.array([0, 1], dtype=dtype)
        np.testing.assert_array_equal(result.numpy(), expected)
        torch.testing.assert_close(result, repeat, rtol=0, atol=0)
        assert_legal(self, result, size_x, size_y, 1, 1,
                     0, 0, 5, 5, 1, 1)

    def test_non_integral_movable_height_is_counted_as_obstacle(self):
        dtype = np.float64
        size_x = np.array([2, 2], dtype=dtype)
        size_y = np.array([1.5, 1], dtype=dtype)
        initial = torch.from_numpy(np.array([4, 4, 0, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 10, 2, 1, 1, 2)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(
            result.numpy(), np.array([4, 2, 0, 0], dtype=dtype))
        self.assertEqual(op.last_stats["non_integral_row_height_cells"], 1)
        self.assertEqual(op.last_stats["multi_row_cells"], 0)
        assert_legal(self, result, size_x, size_y, 2, 2,
                     0, 0, 10, 2, 1, 1)

    def test_best_segment_uses_cluster_increment_not_static_distance(self):
        dtype = np.float64
        size_x = np.array([4, 4, 4, 4], dtype=dtype)
        size_y = np.array([10, 10, 10, 10], dtype=dtype)
        # Fixed node 3 splits the row into [0,12] and [16,24].  Cell 2 is
        # statically inside the left segment, but inserting it there would
        # displace the existing cluster more than placing it at x=16.
        initial = torch.from_numpy(
            np.array([8, 9, 11, 12, 0, 0, 0, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 24, 10, 1, 10, 3)
        result = op(initial, initial)
        expected = np.array([4, 8, 16, 12, 0, 0, 0, 0], dtype=dtype)
        np.testing.assert_array_equal(result.numpy(), expected)
        assert_legal(self, result, size_x, size_y, 3, 4,
                     0, 0, 24, 10, 1, 10)

    def test_first_feasible_row_after_kmax_is_still_used(self):
        dtype = np.float64
        size_x = np.array([1, 1], dtype=dtype)
        size_y = np.array([1, 64], dtype=dtype)
        # Fixed node 1 blocks rows 0..63; row 64 is the first feasible row.
        initial = torch.from_numpy(np.array([0, 0, 0, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 1, 65, 1, 1, 1)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        self.assertEqual(result[2].item(), 64)
        self.assertEqual(op.last_stats["rows_tried_max"], 65)
        self.assertEqual(op.last_stats["rows_expanded_beyond_kmax"], 1)
        assert_legal(self, result, size_x, size_y, 1, 2,
                     0, 0, 1, 65, 1, 1)

    def test_all_rows_infeasible_returns_none_without_mutating_input(self):
        dtype = np.float64
        size_x = np.array([2], dtype=dtype)
        size_y = np.array([1], dtype=dtype)
        initial = torch.from_numpy(np.array([0, 0], dtype=dtype))
        before = initial.clone()
        op = make_op(size_x, size_y, 0, 0, 1, 1, 1, 1, 1)
        self.assertIsNone(op(initial, initial))
        torch.testing.assert_close(initial, before, rtol=0, atol=0)

    def test_float32_input(self):
        dtype = np.float32
        size_x = np.array([1, 1], dtype=dtype)
        size_y = np.array([1, 1], dtype=dtype)
        initial = torch.from_numpy(np.array([0, 0, 0, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 2)
        result = op(initial, initial)
        self.assertEqual(result.dtype, torch.float32)
        np.testing.assert_array_equal(
            result.numpy(), np.array([0, 1, 0, 0], dtype=dtype))

    def test_zero_handled_cells(self):
        dtype = np.float64
        size_x = np.array([1], dtype=dtype)
        size_y = np.array([2], dtype=dtype)
        initial = torch.from_numpy(np.array([0, 0], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 1, 2, 1, 1, 1)
        result = op(initial, initial)
        torch.testing.assert_close(result, initial, rtol=0, atol=0)
        self.assertEqual(op.last_stats["handled_cells"], 0)
        self.assertEqual(op.last_stats["rows_expanded_beyond_kmax"], 0)

    def test_non_integral_die_height_returns_none(self):
        dtype = np.float64
        size_x = np.array([1], dtype=dtype)
        size_y = np.array([1], dtype=dtype)
        initial = torch.from_numpy(np.array([0, 0], dtype=dtype))
        before = initial.clone()
        op = make_op(size_x, size_y, 0, 0, 1, 1.5, 1, 1, 1)
        self.assertIsNone(op(initial, initial))
        torch.testing.assert_close(initial, before, rtol=0, atol=0)

    def test_invalid_tensor_contracts_return_none(self):
        dtype = np.float64
        size_x = np.array([1, 1], dtype=dtype)
        size_y = np.array([1, 1], dtype=dtype)
        initial = torch.from_numpy(np.array([0, 0, 0, 0], dtype=dtype))

        bad_dtype = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 2)
        bad_dtype.node_size_x = bad_dtype.node_size_x.float()
        self.assertIsNone(bad_dtype(initial, initial))

        bad_length = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 2)
        bad_length.node_size_y = bad_length.node_size_y[:1]
        self.assertIsNone(bad_length(initial, initial))

        bad_map = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 2)
        bad_map.flat_region_boxes_start = torch.tensor([0.0], dtype=torch.float64)
        self.assertIsNone(bad_map(initial, initial))

        noncontiguous = torch.zeros(8, dtype=torch.float64)[::2]
        self.assertFalse(noncontiguous.is_contiguous())
        noncontiguous_op = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 2)
        self.assertIsNotNone(noncontiguous_op(noncontiguous, noncontiguous))

    def test_positions_sizes_and_scalars_are_validated(self):
        dtype = np.float64
        size_x = np.array([1, 1], dtype=dtype)
        size_y = np.array([1, 1], dtype=dtype)
        finite = torch.from_numpy(np.array([0, 1, 0, 0], dtype=dtype))

        for first_is_bad in (True, False):
            init_pos = finite.clone()
            pos = finite.clone()
            (init_pos if first_is_bad else pos)[1] = float("nan")
            op = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 1)
            self.assertIsNone(op(init_pos, pos))

        for axis in ("x", "y"):
            bad_x = size_x.copy()
            bad_y = size_y.copy()
            (bad_x if axis == "x" else bad_y)[1] = 0
            op = make_op(bad_x, bad_y, 0, 0, 2, 1, 1, 1, 1)
            self.assertIsNone(op(finite, finite))

        for scalar_name in ("xl", "row_height"):
            op = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 1)
            setattr(op, scalar_name, float("nan"))
            self.assertIsNone(op(finite, finite))

    def test_zero_sizes_are_allowed_only_for_excluded_nodes(self):
        dtype = np.float64
        size_x = np.array([1, 0, 0], dtype=dtype)
        size_y = np.array([1, 0, 0], dtype=dtype)
        initial = torch.from_numpy(
            np.array([0, 7, 8, 0, 9, 10], dtype=dtype))
        op = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 1,
                     num_terminal_NIs=1, num_filler_nodes=1)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        torch.testing.assert_close(result[1:3], initial[1:3], rtol=0, atol=0)
        torch.testing.assert_close(result[4:6], initial[4:6], rtol=0, atol=0)

    def test_nonuniform_real_subrow_boundaries(self):
        dtype = np.float64
        size_x = np.array([2], dtype=dtype)
        size_y = np.array([10], dtype=dtype)
        initial = torch.from_numpy(np.array([0, 0], dtype=dtype))
        row_boxes = np.array([
            [4, 0, 12, 10],
            [0, 10, 12, 20],
        ], dtype=dtype)
        op = make_op(size_x, size_y, 0, 0, 12, 20, 1, 10, 1,
                     row_boxes=row_boxes)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result.numpy(),
                                      np.array([4, 0], dtype=dtype))

    def test_half_row_equal_cost_prefers_smaller_row_id(self):
        dtype = np.float64
        size_x = np.ones(1, dtype=dtype)
        size_y = np.ones(1, dtype=dtype)
        x = np.zeros(1, dtype=dtype)
        y = np.array([0.5], dtype=dtype)
        initial = torch.from_numpy(np.concatenate((x, y)))
        row_boxes = np.array([
            [0, 0, 2, 1],
            [0, 1, 2, 2],
            [0, 2, 2, 3],
        ], dtype=dtype)
        oracle_selected, oracle_x, oracle_y, _, _ = decimal_oracle(
            x, y, size_x, row_boxes, 0, 1, 1)
        self.assertEqual(oracle_selected, [(0, 0)])
        self.assertEqual(oracle_x, [Decimal(0)])
        self.assertEqual(oracle_y, [Decimal(0)])
        op = make_op(size_x, size_y, 0, 0, 2, 3, 1, 1, 1,
                     row_boxes=row_boxes)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        np.testing.assert_array_equal(result.numpy(),
                                      np.array([0, 0], dtype=dtype))

    def test_three_segment_counterexample_uses_strict_total_order(self):
        dtype = np.float64
        site_width = 1.0e-9
        size_x = np.array([site_width], dtype=dtype)
        size_y = np.ones(1, dtype=dtype)
        x = np.array([100000 * site_width], dtype=dtype)
        y = np.zeros(1, dtype=dtype)
        initial = torch.from_numpy(np.concatenate((x, y)))
        row_boxes = np.array([
            [50000 * site_width, 0, 61271 * site_width, 1],
            [65000 * site_width, 0, 72615 * site_width, 1],
            [90000 * site_width, 0, 100001 * site_width, 1],
        ], dtype=dtype)
        oracle_selected, oracle_x, _, oracle_cost, _ = decimal_oracle(
            x, y, size_x, row_boxes, 0, 1, site_width)
        self.assertEqual(oracle_selected, [(0, 2)])
        self.assertEqual(oracle_x, [Decimal("0.0001")])
        self.assertEqual(oracle_cost, Decimal(0))

        for verify in ("0", "1"):
            with self.subTest(verify=verify), mock.patch.dict(
                    os.environ,
                    {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": verify}):
                op = make_op(size_x, size_y, 0, 0, 100001 * site_width, 1,
                             site_width, 1, 1, row_boxes=row_boxes)
                result = op(initial, initial)
                self.assertIsNotNone(result)
                self.assertEqual(result[0].item(), 1.0e-4)
                self.assertEqual(result[1].item(), 0.0)
                actual_segment = next(
                    segment_id for segment_id, (left, right) in enumerate(
                        row_boxes[:, (0, 2)])
                    if (result[0].item() >= left and
                        result[0].item() + site_width <= right))
                self.assertEqual(actual_segment, 2)

    def test_roundoff_guard_clamps_only_inside_derived_bound(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        members = 4
        span = 10.0
        new_cost = 3.0
        old_cost = 3.0
        scale = abs(new_cost) + abs(old_cost) + members * span ** 2
        bound = (8192.0 * members * np.finfo(np.float64).eps * scale)
        self.assertEqual(cpp._test_roundoff_guard(
            -bound / 2.0, new_cost, old_cost, members, span), 0.0)
        with self.assertRaisesRegex(RuntimeError, "unexpectedly negative"):
            cpp._test_roundoff_guard(
                -bound * 2.0, new_cost, old_cost, members, span)

    def test_roundoff_prune_bound_has_safe_inner_and_strict_outer_sides(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        members = 4
        span = 10.0
        new_cost = 3.0
        old_cost = 3.0
        expected = (8192.0 * members * np.finfo(np.float64).eps *
                    (abs(new_cost) + abs(old_cost) + members * span ** 2))
        actual = cpp._test_roundoff_bound(
            new_cost, old_cost, members, span)
        self.assertEqual(actual, expected)
        best = 10.0
        threshold = best + actual
        # Production rounds the threshold one ULP upward.  Equality and its
        # immediate outer neighbor therefore cannot prune; the next value can.
        upward = np.nextafter(threshold, np.inf)
        self.assertFalse(cpp._test_strict_prune(threshold, best, actual))
        self.assertFalse(cpp._test_strict_prune(upward, best, actual))
        self.assertTrue(cpp._test_strict_prune(
            np.nextafter(upward, np.inf), best, actual))

    def test_large_coordinate_counterexample_matches_binary64_full_scan(self):
        dtype = np.float64
        size_x = np.array([2, 2, 1], dtype=dtype)
        size_y = np.ones(3, dtype=dtype)
        x = np.full(3, 1.0e16, dtype=dtype)
        y = np.zeros(3, dtype=dtype)
        initial = torch.from_numpy(np.concatenate((x, y)))
        row_boxes = np.array([
            [0, 0, 5, 1],
            [7, 0, 8, 1],
        ], dtype=dtype)
        oracle_selected, oracle_x, oracle_y, oracle_cost, _ = decimal_oracle(
            x, y, size_x, row_boxes, 0, 1, 1)
        self.assertEqual(oracle_selected, [(0, 0), (0, 0), (0, 1)])
        self.assertEqual(oracle_x, [Decimal(1), Decimal(3), Decimal(7)])
        self.assertEqual(oracle_y, [Decimal(0), Decimal(0), Decimal(0)])
        self.assertEqual(
            oracle_cost, Decimal("299999999999999780000000000000059"))

        results = []
        for verify in ("0", "1"):
            with self.subTest(verify=verify), mock.patch.dict(
                    os.environ,
                    {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": verify}):
                op = make_op(size_x, size_y, 0, 0, 8, 1, 1, 1, 3,
                             row_boxes=row_boxes)
                result = op(initial, initial)
                self.assertIsNotNone(result)
                results.append(result)
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
        # Exhaustive binary64 trials tie and therefore select segment 0.  The
        # exact Decimal objective above selects segment 1; this assertion keeps
        # the distinct numerical contracts explicit instead of hiding either.
        np.testing.assert_array_equal(
            results[0].numpy(), np.array([0, 2, 4, 0, 0, 0], dtype=dtype))

    def test_pruned_candidate_roundoff_envelope_r3_counterexample(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        dtype = torch.float64
        scale = np.ldexp(1.0, 332)
        far = np.ldexp(1.0, 498)
        pos = torch.tensor([-far, 0.0, 0.0, 0.0], dtype=dtype)
        widths = torch.tensor([2 * scale, scale], dtype=dtype)
        ones = torch.ones(2, dtype=dtype)
        boxes = torch.tensor([
            [scale, 0, 2 * scale, 1],
            [3 * scale, 0, 6 * scale, 1],
        ], dtype=dtype).reshape(-1)
        empty_d = torch.empty(0, dtype=dtype)
        start = torch.tensor([0], dtype=torch.int32)
        empty_i = torch.empty(0, dtype=torch.int32)
        results = []
        for verify in ("0", "1"):
            with self.subTest(verify=verify), mock.patch.dict(
                    os.environ,
                    {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": verify}):
                out, _ = cpp.forward(
                    pos, pos, widths, ones, ones, empty_d, start, empty_i,
                    boxes, 0, 0, 6 * scale, 1, scale, 1,
                    1, 64, 2, 0, 0)
                results.append(out)
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
        self.assertEqual(
            [value.hex() for value in results[0].tolist()],
            [(3 * scale).hex(), (5 * scale).hex(),
             0.0.hex(), 0.0.hex()])

    def test_r4_gate_segment_cannot_hide_far_cancellation_winner(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        dtype = torch.float64
        scale = np.ldexp(1.0, 332)
        far = np.ldexp(1.0, 498)
        pos = torch.tensor([-far, 0.0, 0.0, 0.0], dtype=dtype)
        widths = torch.tensor([2 * scale, scale], dtype=dtype)
        ones = torch.ones(2, dtype=dtype)
        empty_d = torch.empty(0, dtype=dtype)
        start = torch.tensor([0], dtype=torch.int32)
        empty_i = torch.empty(0, dtype=torch.int32)
        box_sets = (
            [[scale, 0, 2 * scale, 1],
             [3 * scale, 0, 4 * scale, 1],
             [5 * scale, 0, 8 * scale, 1]],
            [[scale, 0, 2 * scale, 1],
             [5 * scale, 0, 8 * scale, 1]],
        )
        outputs = {}
        for boxes in box_sets:
            for verify in ("0", "1"):
                with self.subTest(segments=len(boxes), verify=verify), \
                        mock.patch.dict(
                            os.environ,
                            {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH":
                             verify}):
                    out, _ = cpp.forward(
                        pos, pos, widths, ones, ones, empty_d, start, empty_i,
                        torch.tensor(boxes, dtype=dtype).reshape(-1),
                        0, 0, 8 * scale, 1, scale, 1,
                        1, 64, 2, 0, 0)
                    outputs[(len(boxes), verify)] = out
        expected = [(5 * scale).hex(), (7 * scale).hex(),
                    0.0.hex(), 0.0.hex()]
        for output in outputs.values():
            self.assertEqual([value.hex() for value in output.tolist()],
                             expected)
        torch.testing.assert_close(outputs[(3, "0")], outputs[(3, "1")],
                                   rtol=0, atol=0)
        torch.testing.assert_close(outputs[(2, "0")], outputs[(2, "1")],
                                   rtol=0, atol=0)
        torch.testing.assert_close(outputs[(3, "0")], outputs[(2, "0")],
                                   rtol=0, atol=0)

    def test_row_envelope_monotonicity_with_far_power_of_two_old_cost(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        dtype = torch.float64
        rng = np.random.RandomState(54004)
        for sample in range(12):
            with self.subTest(sample=sample):
                exponent = int(rng.randint(40, 321))
                scale = np.ldexp(1.0, exponent)
                far = np.ldexp(1.0, exponent + 166)
                pos = torch.tensor(
                    [-far, 0.0, 0.0, 0.0], dtype=dtype)
                widths = torch.tensor(
                    [2 * scale, scale], dtype=dtype)
                ones = torch.ones(2, dtype=dtype)
                boxes = torch.tensor([
                    [scale, 0, 2 * scale, 1],
                    [3 * scale, 0, 4 * scale, 1],
                    [5 * scale, 0, 6 * scale, 1],
                    [7 * scale, 0, 8 * scale, 1],
                    [9 * scale, 0, 12 * scale, 1],
                ], dtype=dtype).reshape(-1)
                empty_d = torch.empty(0, dtype=dtype)
                start = torch.tensor([0], dtype=torch.int32)
                empty_i = torch.empty(0, dtype=torch.int32)
                outputs = []
                for verify in ("0", "1"):
                    with mock.patch.dict(
                            os.environ,
                            {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH":
                             verify}):
                        out, _ = cpp.forward(
                            pos, pos, widths, ones, ones, empty_d, start,
                            empty_i, boxes, 0, 0, 12 * scale, 1, scale, 1,
                            1, 64, 2, 0, 0)
                        outputs.append(out)
                torch.testing.assert_close(
                    outputs[0], outputs[1], rtol=0, atol=0)
                self.assertGreaterEqual(outputs[0][1].item(), 9 * scale)

    def test_cluster_cost_upper_covers_multi_cluster_cascade(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        desired_x = torch.tensor(
            [0.0, 10.0, 20.0, 21.0, 22.0], dtype=torch.float64)
        widths = torch.tensor(
            [1.0, 1.0, 100.0, 1.0, 1.0], dtype=torch.float64)
        trace = cpp._test_single_segment_aggregate_trace(
            desired_x, widths, 0.0, 256.0)
        self.assertEqual(tuple(trace.shape), (5, 4))
        removed = trace[:, 0].tolist()
        self.assertGreaterEqual(removed[3], 3)
        self.assertGreaterEqual(removed[4], 1)
        for upper, recomputed in trace[:, 2:4].tolist():
            self.assertTrue(np.isfinite(upper))
            self.assertGreaterEqual(upper, recomputed)

        row_boxes = np.array(
            [[0, 0, 256, 1], [260, 0, 300, 1]], dtype=np.float64)
        initial = torch.cat((desired_x, torch.zeros(5, dtype=torch.float64)))
        op = make_op(widths.numpy(), np.ones(5, dtype=np.float64),
                     0, 0, 300, 1, 1, 1, 5, row_boxes=row_boxes)
        with mock.patch.dict(
                os.environ,
                {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": "1"}):
            result = op(initial, initial)
        self.assertIsNotNone(result)
        self.assertGreater(op.last_stats["side_closures"], 0)

    def test_nonfinite_candidate_envelope_executes_feasible_trial(self):
        length = np.ldexp(1.0, 513)
        unit = np.ldexp(1.0, 462)
        size_x = np.array([2 * unit, unit], dtype=np.float64)
        size_y = np.ones(2, dtype=np.float64)
        x = np.array([length, length + 2 * unit], dtype=np.float64)
        initial = torch.from_numpy(np.concatenate((x, np.zeros(2))))
        row_boxes = np.array([
            [0, 0, length, 1],
            [length + 2 * unit, 0, length + 3 * unit, 1],
        ], dtype=np.float64)
        op = make_op(size_x, size_y, 0, 0, length + 3 * unit, 1,
                     unit, 1, 2, row_boxes=row_boxes)
        with mock.patch.dict(
                os.environ,
                {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": "1"}):
            result = op(initial, initial)
        self.assertIsNotNone(result)
        self.assertGreaterEqual(op.last_stats["degraded_trials"], 1)
        self.assertEqual(result[1].item(), length + 2 * unit)

    def test_nonfinite_left_frontier_r3_counterexample_matches_single_segment(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        dtype = torch.float64
        scale = np.ldexp(1.0, 971)
        far = np.ldexp(1.0, 1023)
        xh = far + 4 * scale
        pos = torch.tensor([far, 0.0], dtype=dtype)
        width = torch.tensor([2 * scale], dtype=dtype)
        one = torch.ones(1, dtype=dtype)
        empty_d = torch.empty(0, dtype=dtype)
        start = torch.tensor([0], dtype=torch.int32)
        empty_i = torch.empty(0, dtype=torch.int32)
        outputs = {}
        box_sets = (
            [[0, 0, scale, 1], [far, 0, xh, 1]],
            [[far, 0, xh, 1]],
        )
        for verify in ("0", "1"):
            with mock.patch.dict(
                    os.environ,
                    {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": verify}):
                for boxes in box_sets:
                    out, _ = cpp.forward(
                        pos, pos, width, one, one, empty_d, start, empty_i,
                        torch.tensor(boxes, dtype=dtype).reshape(-1),
                        0, 0, xh, 1, scale, 1, 1, 64, 1, 0, 0)
                    outputs[(verify, len(boxes))] = out
        for output in outputs.values():
            self.assertEqual(
                [value.hex() for value in output.tolist()],
                [far.hex(), 0.0.hex()])

    def test_random_power_of_two_old_cost_cancellation_matches_full_scan(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        dtype = torch.float64
        rng = np.random.RandomState(53001)
        for sample in range(8):
            with self.subTest(sample=sample):
                exponent = int(rng.randint(40, 321))
                scale = np.ldexp(1.0, exponent)
                far = np.ldexp(1.0, exponent + 166)
                # Sorted desired x values first put two cells in each segment;
                # the fifth insertion then compares two large old costs whose
                # incremental costs are small by comparison.
                xs = [-far, -far, far, far, far]
                widths = [2 * scale, scale, 2 * scale, scale, scale]
                pos = torch.tensor(xs + [0.0] * 5, dtype=dtype)
                width = torch.tensor(widths, dtype=dtype)
                one = torch.ones(5, dtype=dtype)
                boxes = torch.tensor([
                    [scale, 0, 8 * scale, 1],
                    [10 * scale, 0, 18 * scale, 1],
                ], dtype=dtype).reshape(-1)
                empty_d = torch.empty(0, dtype=dtype)
                start = torch.tensor([0], dtype=torch.int32)
                empty_i = torch.empty(0, dtype=torch.int32)
                results = []
                for verify in ("0", "1"):
                    with mock.patch.dict(
                            os.environ,
                            {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": verify}):
                        out, _ = cpp.forward(
                            pos, pos, width, one, one, empty_d, start, empty_i,
                            boxes, 0, 0, 18 * scale, 1, scale, 1,
                            1, 64, 5, 0, 0)
                        results.append(out)
                torch.testing.assert_close(
                    results[0], results[1], rtol=0, atol=0)

    def test_nonfinite_right_frontier_does_not_close_feasible_left(self):
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        dtype = torch.float64
        unit = np.ldexp(1.0, 410)
        scale = np.ldexp(1.0, 460)
        far = np.ldexp(1.0, 512)
        pos = torch.tensor([4 * scale + unit, 0.0], dtype=dtype)
        width = torch.tensor([2 * scale], dtype=dtype)
        one = torch.ones(1, dtype=dtype)
        empty_d = torch.empty(0, dtype=dtype)
        start = torch.tensor([0], dtype=torch.int32)
        empty_i = torch.empty(0, dtype=torch.int32)
        outputs = []
        for boxes in (
                [[0, 0, 4 * scale, 1], [far - scale, 0, far, 1]],
                [[0, 0, 4 * scale, 1]]):
            with mock.patch.dict(
                    os.environ,
                    {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": "1"}):
                out, _ = cpp.forward(
                    pos, pos, width, one, one, empty_d, start, empty_i,
                    torch.tensor(boxes, dtype=dtype).reshape(-1),
                    0, 0, far, 1, unit, 1, 1, 64, 1, 0, 0)
                outputs.append(out)
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        self.assertEqual(
            [value.hex() for value in outputs[0].tolist()],
            [(2 * scale).hex(), 0.0.hex()])

    def test_welford_trial_costs_match_high_precision_oracle(self):
        dtype = np.float64
        x = np.array([4.25, 4.5, 4.75, 5.0, 5.25], dtype=dtype)
        y = np.zeros(len(x), dtype=dtype)
        widths = np.ones(len(x), dtype=dtype)
        row_boxes = np.array([[0, 0, 16, 1]], dtype=dtype)
        _, _, _, _, oracle_trials = decimal_oracle(
            x, y, widths, row_boxes, 0, 1, 1)
        expected_costs = [cost for _, _, _, cost in oracle_trials]
        cpp = abacus_rs_legalize.abacus_rs_legalize_cpp
        actual_costs = cpp._test_single_segment_trial_costs(
            torch.from_numpy(x), torch.from_numpy(widths), 0.0, 16.0).tolist()
        self.assertEqual(len(actual_costs), len(expected_costs))
        with localcontext() as context:
            context.prec = 80
            for actual, expected in zip(actual_costs, expected_costs):
                self.assertLessEqual(
                    abs(Decimal.from_float(actual) - expected),
                    Decimal("1e-12"))

    def test_random_selection_and_cost_match_decimal_full_enumeration(self):
        dtype = np.float64
        base = 1.0e12
        segment_offsets = (
            ((0, 6), (8, 14), (16, 22)),
            ((0, 5), (7, 12), (14, 19), (21, 28)),
            ((0, 4), (6, 11), (13, 18), (20, 24), (26, 28)),
        )
        # Every row has 2--5 segments and the first row has the three-segment
        # shape required to exercise strict segment-order comparisons.
        row_boxes = np.array([
            [base + left, row, base + right, row + 1]
            for row, segments in enumerate(segment_offsets)
            for left, right in segments
        ], dtype=dtype)
        row_segments = [
            [(base + left, base + right) for left, right in segments]
            for segments in segment_offsets
        ]
        for seed in range(10):
            with self.subTest(seed=seed):
                rng = np.random.RandomState(31000 + seed)
                count = 12
                size_x = rng.randint(1, 4, size=count).astype(dtype)
                size_y = np.ones(count, dtype=dtype)
                x = (base + rng.uniform(-2, 30, size=count)).astype(dtype)
                y = rng.uniform(-0.4, 2.4, size=count).astype(dtype)
                initial = torch.from_numpy(np.concatenate((x, y)))
                oracle_selected, oracle_x, oracle_y, oracle_cost, _ = decimal_oracle(
                    x, y, size_x, row_boxes, 0, 1, 1)
                op = make_op(size_x, size_y, base, 0, base + 28, 3,
                             1, 1, count, row_boxes=row_boxes)
                with mock.patch.dict(
                        os.environ,
                        {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": "1"}):
                    result = op(initial, initial)
                self.assertIsNotNone(result)
                result_np = result.numpy()
                actual_selected = []
                for cell_id in range(count):
                    row_id = int(round(result_np[count + cell_id]))
                    segment_id = next(
                        segment_id
                        for segment_id, (left, right) in enumerate(
                            row_segments[row_id])
                        if (result_np[cell_id] >= left - 1e-7 and
                            result_np[cell_id] + size_x[cell_id] <= right + 1e-7))
                    actual_selected.append((row_id, segment_id))
                self.assertEqual(actual_selected, oracle_selected)
                np.testing.assert_array_equal(
                    result_np[:count], np.array([float(value) for value in oracle_x]))
                np.testing.assert_array_equal(
                    result_np[count:], np.array([float(value) for value in oracle_y]))
                with localcontext() as context:
                    context.prec = 80
                    actual_cost = sum(
                        (Decimal(str(float(result_np[cell_id]))) -
                         Decimal(str(float(x[cell_id])))) ** 2 +
                        (Decimal(str(float(result_np[count + cell_id]))) -
                         Decimal(str(float(y[cell_id])))) ** 2
                        for cell_id in range(count))
                self.assertEqual(actual_cost, oracle_cost)

    def test_random_large_coordinates_and_half_rows_match_decimal_oracle(self):
        dtype = np.float64
        row_boxes = np.array([
            [left, row, right, row + 1]
            for row in range(3)
            for left, right in ((0, 100), (1.0e9, 1.0e9 + 100))
        ], dtype=dtype)
        row_segments = [[(0, 100), (1.0e9, 1.0e9 + 100)] for _ in range(3)]
        rng = np.random.RandomState(41000)
        # Use a fresh placement per sample so the test isolates the requested
        # global half-row ordering from later capacity-dependent row choices.
        # The separate multi-cell 1e12 random test above covers cluster merges.
        for sample in range(12):
            with self.subTest(sample=sample):
                size_x = np.array([rng.randint(1, 4)], dtype=dtype)
                size_y = np.ones(1, dtype=dtype)
                # At this scale the ULP is 2 and the squared horizontal cost is
                # about 1e32.  The 0.25 vertical term is lost when added to it,
                # so row_id is the only reliable half-row tie-break constraint.
                x = np.array([
                    1.0e16 + 2.0 * rng.randint(-500000, 500001)
                ], dtype=dtype)
                y = np.array([rng.randint(0, 3) + 0.5], dtype=dtype)
                initial = torch.from_numpy(np.concatenate((x, y)))
                oracle_selected, oracle_x, oracle_y, _, _ = decimal_oracle(
                    x, y, size_x, row_boxes, 0, 1, 1)
                op = make_op(size_x, size_y, 0, 0, 1.0e9 + 100, 3,
                             1, 1, 1, row_boxes=row_boxes)
                with mock.patch.dict(
                        os.environ,
                        {"DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH": "1"}):
                    result = op(initial, initial)
                self.assertIsNotNone(result)
                result_np = result.numpy()
                row_id = int(round(result_np[1]))
                segment_id = next(
                    segment_id
                    for segment_id, (left, right) in enumerate(
                        row_segments[row_id])
                    if (result_np[0] >= left - 1e-7 and
                        result_np[0] + size_x[0] <= right + 1e-7))
                self.assertEqual([(row_id, segment_id)], oracle_selected)
                np.testing.assert_array_equal(
                    result_np[:1], np.array([float(value) for value in oracle_x]))
                np.testing.assert_array_equal(
                    result_np[1:], np.array([float(value) for value in oracle_y]))

    def test_derived_coordinate_overflow_and_row_range_fail_cleanly(self):
        dtype = np.float64
        size_x = np.array([1, 1.0e308], dtype=dtype)
        size_y = np.ones(2, dtype=dtype)
        initial = torch.from_numpy(
            np.array([0, 1.0e308, 0, 0], dtype=dtype))
        before = initial.clone()
        overflow_obstacle = make_op(
            size_x, size_y, 0, 0, 10, 1, 1, 1, 1)
        self.assertIsNone(overflow_obstacle(initial, initial))
        torch.testing.assert_close(initial, before, rtol=0, atol=0)

        one_x = np.ones(1, dtype=dtype)
        far_row = np.array([[0, 1.0e12, 10, 1.0e12 + 1]], dtype=dtype)
        one_pos = torch.from_numpy(np.array([0, 0], dtype=dtype))
        out_of_die_row = make_op(
            one_x, one_x, 0, 0, 10, 1, 1, 1, 1, row_boxes=far_row)
        self.assertIsNone(out_of_die_row(one_pos, one_pos))

        far_cell = torch.from_numpy(np.array([0, 1.0e308], dtype=dtype))
        large_vertical_cost = make_op(one_x, one_x, 0, 0, 10, 1, 1, 1, 1)
        self.assertIsNone(large_vertical_cost(far_cell, far_cell))

    def test_large_local_coordinate_long_cluster_is_stable(self):
        dtype = np.float64
        count = 1024
        xl = 1.0e12
        xh = xl + 1.0e9
        size_x = np.ones(count, dtype=dtype)
        size_y = np.ones(count, dtype=dtype)
        x = np.full(count, xl + 5.0e8, dtype=dtype)
        y = np.zeros(count, dtype=dtype)
        initial = torch.from_numpy(np.concatenate((x, y)))
        op = make_op(size_x, size_y, xl, 0, xh, 1, 1, 1, count)
        result = op(initial, initial)
        self.assertIsNotNone(result)
        result_x = result[:count].numpy()
        expected_x = xl + 5.0e8 - 512 + np.arange(count, dtype=dtype)
        np.testing.assert_array_equal(result_x, expected_x)
        self.assertTrue(np.all(result[count:].numpy() == 0))
        with localcontext() as context:
            context.prec = 80
            target = Decimal(str(xl + 5.0e8))
            actual_cost = sum(
                (Decimal(str(float(value))) - target) ** 2
                for value in result_x)
            expected_cost = sum(
                Decimal(offset) ** 2 for offset in range(-512, 512))
        self.assertEqual(actual_cost, expected_cost)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_round_trip_preserves_device_and_dtype(self):
        dtype = np.float32
        size_x = np.array([1, 1], dtype=dtype)
        size_y = np.array([1, 1], dtype=dtype)
        initial = torch.zeros(4, dtype=torch.float32, device="cuda")
        op = make_op(size_x, size_y, 0, 0, 2, 1, 1, 1, 2,
                     device="cuda")
        result = op(initial, initial)
        self.assertIsNotNone(result)
        self.assertEqual(result.device, initial.device)
        self.assertEqual(result.dtype, initial.dtype)
        np.testing.assert_array_equal(
            result.cpu().numpy(), np.array([0, 1, 0, 0], dtype=dtype))


class _MockAbacusRS(object):
    def __init__(self, events, result):
        self.events = events
        self.result = result
        self.last_stats = {
            "moved_cells": 0,
            "max_disp_h": 0,
            "mean_disp_h": 0,
            "rows_tried_mean": 0,
            "rows_expanded_beyond_kmax": 0,
        }

    def __call__(self, init_pos, pos):
        self.events.append("ars")
        if self.result is None:
            init_pos.fill_(777)
            pos.fill_(888)
            return None
        return self.result.clone()


class BasicPlaceAbacusRSIntegrationTest(unittest.TestCase):
    def _build_op(self, engine, events, ars=None, legal_results=(True, True),
                  import_failure=False):
        dtype = torch.float64
        data = SimpleNamespace(
            node_size_x=torch.ones(1, dtype=dtype),
            node_size_y=torch.ones(1, dtype=dtype),
            num_pins_in_nodes=torch.ones(1, dtype=dtype),
            flat_region_boxes=torch.empty(0, dtype=dtype),
            flat_region_boxes_start=torch.tensor([0], dtype=torch.int32),
            node2fence_region_map=torch.empty(0, dtype=torch.int32),
        )
        placedb = SimpleNamespace(
            xl=0, yl=0, xh=10, yh=1, site_width=1, row_height=1,
            num_bins_x=1, num_bins_y=1, num_movable_nodes=1,
            num_terminal_NIs=0, num_filler_nodes=0,
            rows=np.array([[0, 0, 10, 1]], dtype=np.float64),
        )
        params = SimpleNamespace(lg_engine=engine, abacus_legalize_flag=True)
        calls = {"gl_inputs": [], "al_inputs": []}

        def ml_call(pos, init_pos):
            events.append("ml")
            return pos + 10

        def gl_call(init_pos, pos):
            events.append("gl")
            calls["gl_inputs"].append((init_pos.clone(), pos.clone()))
            return pos + 20

        def al_call(init_pos, pos):
            events.append("al")
            calls["al_inputs"].append((init_pos.clone(), pos.clone()))
            return pos + 30

        legal_results = iter(legal_results)

        def legality_call(pos):
            events.append("legal")
            return next(legal_results)

        owner = object.__new__(basic_place.BasicPlace)
        owner.op_collections = SimpleNamespace(legality_check_op=legality_call)
        real_import = __import__

        def guarded_import(name, *args, **kwargs):
            if (import_failure and
                    name.startswith("dreamplace.ops.abacus_rs_legalize")):
                raise ImportError("mock missing abacus_rs shared object")
            return real_import(name, *args, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                basic_place.macro_legalize, "MacroLegalize",
                return_value=mock.Mock(side_effect=ml_call)))
            stack.enter_context(mock.patch.object(
                basic_place.greedy_legalize, "GreedyLegalize",
                return_value=mock.Mock(side_effect=gl_call)))
            stack.enter_context(mock.patch.object(
                basic_place.abacus_legalize, "AbacusLegalize",
                return_value=mock.Mock(side_effect=al_call)))
            stack.enter_context(mock.patch("builtins.__import__",
                                           side_effect=guarded_import))
            if ars is not None:
                stack.enter_context(mock.patch.object(
                    abacus_rs_legalize, "AbacusRSLegalize", return_value=ars))
            op = owner.build_legalization(params, placedb, data,
                                          torch.device("cpu"))
        return op, calls

    def test_none_result_falls_back_without_polluting_pos1(self):
        events = []
        ars = _MockAbacusRS(events, None)
        op, calls = self._build_op("abacus_rs", events, ars=ars)
        original = torch.tensor([1.0, 2.0], dtype=torch.float64)
        result = op(original)
        self.assertEqual(events, ["ml", "ars", "gl", "legal", "al", "legal"])
        torch.testing.assert_close(calls["gl_inputs"][0][0], original + 10)
        torch.testing.assert_close(calls["gl_inputs"][0][1], original + 10)
        torch.testing.assert_close(calls["al_inputs"][0][0], original + 10)
        torch.testing.assert_close(result, original + 60)
        torch.testing.assert_close(
            original, torch.tensor([1.0, 2.0], dtype=torch.float64))

    def test_illegal_result_falls_back_in_original_order(self):
        events = []
        illegal = torch.tensor([-1.0, -1.0], dtype=torch.float64)
        ars = _MockAbacusRS(events, illegal)
        op, calls = self._build_op(
            "abacus_rs", events, ars=ars,
            legal_results=(False, True, True))
        original = torch.tensor([1.0, 2.0], dtype=torch.float64)
        result = op(original)
        self.assertEqual(
            events, ["ml", "ars", "legal", "gl", "legal", "al", "legal"])
        torch.testing.assert_close(calls["gl_inputs"][0][0], original + 10)
        torch.testing.assert_close(calls["al_inputs"][0][0], original + 10)
        torch.testing.assert_close(result, original + 60)

    def test_legal_abacus_rs_result_returns_directly(self):
        events = []
        legal_result = torch.tensor([3.0, 0.0], dtype=torch.float64)
        ars = _MockAbacusRS(events, legal_result)
        op, calls = self._build_op(
            "abacus_rs", events, ars=ars, legal_results=(True,))
        original = torch.tensor([1.0, 2.0], dtype=torch.float64)
        result = op(original)
        self.assertEqual(events, ["ml", "ars", "legal"])
        self.assertEqual(calls["gl_inputs"], [])
        self.assertEqual(calls["al_inputs"], [])
        torch.testing.assert_close(result, legal_result, rtol=0, atol=0)

    def test_default_does_not_import_abacus_rs_when_shared_object_is_missing(self):
        events = []
        op, _ = self._build_op(
            "default", events, import_failure=True)
        original = torch.tensor([1.0, 2.0], dtype=torch.float64)
        result = op(original)
        self.assertEqual(events, ["ml", "gl", "legal", "al", "legal"])
        torch.testing.assert_close(result, original + 60)

    def test_nonempty_fence_logs_once_and_builds_original_multi_fence_path(self):
        params = SimpleNamespace(
            random_seed=1, global_place_flag=False,
            random_center_init_flag=False, gpu=False, timing_opt_flag=False,
            macro_place_flag=False, lg_engine="abacus_rs")
        placedb = SimpleNamespace(
            num_nodes=1, num_physical_nodes=1, num_movable_nodes=1,
            num_filler_nodes=0, dtype=np.float64,
            node_x=np.array([0], dtype=np.float64),
            node_y=np.array([0], dtype=np.float64),
            regions=[np.array([[0, 0, 10, 1]], dtype=np.float64)])
        multi_result = (mock.sentinel.multi, mock.sentinel.individual)
        passthrough_builders = (
            "build_pin_pos", "build_move_boundary", "build_hpwl", "build_pws",
            "build_legality_check", "build_detailed_placement",
            "build_draw_placement")
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                basic_place, "PlaceDataCollection", return_value=SimpleNamespace()))
            for name in passthrough_builders:
                stack.enter_context(mock.patch.object(
                    basic_place.BasicPlace, name, return_value=mock.sentinel.op))
            multi = stack.enter_context(mock.patch.object(
                basic_place.BasicPlace, "build_multi_fence_region_legalization",
                return_value=multi_result))
            single = stack.enter_context(mock.patch.object(
                basic_place.BasicPlace, "build_legalization",
                return_value=mock.sentinel.single))
            error = stack.enter_context(mock.patch.object(
                basic_place.logging, "error"))
            owner = basic_place.BasicPlace(params, placedb, timer=None)
        self.assertIs(owner.op_collections.legalize_op, mock.sentinel.multi)
        self.assertIs(owner.op_collections.individual_legalize_op,
                      mock.sentinel.individual)
        multi.assert_called_once()
        single.assert_not_called()
        error.assert_called_once_with(
            "lg_engine=abacus_rs does not support fence regions; "
            "using the existing multi-fence legalization path")

    def test_default_import_isolated_from_abacus_rs_package(self):
        root = os.path.dirname(os.path.dirname(
            os.path.abspath(basic_place.__file__)))
        script = r'''import importlib.abc
import sys

class BlockAbacusRS(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("dreamplace.ops.abacus_rs_legalize"):
            raise ImportError("abacus_rs blocked before BasicPlace import")
        return None

sys.meta_path.insert(0, BlockAbacusRS())
import dreamplace.BasicPlace
assert not any(name.startswith("dreamplace.ops.abacus_rs_legalize")
               for name in sys.modules)
print("DEFAULT_IMPORT_OK NO_ABACUS_RS_MODULES")
'''
        environment = os.environ.copy()
        environment["PYTHONPATH"] = root
        completed = subprocess.run(
            [sys.executable, "-P", "-c", script], cwd=root,
            env=environment, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        self.assertIn("DEFAULT_IMPORT_OK NO_ABACUS_RS_MODULES",
                      completed.stdout)

    def test_selected_engine_import_failure_uses_original_fallback(self):
        events = []
        with mock.patch.object(basic_place.logging, "error") as error:
            op, _ = self._build_op(
                "abacus_rs", events, import_failure=True)
        original = torch.tensor([1.0, 2.0], dtype=torch.float64)
        result = op(original)
        self.assertEqual(events, ["ml", "gl", "legal", "al", "legal"])
        self.assertEqual(error.call_count, 1)
        torch.testing.assert_close(result, original + 60)


if __name__ == "__main__":
    unittest.main()
