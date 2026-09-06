##
# @file   abacus_rs_legalize_unittest.py
# @brief  Unit tests for deterministic cross-row Abacus legalization
#

import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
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
        self.assertTrue(np.isfinite(result_x).all())
        np.testing.assert_array_equal(np.diff(result_x),
                                      np.ones(count - 1, dtype=dtype))
        self.assertGreaterEqual(result_x[0], xl)
        self.assertLessEqual(result_x[-1] + 1, xh)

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
