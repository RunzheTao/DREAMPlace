##
# @file   almplace_entry_unittest.py
# @brief  GFIX4 fence for ALM runtime net-weighting entry contract.
#

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock


HERE = os.path.dirname(os.path.abspath(__file__))
INSTALL_OR_SRC = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
for _p in (INSTALL_OR_SRC, os.path.join(INSTALL_OR_SRC, "dreamplace")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ALMPlace  # noqa: E402


class _ReachedPostGuard(Exception):
    """The mock constructor proves that execution crossed the entry fence."""


class TestRuntimeNetWeightingEntryFence(unittest.TestCase):
    @staticmethod
    def _params(global_place, timing, weighting):
        return SimpleNamespace(
            alm={},
            global_place_flag=global_place,
            timing_opt_flag=timing,
            enable_net_weighting=weighting,
            dump_global_place_solution_flag=False,
            plot_flag=False,
            legalize_flag=False,
            dump_legalize_solution_flag=False,
            detailed_place_flag=False)

    @staticmethod
    def _placer():
        placer = ALMPlace.ALMPlace.__new__(ALMPlace.ALMPlace)
        placer.data_collections = object()
        placer.op_collections = SimpleNamespace(hpwl_op=None)
        placer.pos = [ALMPlace.torch.zeros(2)]
        return placer

    def test_all_global_timing_weighting_combinations(self):
        def stop_after_guard(*args, **kwargs):
            raise _ReachedPostGuard()

        metric = mock.Mock()
        with mock.patch.object(
                ALMPlace.PlaceObjALM, "PlaceObjALM",
                side_effect=stop_after_guard):
            with mock.patch.object(
                    ALMPlace.EvalMetrics, "EvalMetrics", return_value=metric):
                for global_place, timing, weighting in (
                        (1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)):
                    with self.subTest(
                            global_place=global_place, timing=timing,
                            weighting=weighting):
                        params = self._params(global_place, timing, weighting)
                        if (global_place, timing, weighting) == (1, 1, 1):
                            with self.assertRaisesRegex(
                                    RuntimeError,
                                    r"does not support runtime net weighting"):
                                self._placer()(params, object(), 0.0)
                        elif global_place:
                            with self.assertRaises(_ReachedPostGuard):
                                self._placer()(params, object(), 0.0)
                        else:
                            placedb = SimpleNamespace(
                                num_movable_nodes=1, num_nodes=1, apply=lambda *args: None)
                            self.assertEqual(
                                len(self._placer()(params, placedb, 0.0)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
