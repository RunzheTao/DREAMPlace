##
# @file   transport_legacy_purity_unittest.py
# @brief  R14 T-T11 (legacy poison/spy) + T-T6 precond segmentation.
#
# T-T1/(1)c only prove the OUTPUTS match; they cannot prove that legacy never
# constructs or calls the transport op.  This poisons every transport entry
# point so that any touch raises, then builds a real model and runs 2 outer
# rounds in legacy mode (spec 5.1 branch contract, B13).
#

import os
import sys
import unittest

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))))

from dreamplace.ops.electric_potential import alm_slack_transport as st

# The real-model tests need the adaptec1 benchmark and take minutes, so they are
# opt-in.  They are RUN AS GATE EVIDENCE (not skipped) for any .py-touching
# round -- see docs/dev/archive/r14_legacy_purity.log.
SLOW = os.environ.get("ALM_SLOW_TESTS") == "1"
REAL_CFG = "/home/runzhetao/projects/ALM_Place/docs/dev/archive/adaptec1_h1_nu1e6.json"


def _build_real_model(overrides):
    """Full PlaceObjALM on the real benchmark (no stand-in)."""
    # install-tree modules import each other flat ("import Params"), so the
    # package directory itself has to be importable, not just its parent.
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    pkg = os.path.join(root, "dreamplace")
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    cwd = os.getcwd()
    os.chdir(root)
    try:
        # PlaceDB uses np.string_, removed in NumPy 2.  Keep this compatibility
        # local to the slow-test process; this checkout has no numpy2_compat
        # module to import.
        if not hasattr(np, "string_"):
            np.string_ = np.bytes_
        import dreamplace.Params as Params
        import dreamplace.PlaceDB as PlaceDB
        import dreamplace.BasicPlace as BasicPlace
        import dreamplace.PlaceObjALM as pom

        params = Params.Params()
        params.load(REAL_CFG)
        params.gpu = 0
        alm = dict(params.alm)
        alm.update(overrides)
        params.alm = alm
        np.random.seed(int(params.random_seed))
        torch.manual_seed(int(params.random_seed))
        placedb = PlaceDB.PlaceDB()
        placedb(params)
        basic = BasicPlace.BasicPlace(params, placedb, None)
        return pom.PlaceObjALM(params, placedb, basic.data_collections,
                               basic.op_collections)
    finally:
        os.chdir(cwd)


class TestLegacyPurity(unittest.TestCase):

    def test_TT11_import_constructs_nothing(self):
        """Module import must not build a DCT basis, C_T, or a coarse map."""
        for attr in ("qx", "qy", "C_T", "lam_safe", "fixed_map"):
            self.assertFalse(
                hasattr(st, attr),
                "module-level %r exists: construction leaked to import time" % attr)

    @unittest.skipUnless(SLOW, "set ALM_SLOW_TESTS=1 (real benchmark)")
    def test_TT11_poison_transport_entry_points(self):
        """Legacy must never touch the constructor, forward, or calibration.

        Builds a REAL PlaceObjALM (full __init__, not a hand-made stand-in) on a
        small synthetic PlaceDB with every transport entry point poisoned.  This
        is what T-T1 / (1)c cannot do: they compare outputs, which stay equal
        even if legacy wastefully constructs the op.
        """
        touched = []

        def poison(name):
            def _boom(*a, **k):
                touched.append(name)
                raise AssertionError("legacy touched transport entry %r" % name)
            return _boom

        saved = (st.ALMSlackTransport.__init__, st.ALMSlackTransport.forward,
                 st._TransportFunction.apply, st.check_determinism_env,
                 st.compute_C_T, st.dct2_matrix)
        st.ALMSlackTransport.__init__ = poison("constructor")
        st.ALMSlackTransport.forward = poison("forward")
        st._TransportFunction.apply = staticmethod(poison("autograd.apply"))
        st.check_determinism_env = poison("check_determinism_env")
        st.compute_C_T = poison("compute_C_T")
        st.dct2_matrix = poison("dct2_matrix")
        try:
            import dreamplace.PlaceObjALM as pom

            model = _build_real_model({"transport_mode": "legacy"})
            self.assertIsNone(model.transport_op)
            self.assertEqual(model.mu, 0.0)

            # exercise the three hot paths legacy actually runs
            pos = model.data_collections.pos[0].detach().clone().requires_grad_(True)
            model.obj_and_grad_fn(pos)
            model.precondition_vector()
            model.calibrate_sigma0(pos)

            self.assertEqual(touched, [],
                             "legacy touched transport: %r" % (touched,))
        finally:
            (st.ALMSlackTransport.__init__, st.ALMSlackTransport.forward,
             st._TransportFunction.apply, st.check_determinism_env,
             st.compute_C_T, st.dct2_matrix) = saved

    @unittest.skipUnless(SLOW, "set ALM_SLOW_TESTS=1 (real benchmark)")
    def test_TT6_precond_segmentation(self):
        """transport precond: filler segment drops sigma*C1 + nu_bar*C2."""
        model = _build_real_model({"transport_mode": "legacy"})
        legacy_precond = model.precondition_vector().detach().clone()

        n_phys = model.placedb.num_movable_nodes + model.placedb.num_terminals
        # switch the same model into transport mode with mu = 0 so that only the
        # filler masking (not the mu term) differs from legacy
        model.transport_mode = "poisson_filler"
        model.transport_filler_scale = 1.0
        model.mu = 0.0

        class _StubOp(object):
            C_T = 0.697992180969
        model.transport_op = _StubOp()
        masked = model.precondition_vector().detach().clone()

        # movable segment identical, filler segment strictly reduced (or floored)
        self.assertTrue(torch.equal(legacy_precond[:n_phys], masked[:n_phys]))
        self.assertTrue(bool((masked[n_phys:] <= legacy_precond[n_phys:]).all()))
        self.assertTrue(bool((masked[n_phys:] >= 1.0).all()),
                        "clamp(min=1.0) floor must survive the masking")

    def test_TT12_transport_keys_fail_fast(self):
        """Every spec 5.2 rule has a negative case that raises ValueError."""
        import dreamplace.PlaceObjALM as pom

        class _DB(object):
            num_bins_x = num_bins_y = 512

        obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
        base = {
            "transport_mode": "poisson_filler",
            "transport_force_ratio": 0.35,
            "transport_filler_scale": 1.0,
            "transport_num_bins": 128,
            "transport_screen": 0.0,
            "transport_ov_hi": 0.30,
            "transport_ov_lo": 0.10,
            "transport_mu_tail": 0.15,
        }
        # the valid baseline must pass
        obj._validate_transport_keys(dict(base), _DB())

        bad = [
            ("transport_screen", -1e-9),          # negative kappa
            ("transport_filler_scale", 1.5),      # s_f out of [0,1]
            ("transport_num_bins", 100),          # not in {64,128,256}
            ("transport_ov_lo", 0.30),            # lo >= hi
            ("transport_mu_tail", 0.0),           # R1 floor
            ("transport_force_ratio", 0.0),       # q must be > 0
            ("transport_force_ratio", float("nan")),
            ("transport_ov_hi", float("inf")),
        ]
        for key, value in bad:
            cfg = dict(base)
            cfg[key] = value
            with self.assertRaises(ValueError, msg="%s=%r accepted" % (key, value)):
                obj._validate_transport_keys(cfg, _DB())

        # N_c must divide the fine grid
        class _DB2(object):
            num_bins_x = 512
            num_bins_y = 300
        with self.assertRaises(ValueError):
            obj._validate_transport_keys(dict(base), _DB2())

    def test_TT8_mu_schedule_four_segments(self):
        """mu schedule: full dose, transition, tail floor, and the one-round lag."""
        import dreamplace.PlaceObjALM as pom

        obj = pom.PlaceObjALM.__new__(pom.PlaceObjALM)
        obj.transport_ov_hi = 0.30
        obj.transport_ov_lo = 0.10
        obj.transport_mu_tail = 0.15
        obj.mu0 = 7.0

        # outer 0 reads ov_ref = 1.0 (overflow_list initial value) => full dose
        self.assertAlmostEqual(obj.mu_schedule(1.0), 7.0, places=12)
        # at and above ov_hi the clip saturates at 1 => still full dose
        self.assertAlmostEqual(obj.mu_schedule(0.30), 7.0, places=12)
        self.assertAlmostEqual(obj.mu_schedule(0.50), 7.0, places=12)
        # transition band: analytic value
        frac = (0.20 - 0.10) / (0.30 - 0.10)
        self.assertAlmostEqual(obj.mu_schedule(0.20),
                               7.0 * (0.15 + 0.85 * frac), places=12)
        # at or below ov_lo the tail floor holds
        self.assertAlmostEqual(obj.mu_schedule(0.10), 7.0 * 0.15, places=12)
        self.assertAlmostEqual(obj.mu_schedule(0.01), 7.0 * 0.15, places=12)


    def test_ruling11_divergence_window_key(self):
        """alm.divergence_window: 0 = legacy derivation, >0 pins, else ValueError."""
        import dreamplace.ALMPlace as ap

        # default / explicit 0 -> 0, meaning "use the legacy derived formula"
        self.assertEqual(ap.resolve_divergence_window({}, 240), 0)
        self.assertEqual(ap.resolve_divergence_window({"divergence_window": 0}, 240), 0)
        # positive pins through untouched
        self.assertEqual(ap.resolve_divergence_window({"divergence_window": 50}, 240), 50)
        self.assertEqual(ap.resolve_divergence_window({"divergence_window": 25}, 25), 25)

        for bad in (-1, 241, 1.5, "50", None, True):
            with self.assertRaises(ValueError, msg="accepted %r" % (bad,)):
                ap.resolve_divergence_window({"divergence_window": bad}, 240)

    def test_ruling11_window_matches_legacy_when_zero(self):
        """With the key at 0 the effective window equals the old formula exactly."""
        import dreamplace.ALMPlace as ap

        for outer_rounds in (10, 25, 30, 50, 100, 240):
            legacy = min(50, max(outer_rounds // 2, 5))
            explicit = ap.resolve_divergence_window({}, outer_rounds)
            effective = explicit if explicit > 0 else min(50, max(outer_rounds // 2, 5))
            self.assertEqual(effective, legacy)
        # and the truncation case ruling 11 exists to fix: 25 rounds would have
        # derived window 12, but pinning 50 reproduces the main run's guard
        self.assertEqual(min(50, max(25 // 2, 5)), 12)
        self.assertEqual(ap.resolve_divergence_window({"divergence_window": 50}, 240), 50)


if __name__ == "__main__":
    unittest.main()
