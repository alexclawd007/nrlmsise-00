from __future__ import annotations

import unittest


class TestNrlmsise00TorchFull(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
            import pytorch_nrlmsise00 as ref
            import nrlmsise00_torch_full as full
        except Exception as e:
            self.skipTest(f"Skipping because runtime deps are missing: {e}")
        self.ref = ref
        self.full = full

    def _case(self):
        import torch

        return dict(
            doy=torch.tensor([172, 81, 1], dtype=torch.int64),
            sec=torch.tensor([29000.0, 10000.0, 50000.0]),
            alt_km=torch.tensor([400.0, 250.0, 120.0]),
            g_lat=torch.tensor([60.0, -20.0, 10.0]),
            g_long=torch.tensor([-70.0, 45.0, 130.0]),
            lst=torch.tensor([16.0, 4.0, 20.0]),
            f107a=torch.tensor([150.0, 120.0, 170.0]),
            f107=torch.tensor([150.0, 110.0, 180.0]),
            ap=torch.tensor([4.0, 15.0, 30.0]),
            switches=self.full.default_switches(),
        )

    def test_data_constants_loaded(self):
        self.assertEqual(tuple(self.full.pt.shape), (150,))
        self.assertEqual(tuple(self.full.pd.shape), (9, 150))
        self.assertEqual(tuple(self.full.ps.shape), (150,))

    def test_gtd7_matches_reference(self):
        import torch

        case = self._case()
        ref = self.ref.gtd7_torch(**case)
        got = self.full.gtd7_torch(**case)

        self.assertTrue(torch.allclose(got["densities"], ref["densities"], rtol=1e-12, atol=0.0))
        self.assertTrue(torch.allclose(got["temperatures"], ref["temperatures"], rtol=1e-12, atol=0.0))

    def test_gtd7d_matches_reference(self):
        import torch

        case = self._case()
        ref = self.ref.gtd7_torch(**case, use_gtd7d=True)
        got = self.full.gtd7_torch(**case, use_gtd7d=True)

        self.assertTrue(torch.allclose(got["densities"], ref["densities"], rtol=1e-12, atol=0.0))
        self.assertTrue(torch.allclose(got["temperatures"], ref["temperatures"], rtol=1e-12, atol=0.0))

    def test_c_header_style_api(self):
        inp = self.full.NrlmsiseInput(
            doy=172,
            sec=29000.0,
            alt=400.0,
            g_lat=60.0,
            g_long=-70.0,
            lst=16.0,
            f107A=150.0,
            f107=150.0,
            ap=4.0,
        )
        flags = self.full.NrlmsiseFlags()
        out = self.full.gtd7(inp, flags)
        self.assertEqual(tuple(out.d.shape), (9,))
        self.assertEqual(tuple(out.t.shape), (2,))


if __name__ == "__main__":
    unittest.main()
