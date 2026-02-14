from __future__ import annotations

import unittest


class TestPytorchNrlmsise00(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
            import pytorch_nrlmsise00 as m
        except Exception as e:
            self.skipTest(f"Skipping because runtime deps are missing: {e}")
        self.m = m

    def test_default_switches(self):
        sw = self.m.default_switches()
        self.assertEqual(tuple(sw.shape), (24,))
        self.assertEqual(int(sw[0].item()), 0)
        for i in range(1, 24):
            self.assertEqual(int(sw[i].item()), 1)

    def test_single_case_shapes_and_finite(self):
        import torch

        out = self.m.gtd7_torch(
            doy=torch.tensor([172]),
            sec=torch.tensor([29000.0]),
            alt_km=torch.tensor([400.0]),
            g_lat=torch.tensor([60.0]),
            g_long=torch.tensor([-70.0]),
            lst=torch.tensor([16.0]),
            f107a=torch.tensor([150.0]),
            f107=torch.tensor([150.0]),
            ap=torch.tensor([4.0]),
            switches=self.m.default_switches(),
        )
        self.assertEqual(tuple(out["densities"].shape), (1, 9))
        self.assertEqual(tuple(out["temperatures"].shape), (1, 2))
        self.assertTrue(torch.isfinite(out["densities"]).all().item())
        self.assertTrue(torch.isfinite(out["temperatures"]).all().item())

    def test_batch_broadcast(self):
        import torch

        out = self.m.gtd7_torch(
            doy=torch.tensor([172, 81]),
            sec=29000.0,
            alt_km=torch.tensor([400.0, 100.0]),
            g_lat=60.0,
            g_long=-70.0,
            lst=16.0,
            f107a=150.0,
            f107=150.0,
            ap=4.0,
            switches=self.m.default_switches(),
        )
        self.assertEqual(tuple(out["densities"].shape), (2, 9))
        self.assertEqual(tuple(out["temperatures"].shape), (2, 2))


if __name__ == "__main__":
    unittest.main()
