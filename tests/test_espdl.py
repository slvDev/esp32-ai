"""src/espdl.py: the cache rule that splits big 3x3 convolutions, and ESP-DL's rounding.

  uv run python -m unittest tests.test_espdl
"""

import unittest

import torch
import torch.nn as nn

import espdl as E


class Conv3(unittest.TestCase):
    def test_splits_only_layers_too_big_for_the_cache(self):
        small = E.conv3(48, 48)                   # 48 * 48 * 9 = 20.7 KB: fits
        big = E.conv3(96, 96)                     # 83 KB: split
        plain = E.conv3(96, 96, sep=False)
        self.assertIsInstance(small, E.Conv)
        self.assertEqual(small.groups, 1)
        self.assertEqual(plain.kernel_size, (3, 3))
        dw, pw = big
        self.assertEqual((dw.groups, dw.kernel_size), (96, (3, 3)))
        self.assertEqual((pw.kernel_size, pw.out_channels), ((1, 1), 96))
        self.assertLessEqual(dw.weight.numel() + pw.weight.numel(), E.CACHE_WEIGHTS)
        self.assertEqual(E.big_convs(big), [])
        self.assertEqual(E.big_convs(nn.Sequential(plain)), [("0", 96 * 96 * 9)])

    def test_macs_counts_depthwise_and_pointwise(self):
        net = nn.Sequential(E.Conv(16, 16, 3, padding=1, groups=16), E.Conv(16, 32, 1))
        self.assertEqual(E.macs(net, [1, 16, 8, 8]), 8 * 8 * 16 * 9 + 8 * 8 * 32 * 16)


class Rounding(unittest.TestCase):
    def tearDown(self):
        E.set_qat(False, False)

    def test_fake_quant_is_int8_with_a_power_of_two_scale(self):
        torch.manual_seed(0)
        w = torch.randn(32, 16, 3, 3)
        q = E.fake_quant(w)
        scale = 2.0 ** torch.ceil(torch.log2(w.abs().max() / 127))
        codes = q / scale
        self.assertTrue(torch.equal(codes, codes.round()))
        self.assertGreaterEqual(codes.min().item(), -128)
        self.assertLessEqual(codes.max().item(), 127)
        self.assertLessEqual((q - w).abs().max().item(), scale.item() / 2 + 1e-6)

    def test_fake_quant_passes_the_gradient_straight_through(self):
        w = torch.randn(8, 8, requires_grad=True)
        E.fake_quant(w).sum().backward()
        self.assertTrue(torch.equal(w.grad, torch.ones_like(w)))

    def test_conv_matches_conv2d_until_qat_is_on(self):
        torch.manual_seed(0)
        c = E.Conv(4, 8, 3, padding=1)
        ref = nn.Conv2d(4, 8, 3, padding=1)
        ref.load_state_dict(c.state_dict())
        x = torch.randn(2, 4, 16, 16)
        E.set_qat(False, False)
        self.assertTrue(torch.equal(c(x), ref(x)))
        E.set_qat(True, False)
        self.assertFalse(torch.equal(c(x), ref(x)))


if __name__ == "__main__":
    unittest.main()
