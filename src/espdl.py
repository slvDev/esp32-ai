"""Building blocks for convolutional networks that run on the ESP32-S3 through Espressif's
ESP-DL, from esp32-diffusion (https://github.com/justinmclean/esp32-diffusion).

ESP-DL stores weights and activations as int8 with one power-of-two scale per tensor. Conv
here can train with both rounded that way (quantisation-aware training), and conv3 keeps
each 3x3 layer's weights small enough for the chip's 32 KB data cache. export_espdl turns
a trained network into the .espdl file ESP-DL loads, through ESP-PPQ.

    from espdl import Conv, conv3, set_qat, export_espdl

    net = MyNet()               # built from Conv and conv3
    ...train...
    set_qat(weights=True)       # the last few hundred steps: train on rounded weights
    ...train...
    export_espdl(net, "model.espdl", calib, [1, 4, 64, 32])

Use only layers ESP-DL runs: Conv, Swish (F.silu), Add, Concat and nearest Resize all work.
"""

import torch
import torch.nn as nn


def fake_quant(w):
    """Round weights as ESP-DL stores them: int8, one power-of-two scale per tensor. The
    gradient passes straight through, so training can learn weights that round well."""
    scale = 2.0 ** torch.ceil(torch.log2(w.detach().abs().max().clamp(min=1e-8) / 127))
    q = (w / scale).round().clamp(-128, 127) * scale
    return w + (q - w).detach()


class ActQ(nn.Module):
    """Rounds activations to 8 bits as ESP-DL does (one power-of-two scale per tensor) when
    on = True. Put one after each layer whose output the device stores: each Conv has its
    own, so add them after a Swish, an Add or a Concat. The range is a running average of
    the largest value seen in training; it is not saved, since ESP-PPQ sets the device's
    ranges itself when it quantises."""
    on = False

    def __init__(self):
        super().__init__()
        self.register_buffer("amax", torch.zeros(()), persistent=False)

    def forward(self, x):
        if not self.on:
            return x
        if self.training:
            m = x.detach().abs().max()
            self.amax.copy_(m if self.amax == 0 else 0.99 * self.amax + 0.01 * m)
        scale = 2.0 ** torch.ceil(torch.log2(self.amax.clamp(min=1e-8) / 127))
        q = (x / scale).round().clamp(-128, 127) * scale
        return x + (q - x).detach()


class Conv(nn.Conv2d):
    """A Conv2d that can train with its weights rounded to 8 bits (qat = True), and its
    output too (ActQ.on = True). Same arguments and saved weights as nn.Conv2d."""
    qat = False

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.aq = ActQ()

    def forward(self, x):
        return self.aq(self._conv_forward(x, fake_quant(self.weight) if self.qat else self.weight, self.bias))


def set_qat(weights=True, acts=False):
    """From now on, every Conv trains on its weights rounded to 8 bits, and with acts, every
    Conv and ActQ on its outputs rounded too. Applies to all networks in the process."""
    Conv.qat = weights
    ActQ.on = acts


# ESP-DL reads weights from PSRAM through the ESP32-S3's 32 KB data cache. A convolution
# reuses its weights at every pixel, so a layer whose weights do not fit is fetched from
# PSRAM again and again: in esp32-diffusion five such layers ran at 30 M multiply-adds a
# second against 300 to 1,000 M for the rest, and took 85% of the time. 24 KB leaves room
# in the cache for the feature maps.
CACHE_WEIGHTS = 24 * 1024   # bytes of int8 weights a 3x3 layer may have and still run fast


def conv3(cin, cout, sep=True, cache_bytes=CACHE_WEIGHTS):
    """A 3x3 conv. With sep, one whose weights would not fit the ESP32-S3's data cache is
    split depthwise then pointwise, as in MobileNet: a 3x3 per channel, then a 1x1 that
    mixes the channels. A 96 to 96 channel layer goes from 83 KB of weights to 10 KB, and a
    ninth of the arithmetic."""
    if not sep or cin * cout * 9 <= cache_bytes:
        return Conv(cin, cout, 3, padding=1)
    return nn.Sequential(Conv(cin, cin, 3, padding=1, groups=cin), Conv(cin, cout, 1))


def macs(model, input_shape):
    """Multiply-adds of the network's convolutions for one input of input_shape (with the
    batch dimension, such as [1, 4, 64, 32])."""
    total = 0

    def hook(m, i, o):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]

    hs = [m.register_forward_hook(hook) for m in model.modules()]
    with torch.no_grad():
        model(torch.randn(*input_shape))
    for h in hs:
        h.remove()
    return total


def big_convs(model, cache_bytes=CACHE_WEIGHTS):
    """The convolutions whose int8 weights would not fit the data cache: the ones to split."""
    return [(n, m.weight.numel()) for n, m in model.named_modules()
            if isinstance(m, nn.Conv2d) and m.weight.numel() > cache_bytes]


def export_espdl(model, path, calib, input_shape, quant="w8a8", bias_correct=False,
                 equalization=False, lsq=False):
    """Quantise a trained network with ESP-PPQ and write the .espdl file ESP-DL loads.

    calib: inputs the network really sees on the device, each without the batch
    dimension; ESP-PPQ sets each activation's range from them. quant: "w8a8", or "w8a16"
    for 16-bit activations. The three passes are ESP-PPQ's bias correction, layer
    equalisation and learnt step sizes. Returns a function that runs ESP-PPQ's simulation
    of the device's integer arithmetic, to compare with the float network.
    Needs the espdl extra: uv sync --extra espdl
    """
    from esp_ppq.api import espdl_quantize_torch
    from esp_ppq.api.setting import QuantizationSettingFactory
    from esp_ppq.executor import TorchExecutor
    from torch.utils.data import DataLoader

    setting = QuantizationSettingFactory.espdl_setting()
    setting.bias_correct = bias_correct
    setting.equalization = equalization
    setting.lsq_optimization = lsq
    model.eval()
    graph = espdl_quantize_torch(
        model=model, espdl_export_file=path, setting=setting,
        calib_dataloader=DataLoader(calib, batch_size=1), calib_steps=len(calib),
        input_shape=list(input_shape), target="esp32s3", quant_type=quant, device="cpu",
        error_report=False, verbose=0)
    ex = TorchExecutor(graph, device="cpu")
    return lambda x: ex.forward(x)[0]
