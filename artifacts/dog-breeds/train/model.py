"""The two conv nets and the wrappers that export class activation maps."""
import torch
from torch import nn
from torchvision import models


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ScratchCNN(nn.Module):
    """Five conv blocks (32..512 channels), global average pooling, dropout, linear head."""

    def __init__(self, num_classes=120):
        super().__init__()
        widths = [3, 32, 64, 128, 256, 512]
        self.blocks = [_block(widths[i], widths[i + 1]) for i in range(5)]
        self.features = nn.Sequential(*self.blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.head = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.head(self.dropout(x))


def build_finetuned(num_classes=120, pretrained=True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    net = models.efficientnet_b0(weights=weights)
    net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, num_classes))
    return net


def _linear(net):
    return net.head if hasattr(net, "head") else net.classifier[1]


def _cams(linear, fmap):
    # CAM identity: logits = mean of cams over space + bias.
    cams = torch.einsum("kc,nchw->nkhw", linear.weight, fmap)
    return cams.mean((2, 3)) + linear.bias, cams


class CamExport(nn.Module):
    """Eval-mode wrapper returning (logits, cams) from one set of weights."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return _cams(_linear(self.net), self.net.features(x))


class ScratchExport(nn.Module):
    """Like CamExport for ScratchCNN, plus the first 8 channels of each block output."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        taps = []
        for block in self.net.blocks:
            x = block(x)
            taps.append(x[:, :8])
        logits, cams = _cams(self.net.head, x)
        return (logits, cams, *taps)
