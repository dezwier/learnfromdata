import pytest
import torch

from model import CamExport, ScratchCNN, ScratchExport, build_finetuned


def test_scratch_shapes():
    net = ScratchCNN(120).eval()
    logits, cams, *blocks = ScratchExport(net)(torch.randn(1, 3, 224, 224))
    assert logits.shape == (1, 120) and cams.shape == (1, 120, 7, 7)
    assert [tuple(b.shape) for b in blocks] == [
        (1, 8, 112, 112), (1, 8, 56, 56), (1, 8, 28, 28), (1, 8, 14, 14), (1, 8, 7, 7)]


def test_scratch_structure():
    net = ScratchCNN(120).eval()
    assert len(net.blocks) == 5
    assert net.features(torch.randn(1, 3, 224, 224)).shape == (1, 512, 7, 7)
    assert net.head.in_features == 512 and net.head.out_features == 120


@pytest.mark.parametrize("make", [lambda: ScratchCNN(120), lambda: build_finetuned(120, pretrained=False)])
def test_cam_mean_plus_bias_is_logit(make):
    net = make().eval()
    logits, cams = CamExport(net)(torch.randn(2, 3, 224, 224))
    bias = net.head.bias if hasattr(net, "head") else net.classifier[1].bias
    assert torch.allclose(cams.mean((2, 3)) + bias, logits, atol=1e-4)


def test_cam_export_matches_net_forward():
    net = ScratchCNN(120).eval()
    x = torch.randn(1, 3, 224, 224)
    assert torch.allclose(CamExport(net)(x)[0], net(x), atol=1e-4)


def test_scratch_export_blocks_match_cam_export():
    net = ScratchCNN(120).eval()
    x = torch.randn(1, 3, 224, 224)
    logits, cams, *_ = ScratchExport(net)(x)
    l2, c2 = CamExport(net)(x)
    assert torch.allclose(logits, l2, atol=1e-4) and torch.allclose(cams, c2, atol=1e-4)
