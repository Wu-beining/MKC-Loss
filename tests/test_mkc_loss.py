import torch

from mkc_loss import MKCLoss2D, MKCLoss3D


def test_mkc_2d_forward_and_backward():
    logits = torch.randn(2, 2, 24, 24, requires_grad=True)
    target = torch.zeros(2, 24, 24, dtype=torch.long)
    target[:, 10:14, 4:20] = 1

    loss, stats = MKCLoss2D(num_classes=2, gamma=0.05, beta=0.02)(logits, target)
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert set(stats) == {
        "loss_dice",
        "loss_ce",
        "loss_sacmc",
        "loss_otgc",
        "loss_total",
    }


def test_mkc_3d_forward_and_backward():
    logits = torch.randn(1, 2, 6, 12, 12, requires_grad=True)
    target = torch.zeros(1, 6, 12, 12, dtype=torch.long)
    target[:, 1:5, 6, 6] = 1

    loss = MKCLoss3D(num_classes=2, gamma=0.05, beta=0.02)(
        logits, target, return_stats=False
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
