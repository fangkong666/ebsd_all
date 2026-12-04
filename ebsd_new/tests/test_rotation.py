from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ebsd_new.models.network import (
    MultiModalSRNet,
    quat_to_6d,
    rot_mat_to_quat,
    six_d_to_rotmat,
)


def assert_same_rotation(actual, expected, tolerance):
    alignment = torch.where((actual * expected).sum(dim=1, keepdim=True) < 0, -1, 1)
    torch.testing.assert_close(actual * alignment, expected, atol=tolerance, rtol=0)
    torch.testing.assert_close(
        actual.norm(dim=1), torch.ones_like(actual[:, 0]), atol=tolerance, rtol=0
    )


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
def test_exact_half_turns_preserve_relative_axis_signs(dtype, tolerance):
    axes = F.normalize(torch.tensor([
        [1, -1, 2], [-1, 2, -1], [-2, -1, 1],
        [1, -1, 0], [0, 1, -1], [1, 0, 0], [0, 0, -1],
    ], dtype=dtype), dim=-1)
    matrices = 2 * axes.unsqueeze(-1) * axes.unsqueeze(-2) - torch.eye(3, dtype=dtype)
    expected = torch.cat([torch.zeros(len(axes), 1, dtype=dtype), axes], dim=-1)
    result = rot_mat_to_quat(matrices[:, None, None])

    assert result.shape == (len(axes), 4, 1, 1)
    assert result.dtype == dtype
    assert result.device == matrices.device
    assert_same_rotation(result, expected[:, :, None, None], tolerance)


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
def test_identity_and_near_half_turns_round_trip(dtype, tolerance):
    angles = torch.tensor([0, torch.pi - 1e-3, torch.pi - 1e-7,
                           torch.pi, torch.pi + 1e-7, torch.pi + 1e-3], dtype=dtype)
    axis = F.normalize(torch.tensor([1, -1, 2], dtype=dtype), dim=0)
    quaternions = torch.cat([
        torch.cos(angles[:, None] / 2), torch.sin(angles[:, None] / 2) * axis,
    ], dim=-1)[:, :, None, None]
    matrices = six_d_to_rotmat(quat_to_6d(quaternions))
    result = rot_mat_to_quat(matrices)

    assert_same_rotation(result, quaternions, tolerance)
    assert torch.all(result[:, 0] >= 0)


@pytest.mark.parametrize("dtype,tolerance", [(torch.float32, 1e-6), (torch.float64, 1e-12)])
def test_random_batched_rotation_round_trip(dtype, tolerance):
    generator = torch.Generator().manual_seed(4729)
    quaternions = F.normalize(torch.randn(2, 4, 7, 9, generator=generator, dtype=dtype), dim=1)
    result = rot_mat_to_quat(six_d_to_rotmat(quat_to_6d(quaternions)))

    assert result.shape == quaternions.shape
    assert_same_rotation(result, quaternions, tolerance)
    assert torch.all(result[:, 0] >= 0)


def test_identity_and_half_turn_have_finite_matrix_gradients():
    axes = F.normalize(torch.tensor([[1., -1., 2.], [0., 1., 0.]], dtype=torch.float64), dim=-1)
    half_turns = 2 * axes.unsqueeze(-1) * axes.unsqueeze(-2) - torch.eye(3, dtype=torch.float64)
    matrices = torch.cat([torch.eye(3, dtype=torch.float64)[None], half_turns])
    matrices = matrices[:, None, None].requires_grad_()
    weights = torch.tensor([1., 2., 3., 4.], dtype=torch.float64)[None, :, None, None]
    (rot_mat_to_quat(matrices) * weights).sum().backward()

    assert torch.isfinite(matrices.grad).all()
    assert matrices.grad.abs().sum() > 0


def test_model_forward_backward_and_weight_loading_remain_compatible():
    config = SimpleNamespace(n_feats=8, scale_factor=2, n_resblocks=1, n_resgroups=1, reduction=2)
    torch.manual_seed(491)
    model = MultiModalSRNet(config)
    restored = MultiModalSRNet(config)
    restored.load_state_dict(model.state_dict())
    quaternions = F.normalize(torch.randn(2, 4, 4, 4), dim=1)
    phases = torch.zeros(2, 1, 8, 8)
    phases[1] = 1
    result = restored(quaternions, phases)
    expected = model(quaternions, phases)

    assert result['sr_quat'].shape == (2, 4, 8, 8)
    torch.testing.assert_close(result['sr_quat'], expected['sr_quat'])
    torch.testing.assert_close(result['sr_quat'].norm(dim=1), torch.ones(2, 8, 8), atol=1e-6, rtol=0)
    weights = torch.tensor([1., 2., 3., 4.])[None, :, None, None]
    (result['sr_quat'] * weights).mean().backward()

    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
               for parameter in restored.parameters())
