"""Independent component direction evidence and actual audit integration."""
from types import SimpleNamespace

import numpy as np
import torch

from nocturne.models.vldm.component_support import component_support
from nocturne.models.vldm.diagnostics import DynamicsAuditor


def test_component_rank_and_cancellation_different_from_amplitude():
    a = np.array([1., 0., 0.])
    same, opposing = component_support(a, a), component_support(a, -a)
    assert same.rank == opposing.rank == 1
    assert same.relative_min_singular < 1e-12
    assert same.net_velocity_fraction == 1.0
    assert opposing.net_velocity_fraction == 0.0
    orthogonal = component_support(a, np.array([0., 1e-12, 0.]))
    assert orthogonal.rank == 2
    assert abs(orthogonal.relative_min_singular - 1.0) < 1e-12
    near = component_support(a, np.array([1., 1e-8, 0.]))
    assert near.rank == 1
    zero = component_support(np.zeros(3), np.zeros(3))
    assert zero.rank == 0 and zero.net_velocity_fraction is None
    assert component_support(a, np.zeros(3)).rank == 1
    for first, second in (([1, 2], [1]), ([float("nan")], [0])):
        try:
            component_support(first, second)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid aligned finite inputs were accepted")


def test_dynamics_audit_does_not_call_equal_opposed_components_identified():
    a = torch.tensor([[[1., 0.], [2., 0.]]])
    class Model:
        config = SimpleNamespace(use_inferred_drive=True)
        transitions = SimpleNamespace(net=lambda latents: a)
        drive_net = SimpleNamespace(project_to_latent_velocity=lambda drive: -a)
        def eval(self):
            pass
        def encoder(self, counts, mask=None):
            return torch.zeros(1,2), torch.zeros(1,2)
        def rollout_latents(self, initial, num_time_bins, inferred_drive=None):
            return torch.zeros_like(a)
    class Drive:
        def __call__(self, counts, mask=None):
            return a, None
        def project_to_latent_velocity(self, drive):
            return -a
    model = Model()
    model.drive_net = Drive()
    audit = DynamicsAuditor.audit_model(model, torch.zeros(1,2,1))
    assert audit.component_rank == 1
    assert audit.net_velocity_fraction == 0.0
    assert audit.autonomous_ratio == .5
    assert "linearly dependent" in audit.diagnostic_message
