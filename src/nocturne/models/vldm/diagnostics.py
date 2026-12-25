"""Diagnostics for evaluating inferred drive versus autonomous vector field dynamics."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field
import torch

from nocturne.models.vldm.model import VariationalLatentDynamicsModel
from nocturne.models.vldm.component_support import component_support


class DynamicsDriveAudit(BaseModel):
    """Audit report quantifying the balance between autonomous flow and inferred external drive."""

    model_config = ConfigDict(frozen=True)

    autonomous_flow_norm: float = Field(..., ge=0.0, description="Mean L2 norm of autonomous velocity f(z)")
    inferred_drive_norm: float = Field(..., ge=0.0, description="Mean L2 norm of projected drive B * u")
    autonomous_ratio: float = Field(
        ..., ge=0.0, le=1.0, description="Ratio of autonomous flow to total velocity: ||f|| / (||f|| + ||Bu||)"
    )
    is_drive_dominated: bool = Field(
        ..., description="True if inferred drive dominates (>75% of total velocity), indicating failure to learn autonomous flow"
    )
    diagnostic_message: str = Field(..., description="Human-readable assessment of amplitude and directional evidence")
    component_rank: Optional[int] = Field(default=None, ge=0, le=2,
        description="Effective rank of the two normalized component directions, not causal identifiability")
    component_relative_min_singular: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    net_velocity_fraction: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class DynamicsAuditor:
    """Report amplitude dominance and directional support, not causal identifiability."""

    @staticmethod
    def audit_model(
        model: VariationalLatentDynamicsModel,
        test_counts: torch.Tensor,
        observed_mask: Optional[torch.Tensor] = None,
    ) -> DynamicsDriveAudit:
        """Audit the balance between autonomous flow and external drive across test trials."""
        model.eval()
        with torch.no_grad():
            B, T, N = test_counts.shape
            mu_0, log_var_0 = model.encoder(test_counts, mask=observed_mask)
            drive_u, _ = model.drive_net(test_counts, mask=observed_mask)
            drive_proj = model.drive_net.project_to_latent_velocity(drive_u)  # [B, T, D] or None

            latents = model.rollout_latents(mu_0, num_time_bins=T, inferred_drive=drive_u)

            # Evaluate autonomous velocity field f_theta(z)
            auto_vel = model.transitions.net(latents)  # [B, T, D]
            auto_norm = float(torch.norm(auto_vel, dim=-1).mean().item())

            if drive_proj is not None:
                drive_norm = float(torch.norm(drive_proj, dim=-1).mean().item())
            else:
                drive_norm = 0.0

            total_norm = auto_norm + drive_norm
            ratio = auto_norm / total_norm if total_norm > 0 else 0.0
            support = None
            if drive_proj is not None:
                support = component_support(auto_vel.detach().cpu().numpy(),
                                            drive_proj.detach().cpu().numpy())
            is_dominated = ratio < 0.25 and drive_norm > 0.1

            if not model.config.use_inferred_drive:
                msg = "Strictly autonomous dynamics mode enforced (inferred drive disabled)."
            elif total_norm == 0:
                msg = "Both measured components are zero; amplitude ratio is unsupported."
            elif support is not None and support.rank < 2:
                msg = ("Component directions are linearly dependent at the declared tolerance; "
                       f"amplitude split ({ratio*100:.1f}% autonomous) alone cannot identify contributions.")
            elif is_dominated:
                msg = "WARNING: Inferred drive amplitude dominates. This alone does not prove causal decomposition."
            else:
                msg = f"Autonomous amplitude share {ratio*100:.1f}%; this is not causal identification."

            return DynamicsDriveAudit(
                autonomous_flow_norm=auto_norm,
                inferred_drive_norm=drive_norm,
                autonomous_ratio=ratio,
                is_drive_dominated=is_dominated,
                diagnostic_message=msg,
                component_rank=support.rank if support is not None else None,
                component_relative_min_singular=support.relative_min_singular if support is not None else None,
                net_velocity_fraction=support.net_velocity_fraction if support is not None else None,
            )
