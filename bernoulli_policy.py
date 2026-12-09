from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rl import overlap_score

__all__ = ["bernoulli_evidence_rl"]


def _bernoulli_logp(cue_logits: torch.Tensor, z: torch.Tensor,
                    valid: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(cue_logits, z, reduction="none")
    return -(bce * valid).sum(dim=-1)


def bernoulli_evidence_rl(
    cue_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    cue_targets: torch.Tensor,
    input_ids: torch.Tensor,
    relevant: torch.Tensor | None,
    *,
    group_size: int = 16,
    metric: str = "rougel",
    eps: float = 1e-6,
) -> dict:
    B, Nq, L = cue_logits.shape
    device = cue_logits.device
    valid = valid_mask.to(cue_logits.dtype).unsqueeze(1).expand(B, Nq, L)
    prob = torch.sigmoid(cue_logits)

    if relevant is not None:
        gate = (relevant.to(device) > 0.5).to(cue_logits.dtype)
        gate = gate.unsqueeze(1).expand(B, Nq).contiguous()
    else:
        gate = torch.ones(B, Nq, device=device, dtype=cue_logits.dtype)

    ids_cpu = input_ids.detach().to("cpu").tolist()
    valid_cpu = (valid_mask.detach().to("cpu") > 0.5).tolist()
    tgt_cpu = (cue_targets.detach().to("cpu") > 0.5)
    gate_cpu = (gate.detach().to("cpu") > 0.5).tolist()

    gold = [[[ids_cpu[b][t] for t in range(L)
              if valid_cpu[b][t] and bool(tgt_cpu[b, q, t])]
             for q in range(Nq)] for b in range(B)]

    rewards = []
    logps = []
    for _g in range(group_size):
        z = (torch.bernoulli(prob) * valid).detach()
        z_cpu = (z.to("cpu") > 0.5)
        r = torch.zeros(B, Nq)
        for b in range(B):
            for q in range(Nq):
                if not gate_cpu[b][q]:
                    continue
                sel = [ids_cpu[b][t] for t in range(L)
                       if bool(z_cpu[b, q, t])]
                r[b, q] = overlap_score(sel, gold[b][q], metric)
        rewards.append(r.to(device))
        logps.append(_bernoulli_logp(cue_logits, z, valid))
    R = torch.stack(rewards, dim=0)
    LP = torch.stack(logps, dim=0)

    mean = R.mean(dim=0, keepdim=True)
    std = R.std(dim=0, unbiased=False, keepdim=True)
    adv = ((R - mean) / (std + eps)).detach()

    per_state = (-adv * LP).mean(dim=0)
    denom = gate.sum().clamp_min(1.0)
    policy_loss = (per_state * gate).sum() / denom

    n_used = int((gate > 0).sum().item())
    reward_mean = (float((R.mean(dim=0) * gate).sum().item()) / max(1, n_used))
    return {"policy_loss": policy_loss,
            "reward_mean": reward_mean,
            "n_used": n_used}
