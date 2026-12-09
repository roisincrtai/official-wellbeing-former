from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from rl import overlap_score

__all__ = ["grpo_cue_alignment", "explanation_score_only"]


def _valid_positions(mask_row: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(mask_row > 0.5, as_tuple=False).flatten()


def _plackett_luce_logp(p_sel: torch.Tensor, eps: float) -> torch.Tensor:
    prev = torch.cumsum(p_sel, dim=0) - p_sel
    denom = (1.0 - prev).clamp_min(eps)
    return (torch.log(p_sel + eps) - torch.log(denom)).sum()


def grpo_cue_alignment(
    attention_layers,
    cue_targets: torch.Tensor,
    attention_mask: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    group_size: int = 8,
    metric: str = "rougel",
    eps: float = 1e-6,
) -> dict:
    L = len(attention_layers)
    if L == 0:
        return {"policy_loss": None, "reward_mean": float("nan"),
                "explain_layers": [], "n_used": 0}
    ids_cpu = input_ids.detach().to("cpu")
    Nq = attention_layers[0].shape[1]
    per_layer_loss:  list[list[torch.Tensor]] = [[] for _ in range(L)]
    per_layer_expl:  list[list[float]] = [[] for _ in range(L)]
    rewards_all: list[float] = []

    for b in range(attention_layers[0].shape[0]):
        valid = _valid_positions(attention_mask[b])
        if valid.numel() == 0:
            continue
        ids_valid = [int(ids_cpu[b, pp]) for pp in valid.tolist()]
        for i in range(Nq):
            gt = cue_targets[b, i].index_select(0, valid)
            if float(gt.sum()) == 0:
                continue
            gt_ids = [ids_valid[j] for j in range(len(ids_valid))
                      if float(gt[j]) > 0.5]
            k = max(1, min(len(gt_ids), int(valid.numel())))
            for l in range(L):
                att = attention_layers[l][b, i].index_select(0, valid).clamp_min(0)
                p = att / (att.sum() + eps)
                g_logps, g_rewards = [], []
                for _ in range(group_size):
                    sel = torch.multinomial(p.detach(), k, replacement=False)
                    g_logps.append(_plackett_luce_logp(p.index_select(0, sel), eps))
                    sel_ids = [ids_valid[j] for j in sorted(sel.tolist())]
                    g_rewards.append(overlap_score(sel_ids, gt_ids, metric))
                logp_stack = torch.stack(g_logps)
                r = torch.tensor(g_rewards, dtype=torch.float,
                                 device=logp_stack.device)
                adv = (r - r.mean()) / (r.std(unbiased=False) + eps)
                per_layer_loss[l].append(-(adv.detach() * logp_stack).mean())
                rewards_all.append(sum(g_rewards) / len(g_rewards))
                topk = torch.topk(p.detach(), k).indices
                det_ids = [ids_valid[j] for j in sorted(topk.tolist())]
                per_layer_expl[l].append(overlap_score(det_ids, gt_ids, metric))

    if not rewards_all:
        return {"policy_loss": attention_layers[0].sum() * 0.0,
                "reward_mean": float("nan"),
                "explain_layers": [float("nan")] * L, "n_used": 0}

    layer_terms = [torch.stack(v).mean() for v in per_layer_loss if v]
    policy_loss = (torch.stack(layer_terms).sum() / L
                   if layer_terms else attention_layers[0].sum() * 0.0)
    explain_layers = [
        (sum(v) / len(v)) if v else float("nan") for v in per_layer_expl
    ]
    return {
        "policy_loss":   policy_loss,
        "reward_mean":   sum(rewards_all) / len(rewards_all),
        "explain_layers": explain_layers,
        "n_used":        len(per_layer_loss[0]),
    }


def explanation_score_only(
    policy_weight: torch.Tensor,
    cue_targets: torch.Tensor,
    attention_mask: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    metric: str = "rougel",
    eps: float = 1e-6,
) -> dict:
    B, Nq, T = policy_weight.shape
    ids_cpu = input_ids.detach().to("cpu")
    per_ind: list[list[float]] = [[] for _ in range(Nq)]
    for b in range(B):
        valid = _valid_positions(attention_mask[b])
        if valid.numel() == 0:
            continue
        for i in range(Nq):
            gt_pos = torch.nonzero(
                (cue_targets[b, i] > 0.5) & (attention_mask[b] > 0.5),
                as_tuple=False).flatten()
            if gt_pos.numel() == 0:
                continue
            gt_ids = [int(ids_cpu[b, p]) for p in gt_pos.tolist()]
            w_valid = policy_weight[b, i].index_select(0, valid).clamp_min(0)
            denom = w_valid.sum()
            if float(denom.detach()) <= eps:
                continue
            prob = (w_valid / (denom + eps)).detach()
            V = int(valid.numel())
            k = max(1, min(len(gt_ids), V))
            top_local = torch.topk(prob, k).indices
            top_pos = valid.index_select(0, top_local)
            top_ids = [int(ids_cpu[b, p]) for p in sorted(top_pos.tolist())]
            per_ind[i].append(overlap_score(top_ids, gt_ids, metric))
    ind_means = [(sum(v) / len(v)) if v else float("nan") for v in per_ind]
    flat = [x for v in per_ind for x in v]
    return {
        "per_indicator": ind_means,
        "mean": (sum(flat) / len(flat)) if flat else float("nan"),
    }
