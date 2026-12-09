from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from transformers import AutoTokenizer
from scipy.stats import kendalltau

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from wellbeing_dataset import (INDICATORS, WellbeingDataset, wellbeing_collate,
                               parse_indicators)
from baselines.benchmark_metrics import (
    cue_retrieval_metrics, balanced_accuracy, macro_f1, off1_prf,
    ordinal_suite, SUITE_KEYS)
from plackett_luce_policy import explanation_score_only, grpo_cue_alignment
from helpers import (
    plot_loss, plot_acc, plot_val_acc, plot_prob,
    plot_agreement_heatmap, plot_agreement_bar, per_indicator_agreement,
    plot_query_projections, plot_activation_alignment, INDICATOR_NAMES)
from viz import (
    plot_discourse_cue_choice, plot_discourse_cues_per_construct,
    render_samples_html_rationale, plot_step_series, plot_lexicon_projection,
    plot_val_uncertainty, plot_discourse_uncertainty)

from rationale_model import (
    RationaleModel, ordinal_loss, ordinal_to_class_probs,
    inverse_frequency_threshold_weights)
from bernoulli_policy import bernoulli_evidence_rl

BACKBONES = {
    "bert": "bert-base-uncased",
    "distilbert": "distilbert-base-uncased",
    "gpt2": "gpt2",
    "gpt2-small": "gpt2",
}


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str) -> torch.device:
    spec = spec.lower()
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if spec in ("cpu", "cuda", "mps"):
        return torch.device(spec)
    raise ValueError(f"--gpu must be one of auto/cpu/mps/cuda, got {spec!r}")


def _release_cache(device: torch.device, collect: bool = False) -> None:
    if collect:
        import gc
        gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


_VAL_METRIC_SPECS = [
    ("val_acc", "acc", True), ("val_bacc", "bacc", True),
    ("val_recall", "recall", True), ("val_macro_f1", "f1", True),
    ("val_kappa", "kappa", True), ("val_kendall", "kendall", True),
    ("val_o1acc", "o1acc", True), ("val_o1bacc", "o1bacc", True),
    ("val_o1recall", "o1recall", True), ("val_o1f1", "o1f1", True),
    ("val_o1kappa", "o1kappa", True), ("val_o1kendall", "o1kendall", True),
    ("val_cue_acc", "cue_acc", True), ("val_cue_precision", "cue_prec", True),
    ("val_cue_recall", "cue_recall", True), ("val_cue_f1", "cue_f1", True),
    ("val_cue_rprec", "cue_rprec", True), ("val_cue_map", "cue_map", True),
    ("val_cue_mrr", "cue_mrr", True), ("val_cue_ndcg", "cue_ndcg", True),
    ("val_cue_overlap", "cue_overlap", True), ("val_confid_acc", "confid_acc", True),
    ("val_loss", "loss", False),
]


def _best_so_far(hist: dict) -> dict:
    accs = hist.get("val_acc", []) or []
    baccs = hist.get("val_bacc", []) or []
    n = min(len(accs), len(baccs))
    cand = [(accs[i] + baccs[i], i) for i in range(n)
            if accs[i] is not None and accs[i] == accs[i]
            and baccs[i] is not None and baccs[i] == baccs[i]]
    if not cand:
        return {}
    _, e = max(cand, key=lambda t: t[0])
    out: dict = {}
    for key, label, _higher in _VAL_METRIC_SPECS:
        vals = hist.get(key, []) or []
        if e < len(vals) and vals[e] is not None and vals[e] == vals[e]:
            out[label] = {"value": float(vals[e]), "epoch": int(e + 1)}
    return out


def _truncated_hist(hist: dict, max_epochs: int, steps_per_epoch: int) -> dict:
    if not max_epochs or max_epochs <= 0:
        return hist
    if len(hist.get("val_loss", []) or []) <= max_epochs:
        return hist
    out: dict = {}
    for k, v in hist.items():
        if k in ("regularizers", "best"):
            continue
        out[k] = v[:max_epochs] if isinstance(v, list) else v
    reg = hist.get("regularizers")
    if isinstance(reg, dict):
        max_steps = max_epochs * max(1, int(steps_per_epoch))
        out["regularizers"] = {k: (v[:max_steps] if isinstance(v, list) else v)
                               for k, v in reg.items()}
    out["best"] = _best_so_far(out)
    return out


def _rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None)}


def _restore_rng(state) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"]); np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if state.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception:
        pass


def _f(v):
    return f"{v:.3f}" if (v is not None and v == v) else " n/a "


_EPOCH_SCORE_COLS = [
    ("loss", "val_loss"),
    ("acc", "val_acc"), ("bacc", "val_bacc"), ("recall", "val_recall"),
    ("f1", "val_macro_f1"), ("kappa", "val_kappa"), ("kendall", "val_kendall"),
    ("o1acc", "val_o1acc"), ("o1bacc", "val_o1bacc"), ("o1rec", "val_o1recall"),
    ("o1f1", "val_o1f1"), ("o1kappa", "val_o1kappa"), ("o1ktau", "val_o1kendall"),
    ("relAcc", "val_confid_acc"),
]
_EPOCH_CUE_COLS = [
    ("cueF1", "val_cue_f1"), ("cuePr", "val_cue_precision"),
    ("cueRec", "val_cue_recall"), ("cueAcc", "val_cue_acc"),
]


def _print_epoch_history(hist: dict) -> None:
    n = len(hist.get("val_loss", []) or [])
    if n == 0:
        return

    def _cell(v):
        return f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "n/a"

    accs = hist.get("val_acc", []) or []
    baccs = hist.get("val_bacc", []) or []
    best_e = -1
    cand = [(accs[i] + baccs[i], i) for i in range(min(len(accs), len(baccs)))
            if accs[i] is not None and accs[i] == accs[i]
            and baccs[i] is not None and baccs[i] == baccs[i]]
    if cand:
        best_e = max(cand, key=lambda t: t[0])[1]

    def _table(title, cols):
        header = f"{'epoch':>5}" + "".join(f"{h:>9}" for h, _ in cols) + "   "
        print(title)
        print(header)
        print("-" * len(header))
        for e in range(n):
            row = f"{e + 1:>5}"
            for _, key in cols:
                vals = hist.get(key, []) or []
                row += f"{_cell(vals[e] if e < len(vals) else None):>9}"
            row += "  *" if e == best_e else "   "
            print(row)

    print("\n[val history] per-epoch validation metrics (from history; "
          "* = best epoch by exact+bacc):")
    _table("  score metrics:", _EPOCH_SCORE_COLS)
    print()
    _table("  cue retrieval metrics:", _EPOCH_CUE_COLS)


def _step(model, batch, device, threshold_weights=None,
          aux_loss_coef=1.0, aux_enabled=True,
          cue_loss_coef=1.0, confid_loss_coef=1.0,
          rl_cue_coef=1.0, rl_cue_enabled=True, rl_cue_rollout_size=16,
          rl_act_coef=1.0, rl_act_enabled=True, rl_act_rollout_size=8,
          overlap_metric="rougel"):
    input_ids = batch["input_ids"].to(device)
    attn_mask = batch["attention_mask"].to(device)
    ord_targ = batch["ordinal_targets"].to(device)
    scores = batch["scores"].to(device)
    cue_targ = batch.get("cue_targets")
    if cue_targ is not None:
        cue_targ = cue_targ.to(device)
    relevant = batch.get("flood_relevant")
    if relevant is not None:
        relevant = relevant.to(device)
    ids = batch.get("post_id", batch.get("id"))

    out = model(input_ids, attn_mask, ids, cue_targets=cue_targ)
    ord_logits = out["ordinal_logits"]
    B, Nq = ord_logits.size(0), ord_logits.size(1)

    rel_mask = ord_mask = None
    if relevant is not None:
        rel_mask = (relevant > 0.5).float()
        ord_mask = rel_mask[:, None].expand(B, Nq)

    ord_final = ordinal_loss(ord_logits, ord_targ,
                             threshold_weights=threshold_weights, mask=ord_mask)
    ord_aux = None
    if aux_enabled:
        aux_ord_list = out.get("aux_ordinal_logits") or []
        if aux_ord_list:
            ord_aux = torch.stack([
                ordinal_loss(al, ord_targ, threshold_weights=threshold_weights,
                             mask=ord_mask) for al in aux_ord_list]).sum()

    def _split_layers(per_layer):
        if not per_layer:
            return None, None
        final = per_layer[-1]
        aux = (torch.stack(per_layer[:-1]).sum()
               if (aux_enabled and len(per_layer) > 1) else None)
        return final, aux

    cue_final = cue_aux = None
    cue_acc = None
    cue_tp = cue_fp = cue_fn = None
    cue_instances = []
    cue_layers_all = out.get("cue_logits_layers")
    if cue_targ is not None and cue_layers_all and cue_loss_coef > 0.0:
        vmask = attn_mask[:, None, :].expand_as(cue_targ).float()
        row_loss = (rel_mask[:, None].expand_as(scores).float()
                    if rel_mask is not None
                    else torch.ones_like(scores, dtype=torch.float))
        wmask = vmask * row_loss.unsqueeze(-1)
        row_metric = ((cue_targ.sum(dim=-1) > 0) | (scores == 0)).float()
        if rel_mask is not None:
            row_metric = row_metric * rel_mask[:, None]
        mmask = vmask * row_metric.unsqueeze(-1)
        m_denom = mmask.sum()
        denom = wmask.sum()
        if float(denom) > 0:
            pos_mask = wmask * cue_targ
            neg_mask = wmask * (1.0 - cue_targ)
            m_pos = pos_mask.sum().clamp(min=1.0)
            n_neg = neg_mask.sum().clamp(min=1.0)
            layers = (cue_layers_all if aux_enabled else [cue_layers_all[-1]])
            per_layer = []
            for cl in layers:
                bce = F.binary_cross_entropy_with_logits(
                    cl, cue_targ, reduction="none")
                l_pos = (bce * pos_mask).sum() / m_pos
                l_neg = (bce * neg_mask).sum() / n_neg
                per_layer.append(l_pos + l_neg)
            cue_final, cue_aux = _split_layers(per_layer)
            cf = cue_layers_all[-1]
            if float(m_denom) > 0:
                cue_hit = (((cf > 0.0) == cue_targ.bool()).float() * mmask).sum()
                cue_acc = float((cue_hit / m_denom.clamp(min=1)).detach())
                _pred = (cf > 0.0); _tgt = cue_targ.bool()
                cue_tp = float(((_pred & _tgt).float() * mmask).sum().detach())
                cue_fp = float(((_pred & ~_tgt).float() * mmask).sum().detach())
                cue_fn = float(((~_pred & _tgt).float() * mmask).sum().detach())
            if not model.training:
                cf_d = cf.detach(); amb = attn_mask.bool()
                for b in range(cf_d.size(0)):
                    vb = amb[b]
                    if not bool(vb.any()):
                        continue
                    for qi in range(cue_targ.size(1)):
                        gmask = cue_targ[b, qi].bool() & vb
                        if int(gmask.sum()) == 0:
                            continue
                        sc = cf_d[b, qi][vb].float().cpu().numpy()
                        gd = gmask[vb].float().cpu().numpy()
                        cue_instances.append((sc, gd))

    confid_final = confid_aux = None
    confid_logits = out.get("confid_logits")
    confid_layers_all = out.get("confid_logits_layers")
    confid_acc = None
    if relevant is not None and confid_layers_all and confid_loss_coef > 0.0:
        layers = (confid_layers_all if aux_enabled else [confid_layers_all[-1]])
        per_layer = [F.binary_cross_entropy_with_logits(
            cl, relevant[:, None].expand_as(cl)) for cl in layers]
        confid_final, confid_aux = _split_layers(per_layer)
        if confid_logits is not None:
            conf_pred = (confid_logits.detach() > 0.0).float()
            confid_acc = float(
                (conf_pred == relevant[:, None]).float().mean().item())

    rl_cue_loss_val = None
    rl_cue_reward = float("nan")
    if (rl_cue_enabled and cue_targ is not None and rl_cue_coef > 0.0
            and model.training):
        rlc = bernoulli_evidence_rl(
            out["cue_logits"], out["valid_mask"], cue_targ, input_ids, relevant,
            group_size=rl_cue_rollout_size, metric=overlap_metric)
        rl_cue_loss_val = rlc["policy_loss"]
        rl_cue_reward = rlc["reward_mean"]

    rl_act_loss_val = None
    rl_act_reward = float("nan")
    explain_score = float("nan")
    explain_layers = None
    att_mean_layers = out.get("attention_layers")
    if (rl_act_enabled and cue_targ is not None and rl_act_coef > 0.0
            and model.training and att_mean_layers):
        pg = grpo_cue_alignment(
            att_mean_layers, cue_targ, attn_mask, input_ids,
            group_size=rl_act_rollout_size, metric=overlap_metric)
        rl_act_loss_val = pg["policy_loss"]
        rl_act_reward = pg["reward_mean"]
        explain_layers = pg["explain_layers"]
        if explain_layers:
            explain_score = explain_layers[-1]
    elif cue_targ is not None and att_mean_layers:
        which = att_mean_layers if model.training else [att_mean_layers[-1]]
        ex = [explanation_score_only(al, cue_targ, attn_mask, input_ids,
                                     metric=overlap_metric)["mean"]
              for al in which]
        if model.training:
            explain_layers = ex
        explain_score = ex[-1]

    loss = ord_final
    if cue_final is not None:
        loss = loss + cue_loss_coef * cue_final
    if confid_final is not None:
        loss = loss + confid_loss_coef * confid_final
    aux_parts = []
    if ord_aux is not None:
        aux_parts.append(ord_aux)
    if cue_aux is not None:
        aux_parts.append(cue_loss_coef * cue_aux)
    if confid_aux is not None:
        aux_parts.append(confid_loss_coef * confid_aux)
    aux_loss_val = torch.stack(aux_parts).sum() if aux_parts else None
    if aux_loss_val is not None:
        loss = loss + aux_loss_coef * aux_loss_val
    if rl_cue_loss_val is not None:
        loss = loss + rl_cue_coef * rl_cue_loss_val
    if rl_act_loss_val is not None:
        loss = loss + rl_act_coef * rl_act_loss_val

    ord_logits_d = ord_logits.detach()
    probs = ordinal_to_class_probs(ord_logits_d)
    pred_class = probs.argmax(dim=-1)
    rel_bool = (ord_mask.bool() if ord_mask is not None
                else torch.ones_like(scores, dtype=torch.bool))
    correct = int(((pred_class == scores) & rel_bool).sum().item())
    seen = int(rel_bool.sum().item())
    thr_hit = ((ord_logits_d > 0.0) == ord_targ.bool())
    thr_hit = thr_hit & rel_bool.unsqueeze(-1)
    thr_correct = thr_hit.sum(dim=(0, 1)).cpu()

    with torch.no_grad():
        cp = torch.sigmoid(out["cue_logits"].detach())
        vm = out["valid_mask"].unsqueeze(1).to(cp.dtype)
        Tt = vm.sum(-1).clamp(min=1.0)
        cue_uncert = ((cp * (1.0 - cp) * vm).sum(-1) / (Tt * Tt)).sqrt()
        eta = torch.sigmoid(ord_logits_d)
        ss = torch.arange(eta.size(-1), device=eta.device, dtype=eta.dtype)
        Ey = eta.sum(-1); Ey2 = ((2 * ss + 1) * eta).sum(-1)
        ord_uncert = (Ey2 - Ey * Ey).clamp(min=0.0).sqrt()

    _ord = float(ord_final.detach())
    _cue = float(cue_final.detach()) if cue_final is not None else None
    _kl = _cue
    _elbo = -(_ord + (cue_loss_coef * _cue if _cue is not None else 0.0))
    return {
        "loss": loss,
        "ord_loss": _ord,
        "aux_loss": (float(aux_loss_val.detach())
                     if aux_loss_val is not None else None),
        "cue_loss": _cue,
        "kl": _kl,
        "elbo": _elbo,
        "cue_acc": cue_acc,
        "cue_tp": cue_tp, "cue_fp": cue_fp, "cue_fn": cue_fn,
        "cue_instances": cue_instances,
        "confid_loss": (float(confid_final.detach())
                        if confid_final is not None else None),
        "confid_acc": confid_acc,
        "rl_cue_loss": (float(rl_cue_loss_val.detach())
                        if rl_cue_loss_val is not None else None),
        "rl_cue_reward": rl_cue_reward,
        "rl_act_loss": (float(rl_act_loss_val.detach())
                        if rl_act_loss_val is not None else None),
        "rl_act_reward": rl_act_reward,
        "explain": explain_score,
        "explain_layers": explain_layers,
        "correct": correct, "seen": seen, "thr_correct": thr_correct,
        "rel": rel_bool.detach().cpu(),
        "probs": probs.detach().cpu(), "scores": scores.detach().cpu(),
        "cue_uncert": cue_uncert.cpu(), "ord_uncert": ord_uncert.cpu(),
    }


def train_epoch(model, loader, opt, device, epoch, total_epochs,
                threshold_weights=None, viz_hook=None, *,
                aux_loss_coef=1.0, aux_enabled=True, cue_loss_coef=1.0,
                confid_loss_coef=1.0,
                rl_cue_coef=1.0, rl_cue_enabled=True, rl_cue_rollout_size=16,
                rl_act_coef=1.0, rl_act_enabled=True, rl_act_rollout_size=8,
                overlap_metric="rougel", hist=None):
    model.train(); model.encoder.eval()
    sums = {"loss": 0.0, "correct": 0, "seen": 0, "thr_correct": None}
    ep_cue_acc, ep_confid_acc = [], []
    n_batches = 0
    n_total = len(loader)
    for bi, batch in enumerate(loader, 1):
        stats = _step(model, batch, device, threshold_weights=threshold_weights,
                      aux_loss_coef=aux_loss_coef, aux_enabled=aux_enabled,
                      cue_loss_coef=cue_loss_coef,
                      confid_loss_coef=confid_loss_coef,
                      rl_cue_coef=rl_cue_coef, rl_cue_enabled=rl_cue_enabled,
                      rl_cue_rollout_size=rl_cue_rollout_size,
                      rl_act_coef=rl_act_coef, rl_act_enabled=rl_act_enabled,
                      rl_act_rollout_size=rl_act_rollout_size,
                      overlap_metric=overlap_metric)
        opt.zero_grad()
        stats["loss"].backward()
        torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad), max_norm=1.0)
        opt.step()
        total_loss = stats["loss"].item()
        sums["loss"] += total_loss
        sums["correct"] += stats["correct"]; sums["seen"] += stats["seen"]
        sums["thr_correct"] = (
            stats["thr_correct"] if sums["thr_correct"] is None
            else sums["thr_correct"] + stats["thr_correct"])
        n_batches += 1

        b_seen = max(1, stats["seen"])
        b_ord_acc = stats["correct"] / b_seen
        _rel = stats["rel"]
        _bp = stats["probs"].argmax(dim=-1)[_rel].reshape(-1).numpy()
        _bt = stats["scores"][_rel].reshape(-1).numpy()
        _bK = int(stats["probs"].size(-1))
        b_bacc = (balanced_accuracy(_bt, _bp, _bK) if _bt.size > 0 else float("nan"))
        b_off1 = (float((np.abs(_bp - _bt) <= 1).mean())
                  if _bt.size > 0 else float("nan"))
        b_off1_bacc = (off1_prf(_bt, _bp, _bK)[1] if _bt.size > 0 else float("nan"))
        if stats.get("confid_acc") is not None:
            ep_confid_acc.append(float(stats["confid_acc"]))
        if stats.get("cue_acc") is not None:
            ep_cue_acc.append(float(stats["cue_acc"]))

        if hist is not None:
            sh = hist.setdefault("regularizers", {
                "step": [], "total_loss": [], "ord_loss": [], "aux_loss": [],
                "cue_loss": [], "confid_loss": [], "rl_loss": [], "reward": [],
                "rl_cue_loss": [], "rl_cue_reward": [],
                "rl_act_loss": [], "rl_act_reward": [],
                "kl": [], "elbo": [],
                "explain": [], "ord_acc": [], "cue_acc": [],
                "confid_acc": []})
            for k in ("total_loss", "ord_loss", "aux_loss", "cue_loss",
                      "confid_loss", "rl_loss", "reward",
                      "rl_cue_loss", "rl_cue_reward", "rl_act_loss", "rl_act_reward",
                      "kl", "elbo",
                      "explain", "ord_acc", "cue_acc", "confid_acc"):
                sh.setdefault(k, [])
            sh["step"].append(len(sh["step"]) + 1)

            def _push(k, v):
                sh[k].append(float(v) if v is not None else float("nan"))
            _push("total_loss", total_loss); _push("ord_loss", stats.get("ord_loss"))
            _push("aux_loss", stats.get("aux_loss")); _push("cue_loss", stats.get("cue_loss"))
            _push("confid_loss", stats.get("confid_loss"))
            _push("rl_cue_loss", stats.get("rl_cue_loss"))
            _push("rl_cue_reward", stats.get("rl_cue_reward"))
            _push("rl_act_loss", stats.get("rl_act_loss"))
            _push("rl_act_reward", stats.get("rl_act_reward"))
            _push("kl", stats.get("kl")); _push("elbo", stats.get("elbo"))
            _push("rl_loss", stats.get("rl_act_loss"))
            _push("reward", stats.get("rl_act_reward"))
            _push("explain", stats.get("explain")); _push("ord_acc", b_ord_acc)
            _push("cue_acc", stats.get("cue_acc"))
            _push("confid_acc", stats.get("confid_acc"))
            el = stats.get("explain_layers") or []
            n_steps = len(sh["step"])
            for li, val in enumerate(el):
                lst = sh.setdefault(f"explain_l{li}", [])
                while len(lst) < n_steps - 1:
                    lst.append(float("nan"))
                lst.append(float(val) if (val is not None and val == val)
                           else float("nan"))

        print(f"[epoch {epoch}/{total_epochs} step {bi}/{n_total}]")
        print(f"  ord    : ord_loss={_f(stats.get('ord_loss'))} "
              f"ord_acc={_f(b_ord_acc)} ord_bacc={_f(b_bacc)} "
              f"off1_acc={_f(b_off1)} off1_bacc={_f(b_off1_bacc)}")
        print(f"  cue    : cue_loss={_f(stats.get('cue_loss'))} "
              f"cue_acc={_f(stats.get('cue_acc'))}")
        print(f"  relev  : rel_loss={_f(stats.get('confid_loss'))} "
              f"rel_acc={_f(stats.get('confid_acc'))}")
        print(f"  rl_cue : rl_cue_loss={_f(stats.get('rl_cue_loss'))} "
              f"rl_cue_reward={_f(stats.get('rl_cue_reward'))}")
        print(f"  rl_act : rl_act_loss={_f(stats.get('rl_act_loss'))} "
              f"rl_act_reward={_f(stats.get('rl_act_reward'))}")
        print(f"  aux    : aux_loss={_f(stats.get('aux_loss'))}")
        print(f"  total  : total_loss={_f(total_loss)}", flush=True)

        if viz_hook is not None:
            viz_hook()
        if bi % 50 == 0:
            _release_cache(device, collect=True)
    return {
        "loss": sums["loss"] / max(1, n_batches),
        "acc": sums["correct"] / max(1, sums["seen"]),
        "confid_acc": (sum(ep_confid_acc) / len(ep_confid_acc)
                       if ep_confid_acc else None),
        "cue_acc": (sum(ep_cue_acc) / len(ep_cue_acc) if ep_cue_acc else None),
    }


@torch.no_grad()
def eval_epoch(model, loader, device, epoch, total_epochs,
               threshold_weights=None, show_progress=True) -> dict:
    model.eval()
    sums = {"loss": 0.0, "correct": 0, "seen": 0, "thr_correct": None}
    all_probs, all_scores, all_rel = [], [], []
    cue_accs, confid_accs, cue_overlaps = [], [], []
    cue_tp = cue_fp = cue_fn = 0.0
    cue_insts = []
    all_cue_unc, all_ord_unc = [], []
    n_batches = 0
    for batch in loader:
        stats = _step(model, batch, device, threshold_weights=threshold_weights)
        sums["loss"] += stats["loss"].item()
        sums["correct"] += stats["correct"]; sums["seen"] += stats["seen"]
        sums["thr_correct"] = (
            stats["thr_correct"] if sums["thr_correct"] is None
            else sums["thr_correct"] + stats["thr_correct"])
        if stats.get("cue_acc") is not None:
            cue_accs.append(stats["cue_acc"])
        if stats.get("cue_tp") is not None:
            cue_tp += stats["cue_tp"]; cue_fp += stats["cue_fp"]; cue_fn += stats["cue_fn"]
        cue_insts.extend(stats.get("cue_instances") or [])
        if stats.get("confid_acc") is not None:
            confid_accs.append(stats["confid_acc"])
        if stats.get("explain") is not None and stats["explain"] == stats["explain"]:
            cue_overlaps.append(stats["explain"])
        n_batches += 1
        all_probs.append(stats["probs"].cpu()); all_scores.append(stats["scores"].cpu())
        all_rel.append(stats["rel"].cpu())
        if stats.get("cue_uncert") is not None:
            all_cue_unc.append(stats["cue_uncert"]); all_ord_unc.append(stats["ord_uncert"])
    probs_cat = torch.cat(all_probs, dim=0) if all_probs else torch.empty(0)
    scores_cat = torch.cat(all_scores, dim=0) if all_scores else torch.empty(0)
    if all_rel and probs_cat.numel() > 0:
        rel_cat = torch.cat(all_rel, dim=0)
        keep = rel_cat.bool().any(dim=1)
        if bool(keep.any()):
            probs_cat = probs_cat[keep]; scores_cat = scores_cat[keep]
    cue_unc = (torch.cat(all_cue_unc, 0).numpy() if all_cue_unc else None)
    ord_unc = (torch.cat(all_ord_unc, 0).numpy() if all_ord_unc else None)
    del all_probs, all_scores, all_cue_unc, all_ord_unc
    agr = per_indicator_agreement(probs_cat, scores_cat)
    kendall_mean = float("nan")
    try:
        if probs_cat.numel() > 0:
            _p = probs_cat.argmax(dim=-1).cpu().numpy()
            _a = scores_cat.cpu().numpy().astype(int)
            taus = []
            for _i in range(_p.shape[1]):
                if len(_a) >= 2:
                    _t = kendalltau(_a[:, _i], _p[:, _i], variant="b").correlation
                    taus.append(_t if _t == _t else 0.0)
            kendall_mean = float(sum(taus) / len(taus)) if taus else float("nan")
    except Exception:
        kendall_mean = float("nan")
    def _mean(xs):
        return (sum(xs) / len(xs)) if xs else float("nan")

    _release_cache(device)
    suite = {k: float("nan") for k in SUITE_KEYS}
    if probs_cat.numel() > 0:
        _pp = probs_cat.argmax(dim=-1).cpu().numpy()
        _aa = scores_cat.cpu().numpy().astype(int)
        _K = int(probs_cat.size(-1))
        _per = [ordinal_suite(_aa[:, j], _pp[:, j], _K) for j in range(_pp.shape[1])]
        suite = {k: float(np.nanmean([c[k] for c in _per])) for k in SUITE_KEYS}
    cue_prec = (cue_tp / (cue_tp + cue_fp)) if (cue_tp + cue_fp) > 0 else float("nan")
    cue_rec = (cue_tp / (cue_tp + cue_fn)) if (cue_tp + cue_fn) > 0 else float("nan")
    cue_f1 = ((2 * cue_prec * cue_rec / (cue_prec + cue_rec))
              if (cue_prec == cue_prec and cue_rec == cue_rec
                  and (cue_prec + cue_rec) > 0) else float("nan"))
    cue_rank = cue_retrieval_metrics(cue_insts)
    return {
        "loss": sums["loss"] / max(1, n_batches),
        "acc": suite["exact_acc"], "bacc": suite["exact_bacc"],
        "recall": suite["exact_recall"], "macro_f1": suite["exact_f1"],
        "kappa": suite["exact_kappa"], "kendall": suite["exact_kendall"],
        "o1_acc": suite["o1_acc"], "o1_bacc": suite["o1_bacc"],
        "o1_recall": suite["o1_recall"], "o1_f1": suite["o1_f1"],
        "o1_kappa": suite["o1_kappa"], "o1_kendall": suite["o1_kendall"],
        "cue_acc": _mean(cue_accs), "cue_precision": cue_prec,
        "cue_recall": cue_rec, "cue_f1": cue_f1,
        "cue_rprec": cue_rank["r_precision"], "cue_map": cue_rank["map"],
        "cue_mrr": cue_rank["mrr"], "cue_ndcg": cue_rank["ndcg"],
        "confid_acc": _mean(confid_accs), "cue_overlap": _mean(cue_overlaps),
        "probs": probs_cat, "scores": scores_cat,
        "kappa_mean": agr["kappa_mean"], "kendall_mean": kendall_mean,
        "kappa_per_indicator": agr["kappa"], "exact_per_indicator": agr["exact"],
        "off1_per_indicator": agr["off1"],
        "cue_uncertainty": cue_unc, "ord_uncertainty": ord_unc,
    }


def _save_checkpoint(path, *, model, opt, epoch, hist, args, rng_state,
                     final_val_metrics=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    blob = {"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
            "hist": hist, "args": vars(args), "rng": rng_state}
    if final_val_metrics is not None:
        blob["final_val_metrics"] = final_val_metrics
    torch.save(blob, tmp); tmp.replace(path)


def _load_checkpoint(path, model, opt):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
    return int(ckpt["epoch"]) + 1, ckpt.get("hist", {}), ckpt.get("rng")


def _print_run_config(args) -> None:
    items = sorted(vars(args).items())
    banner = "=" * 72
    print(banner)
    print("[config] train.py  --  resolved argument values")
    print(banner)
    key_w = max((len(k) for k, _ in items), default=0)
    for k, v in items:
        print(f"    {k:<{key_w}} = {v!r}")
    print(banner)


def _run_single(args) -> None:
    _print_run_config(args)
    set_seed(args.seed)
    device = resolve_device(args.gpu)
    backbone = BACKBONES[args.backbone]
    print(f"[device] {device}   backbone={backbone}")

    tokenizer = AutoTokenizer.from_pretrained(backbone, cache_dir=args.model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ann = (args.dataset_annotators or "").strip()
    annotators = (None if ann == "" or ann.lower() == "all"
                  else [a.strip() for a in ann.split(",") if a.strip()] or None)
    indicators = parse_indicators(args.indicators)
    dataset = WellbeingDataset(args.dataset, tokenizer, max_length=args.max_len,
                               root=_REPO_ROOT / args.dataset_root / args.dataset,
                               annotators=annotators, indicators=indicators,
                               annotations_root=_REPO_ROOT / args.annotations_root)
    print(f"[data] {len(dataset)} posts")
    print(f"[indicators] {len(indicators)}/{len(INDICATORS)}: "
          f"{', '.join(indicators)}")

    n_val = max(1, int(round(len(dataset) * (1.0 - args.train_split))))
    n_train = len(dataset) - n_val
    gen = torch.Generator().manual_seed(args.data_seed)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=gen)
    print(f"[split] train={len(train_ds)}  val={len(val_ds)}  "
          f"(data_seed={args.data_seed}, weight seed={args.seed})")

    _sample_rng = random.Random(args.seed)

    def _relevant(i):
        return float(dataset.items[i].get("flood_relevant", 1.0)) > 0.5

    def _all_nonzero(i):
        sc = dataset.items[i].get("scores", {}) or {}
        return all(int(sc.get(ind, 0)) > 0 for ind in indicators)

    def _all_raw_cue(i):
        cues = dataset.items[i].get("cues", {}) or {}
        return all(cues.get(ind) for ind in indicators)

    _train_idx = list(train_ds.indices)
    _sample_rng.shuffle(_train_idx)
    _pool = []
    for i in _train_idx:
        if _relevant(i) and _all_nonzero(i) and _all_raw_cue(i):
            per_c = dataset[i]["cue_targets"].sum(dim=1)
            if bool((per_c > 0).all()):
                _pool.append(i)
                if len(_pool) >= args.num_samples:
                    break
    sample_indices = _pool[: args.num_samples]
    print(f"[samples] {len(sample_indices)} train posts "
          f"(flood-relevant + every construct: score>0 AND non-empty token cues)")
    if not sample_indices:
        print("[samples] WARNING: no train post is relevant with all constructs "
              "score>0 and cues; samples.html will be empty.")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=wellbeing_collate, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=wellbeing_collate, num_workers=0)

    from prior_memory import PRIORS_JSON, build_prompts, indicator_ids

    if PRIORS_JSON.is_file():
        _id2prompt = dict(zip(indicator_ids(), build_prompts(args.prior)))
        prompts = [_id2prompt[ind] for ind in indicators]
    elif args.prior_enabled:
        raise FileNotFoundError("Supply priors.json in the project directory or pass --no-prior.")
    else:
        prompts = indicators
    model = RationaleModel(
        prior_prompts=prompts, num_indicators=len(indicators), num_classes=4,
        backbone_name=backbone, hidden=args.hidden, heads=args.heads,
        ffn_factor=args.ffn_factor, evidence_layers=args.evidence_decoder_layers,
        score_layers=args.score_decoder_layers, dropout=args.dropout,
        gated_attention=args.gated_attention, max_prior_len=args.max_prior_len,
        cache_dir=args.model_dir,
        use_prior=args.prior_enabled,
        use_prior_modulation=args.prior_modulation,
        cue_cond_method=args.cue_cond_method,
        cue_sampling=args.cue_sampling,
        gumbel_tau=args.gumbel_tau,
        use_gumbel_sigmoid=args.gumbel_sigmoid).to(device)
    if args.feature_cache:
        model.set_feature_cache(
            _REPO_ROOT / "cache" / "features" / f"{args.backbone}_{args.dataset}")
        print("[cache] frozen-backbone feature cache ON")
    print(f"[model] EvidenceDecoder layers={args.evidence_decoder_layers} "
          f"ScoreDecoder layers={args.score_decoder_layers} hidden={args.hidden}")
    print(f"[rl_cue] Bernoulli evidence-policy RL "
          f"{'ON' if args.rl_cue_enabled else 'OFF (--no-rl_cue)'}  "
          f"coef={args.rl_cue_coef} rollout={args.rl_cue_rollout_size}")
    print(f"[rl_act] activation-rationale alignment RL "
          f"{'ON' if args.rl_act_enabled else 'OFF (--no-rl_act)'}  "
          f"coef={args.rl_act_coef} rollout={args.rl_act_rollout_size} "
          f"metric={args.overlap_metric}")
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] trainable params: {n_tr:,} (backbone frozen)")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01)

    if args.inverse_freq:
        tsm = torch.tensor(
            [[dataset.items[i]["scores"][ind] for ind in indicators]
             for i in train_ds.indices], dtype=torch.long)
        tot = torch.stack([(tsm > 0).float(), (tsm > 1).float(),
                           (tsm > 2).float()], dim=-1)
        threshold_weights = inverse_frequency_threshold_weights(tot).to(device)
        print(f"[loss] inverse-freq threshold weights="
              f"{[round(x, 4) for x in threshold_weights.tolist()]}")
    else:
        threshold_weights = None

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [],
            "train_confid_acc": [], "train_cue_acc": [],
            "val_bacc": [], "val_recall": [], "val_macro_f1": [],
            "val_kappa": [], "val_kendall": [],
            "val_o1acc": [], "val_o1bacc": [], "val_o1recall": [],
            "val_o1f1": [], "val_o1kappa": [], "val_o1kendall": [],
            "val_cue_acc": [], "val_cue_precision": [], "val_cue_recall": [],
            "val_cue_f1": [], "val_cue_rprec": [], "val_cue_map": [],
            "val_cue_mrr": [], "val_cue_ndcg": [], "val_cue_overlap": [],
            "val_confid_acc": [], "best": {}}

    if not args.prior_enabled:
        prior_tag = "noprior"
    elif not args.prior_modulation:
        prior_tag = f"{args.prior}_nomod"
    else:
        prior_tag = args.prior
    _rl_tags = ([] + (["rlcue"] if args.rl_cue_enabled else [])
                + (["rlact"] if args.rl_act_enabled else []))
    rl_suffix = ("_" + "_".join(_rl_tags)) if _rl_tags else "_norl"
    _any_rl = args.rl_cue_enabled or args.rl_act_enabled
    ind_tag = ("all" if len(indicators) == len(INDICATORS)
               else "c" + "".join(str(INDICATORS.index(i) + 1) for i in indicators))
    cue_tag = "" if args.cue_cond_method == "xattn" else "_prompt"
    cue_tag += "" if args.cue_sampling else "_truecue"
    cue_tag += "" if args.gumbel_sigmoid else "_hardz"
    run_suffix = f"_rationale_{args.backbone}_{prior_tag}_{ind_tag}{cue_tag}{rl_suffix}"
    viz_suffix = run_suffix
    _ann_tag = ("all" if annotators is None
                else "-".join(sorted(a.replace("/", "-").replace(" ", "-")
                                     for a in annotators)) or "all")
    _cue_tag = "cuerl" if args.rl_cue_enabled else "nocuerl"
    _act_tag = "actrl" if args.rl_act_enabled else "noactrl"
    _samp_tag = "soft" if args.gumbel_sigmoid else "hard"
    run_cfg = (f"{args.backbone}_{args.dataset}_{_ann_tag}_"
               f"{args.cue_cond_method}_{_samp_tag}_{_cue_tag}_{_act_tag}")
    _seed_sub = f"seed{args.seed}"
    _ckpt_root = Path(args.checkpoint_dir)
    if not _ckpt_root.is_absolute():
        _ckpt_root = _REPO_ROOT / _ckpt_root
    ckpt_dir = _ckpt_root / "bayesian" / run_cfg / _seed_sub
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"checkpoint{run_suffix}.pt"
    best_path = ckpt_dir / f"best{run_suffix}.pt"
    start_epoch = 1; resumed = False
    if args.resume and ckpt_path.exists():
        try:
            start_epoch, hist_loaded, rng = _load_checkpoint(ckpt_path, model, opt)
            if hist_loaded:
                hist = hist_loaded
                for _k in list(hist.keys()) + [s[0] for s in _VAL_METRIC_SPECS]:
                    hist.setdefault(_k, [])
                hist.setdefault("best", {})
            _restore_rng(rng); resumed = True
            print(f"[resume] loaded {ckpt_path} -- from epoch {start_epoch}")
        except Exception as e:
            print(f"[resume] failed: {e}; fresh start"); start_epoch = 1
    elif not args.resume:
        _save_checkpoint(ckpt_path, model=model, opt=opt, epoch=0, hist=hist,
                         args=args, rng_state=_rng_state())
        print(f"[resume] --no-resume; overwrote {ckpt_path}")

    skip_training = start_epoch > args.epochs
    plots_dir = _REPO_ROOT / "plots" / "bayesian" / run_cfg / _seed_sub
    plots_dir.mkdir(parents=True, exist_ok=True)

    def _refresh_all_pdfs() -> None:
        try:
            _h = _truncated_hist(hist, args.epochs, len(train_loader))
            plot_loss(_h, plots_dir / f"loss{viz_suffix}.pdf")
            plot_acc(_h, plots_dir / f"train_acc{viz_suffix}.pdf")
            plot_val_acc(_h, plots_dir / f"val_acc{viz_suffix}.pdf")
            interim_val = eval_epoch(model, val_loader, device, epoch, args.epochs,
                                     threshold_weights=threshold_weights,
                                     show_progress=False)
            plot_prob(interim_val, plots_dir / f"ordinal_prob{viz_suffix}.pdf")
            plot_val_uncertainty(
                interim_val, plots_dir / f"val_uncertainty{viz_suffix}.pdf",
                construct_names=[INDICATOR_NAMES.get(_i, _i) for _i in indicators])
            del interim_val
            plot_query_projections(model, plots_dir / f"query{viz_suffix}.pdf")
            if PRIORS_JSON.is_file():
                plot_lexicon_projection(
                    model, tokenizer, device,
                    plots_dir / f"lexicon_projection{viz_suffix}.pdf",
                    prior=args.prior, indicators=indicators,
                    construct_names=[INDICATOR_NAMES.get(_i, _i) for _i in indicators])
            plot_step_series(_h, plots_dir / f"rl_cue_loss{viz_suffix}.pdf",
                             "rl_cue_loss", "policy loss")
            plot_step_series(_h, plots_dir / f"rl_cue_reward{viz_suffix}.pdf",
                             "rl_cue_reward", "reward  ROUGE-L", trend=True)
            plot_step_series(_h, plots_dir / f"rl_act_loss{viz_suffix}.pdf",
                             "rl_act_loss", "policy loss")
            plot_step_series(_h, plots_dir / f"rl_act_reward{viz_suffix}.pdf",
                             "rl_act_reward", "reward  ROUGE-L", trend=True)
            plot_step_series(_h, plots_dir / f"KL{viz_suffix}.pdf",
                             "kl", r"$D_{KL}[q^\star\,\|\,p_\phi]$", trend=True,
                             color="#059669", trend_color="#059669")
            plot_step_series(_h, plots_dir / f"ELBO{viz_suffix}.pdf",
                             "elbo", r"$\mathcal{E}_\beta$  (constrained ELBO)",
                             trend=True, color="#60a5fa", trend_color="#60a5fa")
            plot_activation_alignment(
                _h, plots_dir / f"activation_alignment{viz_suffix}.pdf",
                overlap_metric=args.overlap_metric)
            render_samples_html_rationale(model, dataset, tokenizer, device,
                                          plots_dir / f"samples{viz_suffix}.html",
                                          n_samples=args.num_samples,
                                          sample_indices=sample_indices)
            for _j, _ind in enumerate(indicators):
                plot_discourse_cue_choice(
                    model, tokenizer, device, _REPO_ROOT / "discourse_samples.txt",
                    plots_dir / f"discourse_samples_attentions_c{_j+1}{viz_suffix}.html",
                    max_len=args.max_len, rl_enabled=_any_rl,
                    construct=_j, construct_name=INDICATOR_NAMES.get(_ind, _ind))
            plot_discourse_cues_per_construct(
                model, tokenizer, device, _REPO_ROOT / "discourse_samples.txt",
                plots_dir / f"discourse_samples_cues{viz_suffix}.html",
                max_len=args.max_len, rl_enabled=_any_rl,
                construct_names=[INDICATOR_NAMES.get(_i, _i) for _i in indicators])
            _unc_tail = viz_suffix.replace("_rationale", "", 1)
            plot_discourse_uncertainty(
                model, tokenizer, device, _REPO_ROOT / "discourse_samples.txt",
                plots_dir / f"discourse_uncertainty_rationale{_unc_tail}.pdf",
                plots_dir / f"discourse_uncertainty_score{_unc_tail}.pdf",
                max_len=args.max_len,
                construct_names=[INDICATOR_NAMES.get(_i, _i) for _i in indicators])
        finally:
            model.train(); model.encoder.eval(); _release_cache(device)

    _step_ctr = {"n": 0}
    def viz_hook() -> None:
        if args.viz_every_steps <= 0:
            return
        _step_ctr["n"] += 1
        if _step_ctr["n"] % args.viz_every_steps == 0:
            _refresh_all_pdfs()

    if resumed:
        print("[viz] re-rendering all plots from loaded history ...")
        epoch = max(start_epoch - 1, 0)
        _refresh_all_pdfs()
        load_val = eval_epoch(model, val_loader, device, epoch, args.epochs,
                              threshold_weights=threshold_weights, show_progress=False)
        for _stat in ("kappa", "kendall"):
            plot_agreement_heatmap(
                load_val, plots_dir / f"agreement_heatmap_{_stat}{viz_suffix}.pdf",
                stat=_stat, indicators=indicators)
            plot_agreement_bar(
                load_val, plots_dir / f"agreement_bar_{_stat}{viz_suffix}.pdf", stat=_stat)

    if skip_training:
        print(f"[done] plots -> {plots_dir}/"); return

    best_val_loss = float("inf")
    for epoch in range(start_epoch, args.epochs + 1):
        tr = train_epoch(model, train_loader, opt, device, epoch, args.epochs,
                         threshold_weights=threshold_weights, viz_hook=viz_hook,
                         aux_loss_coef=args.aux_loss_coef, aux_enabled=args.aux_enabled,
                         cue_loss_coef=args.beta,
                         confid_loss_coef=args.confid_loss_coef,
                         rl_cue_coef=args.rl_cue_coef, rl_cue_enabled=args.rl_cue_enabled,
                         rl_cue_rollout_size=args.rl_cue_rollout_size,
                         rl_act_coef=args.rl_act_coef, rl_act_enabled=args.rl_act_enabled,
                         rl_act_rollout_size=args.rl_act_rollout_size,
                         overlap_metric=args.overlap_metric, hist=hist)
        vl = eval_epoch(model, val_loader, device, epoch, args.epochs,
                        threshold_weights=threshold_weights)
        hist["train_loss"].append(tr["loss"]); hist["val_loss"].append(vl["loss"])
        hist["train_acc"].append(tr["acc"]); hist["val_acc"].append(vl["acc"])
        hist["train_confid_acc"].append(tr.get("confid_acc"))
        hist["train_cue_acc"].append(tr.get("cue_acc"))
        for hk, vk in (("val_bacc", "bacc"), ("val_recall", "recall"),
                       ("val_macro_f1", "macro_f1"),
                       ("val_o1acc", "o1_acc"), ("val_o1bacc", "o1_bacc"),
                       ("val_o1recall", "o1_recall"), ("val_o1f1", "o1_f1"),
                       ("val_o1kappa", "o1_kappa"), ("val_o1kendall", "o1_kendall"),
                       ("val_cue_acc", "cue_acc"), ("val_cue_precision", "cue_precision"),
                       ("val_cue_recall", "cue_recall"), ("val_cue_f1", "cue_f1"),
                       ("val_cue_rprec", "cue_rprec"), ("val_cue_map", "cue_map"),
                       ("val_cue_mrr", "cue_mrr"), ("val_cue_ndcg", "cue_ndcg"),
                       ("val_confid_acc", "confid_acc"),
                       ("val_cue_overlap", "cue_overlap")):
            hist[hk].append(vl.get(vk))
        hist["val_kappa"].append(vl.get("kappa_mean"))
        hist["val_kendall"].append(vl.get("kendall_mean"))
        hist["best"] = _best_so_far(hist)
        marker = " *" if vl["loss"] < best_val_loss else ""
        best_val_loss = min(best_val_loss, vl["loss"])
        print(f"epoch {epoch:>3}/{args.epochs}: train loss={tr['loss']:.3f} "
              f"acc={tr['acc']:.2f}  |  val loss={vl['loss']:.3f}{marker}")

        _score = [("acc", vl.get("acc"), "acc"),
                  ("bacc", vl.get("bacc"), "bacc"),
                  ("recall", vl.get("recall"), "recall"),
                  ("f1", vl.get("macro_f1"), "f1"),
                  ("kappa", vl.get("kappa_mean"), "kappa"),
                  ("kendall", vl.get("kendall_mean"), "kendall"),
                  ("o1_acc", vl.get("o1_acc"), "o1acc"),
                  ("o1_bacc", vl.get("o1_bacc"), "o1bacc"),
                  ("o1_recall", vl.get("o1_recall"), "o1recall"),
                  ("o1_f1", vl.get("o1_f1"), "o1f1"),
                  ("o1_kappa", vl.get("o1_kappa"), "o1kappa"),
                  ("o1_kendall", vl.get("o1_kendall"), "o1kendall"),
                  ("rel_acc", vl.get("confid_acc"), "confid_acc")]
        _cue = [("f1", vl.get("cue_f1"), "cue_f1"),
                ("precision", vl.get("cue_precision"), "cue_prec"),
                ("recall", vl.get("cue_recall"), "cue_recall"),
                ("acc", vl.get("cue_acc"), "cue_acc"),
                ("rprec", vl.get("cue_rprec"), "cue_rprec"),
                ("map", vl.get("cue_map"), "cue_map"),
                ("mrr", vl.get("cue_mrr"), "cue_mrr"),
                ("ndcg", vl.get("cue_ndcg"), "cue_ndcg"),
                ("rougeL", vl.get("cue_overlap"), "cue_overlap")]

        def _cur(v):
            return f"{v:.3f}" if (v is not None and v == v) else "n/a"

        def _best(label):
            b = hist["best"].get(label)
            return f"{b['value']:.3f} @{b['epoch']}" if b else "n/a"

        def _print_table(header, rows):
            print(f"    {header:<14}{'current':>10}{'best @epoch':>14}")
            print("    " + "-" * 38)
            for disp, cur, blabel in rows:
                print(f"    {disp:<14}{_cur(cur):>10}{_best(blabel):>14}")
        _print_table("val metric", _score)
        _print_table("cue metric", _cue)
        _print_epoch_history(_truncated_hist(hist, args.epochs, len(train_loader)))
        _save_checkpoint(ckpt_path, model=model, opt=opt, epoch=epoch, hist=hist,
                         args=args, rng_state=_rng_state())
        _best_epoch = next((v.get("epoch") for v in hist["best"].values()
                            if isinstance(v, dict)), None)
        if _best_epoch == epoch:
            _save_checkpoint(best_path, model=model, opt=opt, epoch=epoch, hist=hist,
                             args=args, rng_state=_rng_state())
        (ckpt_dir / f"history{run_suffix}.json").write_text(json.dumps(
            {"args": vars(args), "hist": hist}, indent=2))
        _release_cache(device)

    _refresh_all_pdfs()
    final_val = eval_epoch(model, val_loader, device, args.epochs, args.epochs,
                           threshold_weights=threshold_weights)
    for _stat in ("kappa", "kendall"):
        plot_agreement_heatmap(
            final_val, plots_dir / f"agreement_heatmap_{_stat}{viz_suffix}.pdf",
            stat=_stat, indicators=indicators)
        plot_agreement_bar(
            final_val, plots_dir / f"agreement_bar_{_stat}{viz_suffix}.pdf", stat=_stat)

    final_metrics = {k: (float(final_val.get(k, float("nan")))
                         if not isinstance(final_val.get(k), list) else
                         [float(x) for x in final_val.get(k, [])])
                     for k in ("loss", "acc", "bacc", "recall", "macro_f1",
                               "o1_acc", "o1_bacc", "o1_recall", "o1_f1",
                               "o1_kappa", "o1_kendall", "cue_acc",
                               "cue_precision", "cue_recall", "cue_f1", "cue_rprec",
                               "cue_map", "cue_mrr", "cue_ndcg", "cue_overlap",
                               "confid_acc", "kappa_mean", "kendall_mean",
                               "kappa_per_indicator")}
    final_metrics["best"] = hist.get("best", {})
    history_path = ckpt_dir / f"history{run_suffix}.json"
    history_path.write_text(json.dumps(
        {"args": vars(args), "hist": hist, "final_val_metrics": final_metrics}, indent=2))
    _save_checkpoint(ckpt_path, model=model, opt=opt, epoch=args.epochs, hist=hist,
                     args=args, rng_state=_rng_state(), final_val_metrics=final_metrics)
    print(f"\n[done] checkpoint  -> {ckpt_path}  (last)")
    if best_path.exists():
        _be = next((v.get("epoch") for v in hist.get("best", {}).values()
                    if isinstance(v, dict)), None)
        print(f"       best ckpt   -> {best_path}  (epoch {_be})")
    print(f"       history     -> {history_path}")
    print(f"       plots       -> {plots_dir}/")
    _print_epoch_history(_truncated_hist(hist, args.epochs, len(train_loader)))


def main() -> None:
    p = argparse.ArgumentParser(
        description="Train the rationale-based Bayesian wellbeing model.")
    p.add_argument("--dataset", default="mcl")
    p.add_argument("--indicators", default="I1_distress,I2_functional_disruption",
                   help="constructs to train/evaluate on: 'all' or a comma-"
                        "separated subset of "
                        "I1_distress,I2_functional_disruption,I3_alienation "
                        "(default: I1_distress,I2_functional_disruption)")
    p.add_argument("--dataset_root", default="dataset_derived")
    p.add_argument("--annotations_root", default="dataset_annotated")
    p.add_argument("--dataset_annotators", default="all")
    p.add_argument("--backbone", choices=list(BACKBONES), default="bert")
    p.add_argument("--model_dir", default="saved_models")
    p.add_argument("--max_len", type=int, default=250)
    p.add_argument("--max_prior_len", type=int, default=250)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ffn_factor", type=int, default=4)
    p.add_argument("--evidence_decoder_layers", type=int, default=3,
                   help="EvidenceDecoder depth (p(z|x,c)).")
    p.add_argument("--score_decoder_layers", type=int, default=1,
                   help="ScoreDecoder depth (p(y|z,c)).")
    p.add_argument("--cue_cond_method", choices=["xattn", "prompt"],
                   default="xattn",
                   help="how the chosen cues condition the ScoreDecoder: "
                        "'xattn' (default) = cues are the cross-attention "
                        "keys/values and the input is only the construct query; "
                        "'prompt' = cues are the self-attention input sequence "
                        "(pure self-attention layers, the earlier design).")
    p.add_argument("--no-cue_sampling", "--no_cue_sampling", dest="cue_sampling",
                   action="store_false",
                   help="feed the ScoreDecoder the TRUE annotator cues "
                        "(teacher forcing p(y|z_true,c)) instead of the cue "
                        "decoder's Bernoulli-sampled prediction (the default).")
    p.add_argument("--gumbel_tau", type=float, default=0.5,
                   help="Gumbel--Sigmoid relaxation temperature tau (single-sample "
                        "rationale draw, as in a standard VAE).")
    p.add_argument("--no-gumbel_sigmoid", "--no_gumbel_sigmoid",
                   dest="gumbel_sigmoid", action="store_false",
                   help="feed the ScoreDecoder a HARD Bernoulli sample "
                        "z ~ Bernoulli(p(cue)) instead of the soft Gumbel--Sigmoid "
                        "mask (the mask is then non-differentiable).")
    p.add_argument("--no-gated_attention", "--no_gated_attention",
                   dest="gated_attention", action="store_false",
                   help="disable Qwen-style gated attention (a sigmoid output gate "
                        "on every self/cross attention sublayer). Gated attention "
                        "is ON by default and removes the attention sink, so no "
                        "register/sink tokens are used.")
    p.set_defaults(gated_attention=True)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--train_split", type=float, default=0.7)
    p.add_argument("--data_seed", type=int, default=42,
                   help="seed for the train/val SPLIT only -- fixed (42) so every "
                        "run shares the same validation set.")
    p.add_argument("--seed", type=int, default=42,
                   help="seed for weights / training RNG (vary this across runs).")
    p.add_argument("--aux_loss_coef", type=float, default=1.0)
    p.add_argument("--no-aux_loss", dest="aux_enabled", action="store_false")
    p.add_argument("--cue_loss_coef", type=float, default=1.0,
                   help="(deprecated alias; use --beta) kept for compatibility.")
    p.add_argument("--beta", type=float, default=1.0,
                   help="beta: weight of the KL[q||p_phi] rationale constraint "
                        "(= L_cue), the Lagrange multiplier of the constrained "
                        "ELBO in Sec. 3.")
    p.add_argument("--confid_loss_coef", type=float, default=1.0)
    p.add_argument("--rl_cue_coef", type=float, default=1.0)
    p.add_argument("--rl_cue_rollout_size", type=int, default=16,
                   help="Bernoulli rollouts per (post, construct) for the cue RL.")
    p.add_argument("--no-rl_cue", "--no_rl_cue", dest="rl_cue_enabled",
                   action="store_false",
                   help="disable the Bernoulli evidence-policy RL (rl_cue).")
    p.add_argument("--rl_act_coef", type=float, default=1.0)
    p.add_argument("--rl_act_rollout_size", type=int, default=8,
                   help="GRPO rollouts per (post, construct, layer) for the "
                        "activation-alignment RL.")
    p.add_argument("--no-rl_act", "--no_rl_act", dest="rl_act_enabled",
                   action="store_false",
                   help="disable the activation-rationale alignment RL (rl_act).")
    p.add_argument("--overlap_metric", choices=["rougel", "jaccard"], default="rougel",
                   help="cue-retrieval overlap metric (rl_act reward + viz).")
    p.add_argument("--prior", choices=["wordnet", "nrc", "liwc"], default="wordnet")
    p.add_argument("--no-prior", dest="prior_enabled", action="store_false",
                   help="disable the prior ENTIRELY: no cross-attention into the "
                        "prior memory AND no FiLM -> pure self-attention decoders")
    p.add_argument("--no-prior_modulation", dest="prior_modulation",
                   action="store_false",
                   help="keep the (first-layer) prior cross-attention but drop "
                        "the per-layer FiLM prior modulation")
    p.add_argument("--gpu", default="auto")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--viz_every_steps", type=int, default=100)
    p.add_argument("--num_samples", type=int, default=50)
    p.add_argument("--no-inverse_freq", dest="inverse_freq", action="store_false")
    p.add_argument("--no-feature-cache", dest="feature_cache", action="store_false")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.set_defaults(aux_enabled=True, rl_cue_enabled=True, rl_act_enabled=True,
                   prior_enabled=True, prior_modulation=True, cue_sampling=True,
                   gumbel_sigmoid=True,
                   inverse_freq=True, feature_cache=True, resume=True)
    args = p.parse_args()
    _run_single(args)


if __name__ == "__main__":
    main()
