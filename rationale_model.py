from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model import (
    DecoderBlock,
    ordinal_loss,
    ordinal_to_class_probs,
    inverse_frequency_threshold_weights,
)

__all__ = [
    "RationaleModel",
    "ordinal_loss",
    "ordinal_to_class_probs",
    "inverse_frequency_threshold_weights",
]


class FiLM(nn.Module):

    def __init__(self, hidden: int):
        super().__init__()
        self.gen = nn.Linear(hidden, 2 * hidden)
        nn.init.zeros_(self.gen.weight)
        nn.init.zeros_(self.gen.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.gen(cond).chunk(2, dim=-1)
        return x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)


class RationaleModel(nn.Module):

    def __init__(
        self,
        prior_prompts: list[str],
        num_indicators: int = 3,
        num_classes: int = 4,
        backbone_name: str = "bert-base-uncased",
        hidden: int = 512,
        heads: int = 8,
        ffn_factor: int = 4,
        evidence_layers: int = 3,
        score_layers: int = 1,
        dropout: float = 0.0,
        gated_attention: bool = True,
        max_prior_len: int = 250,
        cache_dir: str | None = None,
        use_prior: bool = True,
        use_prior_modulation: bool = True,
        cue_cond_method: str = "xattn",
        cue_sampling: bool = True,
        gumbel_tau: float = 0.5,
        use_gumbel_sigmoid: bool = True,
    ):
        super().__init__()
        self.gumbel_tau = float(gumbel_tau)
        self.use_gumbel_sigmoid = bool(use_gumbel_sigmoid)
        self.cue_sampling = cue_sampling
        assert cue_cond_method in ("xattn", "prompt"), cue_cond_method
        self.cue_cond_method = cue_cond_method
        self.use_prior = use_prior
        self.use_film = use_prior and use_prior_modulation
        assert len(prior_prompts) == num_indicators, (
            f"need one prior prompt per indicator: got {len(prior_prompts)} "
            f"for {num_indicators} indicators")
        self.num_indicators = num_indicators
        self.num_classes = num_classes
        self.hidden = hidden
        self.evidence_layers = int(evidence_layers)
        self.score_layers = int(score_layers)
        self.layers = self.evidence_layers
        self.gated_attention = bool(gated_attention)
        self.indicator_groups = None
        self._saliency_mode = False
        self._feature_cache_dir: "Path | None" = None

        self.encoder = AutoModel.from_pretrained(backbone_name, cache_dir=cache_dir)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False
        assert sum(p.requires_grad for p in self.encoder.parameters()) == 0
        self._backbone_name = backbone_name
        d_enc = self.encoder.config.hidden_size

        self.proj = nn.Linear(d_enc, hidden)

        self.indicator_queries = nn.Parameter(
            torch.randn(num_indicators, hidden) * (1.0 / math.sqrt(hidden)))
        self.evidence_blocks = nn.ModuleList([
            DecoderBlock(hidden, heads, ffn_factor, dropout,
                         cross=(self.use_prior and li == 0),
                         gated_attention=self.gated_attention)
            for li in range(self.evidence_layers)
        ])
        if self.cue_cond_method == "xattn":
            score_cross = [True] * self.score_layers
        else:
            score_cross = [(self.use_prior and li == 0)
                           for li in range(self.score_layers)]
        self.score_blocks = nn.ModuleList([
            DecoderBlock(hidden, heads, ffn_factor, dropout, cross=score_cross[li],
                         gated_attention=self.gated_attention)
            for li in range(self.score_layers)
        ])
        if self.use_film:
            self.evidence_film = nn.ModuleList(
                [FiLM(hidden) for _ in range(self.evidence_layers)])
            self.score_film = nn.ModuleList(
                [FiLM(hidden) for _ in range(self.score_layers)])
        else:
            self.evidence_film = None
            self.score_film = None
        self.evidence_norm = nn.LayerNorm(hidden)
        self.score_norm = nn.LayerNorm(hidden)

        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes - 1),
        )
        self.confid_head = nn.Linear(hidden, 1)
        self.cue_head = nn.Linear(hidden, 1)

        tok = AutoTokenizer.from_pretrained(backbone_name, cache_dir=cache_dir)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        enc = tok(list(prior_prompts), padding="max_length", truncation=True,
                  max_length=max_prior_len, return_tensors="pt")
        with torch.no_grad():
            out = self.encoder(input_ids=enc["input_ids"],
                               attention_mask=enc["attention_mask"])
        self.register_buffer("prior_raw", out.last_hidden_state.detach())
        self.register_buffer("prior_attn_mask", enc["attention_mask"].detach())
        self.register_buffer("prior_input_ids", enc["input_ids"].detach())

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for name, module in self.named_modules():
            if name.startswith("encoder"):
                continue
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        with torch.no_grad():
            nn.init.normal_(self.indicator_queries, mean=0.0, std=0.02)
        for module in self.modules():
            if isinstance(module, FiLM):
                nn.init.zeros_(module.gen.weight)
                nn.init.zeros_(module.gen.bias)

    def set_feature_cache(self, cache_dir) -> None:
        self._feature_cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self._feature_cache_dir is not None:
            self._feature_cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _cache_key(pid) -> str:
        import re as _re
        return _re.sub(r"[^A-Za-z0-9._-]+", "_", str(pid)) or "unnamed"

    def _backbone_features(self, input_ids, attention_mask, ids=None):
        import os
        import pickle
        cache_dir = self._feature_cache_dir
        if cache_dir is None or ids is None:
            if self._saliency_mode:
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            else:
                with torch.no_grad():
                    out = self.encoder(input_ids=input_ids,
                                       attention_mask=attention_mask)
            return out.last_hidden_state
        B, L = int(input_ids.size(0)), int(input_ids.size(1))
        device, dtype = input_ids.device, self.proj.weight.dtype
        feats: list = [None] * B
        miss: list[int] = []
        for i in range(B):
            p = cache_dir / f"{self._cache_key(ids[i])}.pickle"
            if p.exists():
                try:
                    with p.open("rb") as f:
                        blob = pickle.load(f)
                    if (blob.get("backbone") == self._backbone_name
                            and int(blob.get("max_len", -1)) == L):
                        feats[i] = blob["feat"]
                        continue
                except Exception:
                    pass
            miss.append(i)
        if miss:
            with torch.no_grad():
                out = self.encoder(input_ids=input_ids[miss],
                                   attention_mask=attention_mask[miss])
            sub = out.last_hidden_state.detach().to("cpu")
            del out
            for j, i in enumerate(miss):
                fi = sub[j].clone().to(torch.float16)
                feats[i] = fi
                p = cache_dir / f"{self._cache_key(ids[i])}.pickle"
                tmp = p.with_suffix(p.suffix + ".tmp")
                try:
                    with tmp.open("wb") as f:
                        pickle.dump({"backbone": self._backbone_name,
                                     "max_len": L, "feat": fi}, f,
                                    protocol=pickle.HIGHEST_PROTOCOL)
                    os.replace(tmp, p)
                except Exception:
                    try:
                        if tmp.exists():
                            tmp.unlink()
                    except Exception:
                        pass
        return torch.stack(
            [f.to(device=device, dtype=dtype) for f in feats], dim=0)

    def _encode_post(self, input_ids, attention_mask, ids=None):
        memory_raw = self._backbone_features(input_ids, attention_mask, ids)
        return self.proj(memory_raw)

    def _prior_memory(self, i: int, B: int, device, dtype):
        raw = self.prior_raw[i].to(device=device, dtype=dtype)
        mem = F.linear(raw, self.proj.weight, self.proj.bias)
        mem = mem.unsqueeze(0).expand(B, -1, -1)
        kpm = (self.prior_attn_mask[i].to(device) == 0)
        kpm = kpm.unsqueeze(0).expand(B, -1)
        return mem, kpm

    @staticmethod
    def _prior_cond(mem, mem_kpm):
        valid = (~mem_kpm).to(mem.dtype).unsqueeze(-1)
        return (mem * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

    def evidence_forward(self, input_ids, attention_mask, ids=None,
                         capture: bool = False):
        device = input_ids.device
        post = self._encode_post(input_ids, attention_mask, ids)
        B, L, H = post.shape
        dtype = post.dtype
        last_block = len(self.evidence_blocks) - 1
        keep_full = getattr(self, "_saliency_mode", False)
        do_capture = capture or (not self.training) or keep_full

        valid_mask = (attention_mask != 0)
        post_kpm = ~valid_mask
        tail_kpm = torch.zeros(B, 1, dtype=torch.bool, device=device)
        seq_kpm = torch.cat([post_kpm, tail_kpm], dim=1)

        per_cue: list[list[torch.Tensor]] = []
        per_confid: list[list[torch.Tensor]] = []
        per_att: list[list[torch.Tensor]] = []
        per_att_full: list[list[torch.Tensor]] = []
        evidence_hidden: list[torch.Tensor] = []
        prior_attn: list[torch.Tensor] = []
        post_attn: list[torch.Tensor] = []

        for i in range(self.num_indicators):
            q = self.indicator_queries[i].view(1, 1, H).expand(B, -1, -1)
            x = torch.cat([post, q], dim=1)
            mem, mem_kpm = self._prior_memory(i, B, device, dtype)
            cond = self._prior_cond(mem, mem_kpm) if self.use_film else None
            for li, block in enumerate(self.evidence_blocks):
                want_cross = do_capture and self.use_prior and (li == 0)
                x, self_full, cross_full = block(
                    x, seq_kpm, mem, mem_kpm,
                    need_self=True, need_cross=want_cross)
                if self.use_film:
                    x = self.evidence_film[li](x, cond)
                q_hidden = self.evidence_norm(x[:, -1, :])
                post_hidden = self.evidence_norm(x[:, :L, :])
                conf = self.confid_head(q_hidden).squeeze(-1)
                cue = self.cue_head(post_hidden).squeeze(-1)
                att = self_full[:, :, -1, :L].mean(dim=1)
                if i == 0:
                    per_cue.append([]); per_confid.append([])
                    per_att.append([]); per_att_full.append([])
                per_cue[li].append(cue)
                per_confid[li].append(conf)
                per_att[li].append(att)
                if keep_full:
                    per_att_full[li].append(self_full)
                if li == last_block:
                    evidence_hidden.append(x[:, :L, :])
                if want_cross:
                    prior_attn.append(cross_full.mean(dim=1)[:, -1, :])
                    post_attn.append(att)

        def _stack(store, li):
            return torch.stack(store[li], dim=1)

        out = {
            "evidence_hidden":      torch.stack(evidence_hidden, dim=1),
            "cue_logits":           _stack(per_cue, last_block),
            "cue_logits_layers":    [_stack(per_cue, li)
                                     for li in range(len(self.evidence_blocks))],
            "confid_logits":        _stack(per_confid, last_block),
            "confid_logits_layers": [_stack(per_confid, li)
                                     for li in range(len(self.evidence_blocks))],
            "attention_layers":     [_stack(per_att, li)
                                     for li in range(len(self.evidence_blocks))],
            "attn_full_layers":     (per_att_full if keep_full else None),
            "valid_mask":           valid_mask,
        }
        if do_capture and prior_attn:
            att = torch.stack(post_attn, dim=1)
            out["prior_attention"] = torch.stack(prior_attn, dim=1)
            out["attention"] = att
            out["attention_prebias"] = att
            out["attention_prior"] = torch.zeros_like(att)
        return out

    def score_decode(self, evidence_hidden, gate, valid_mask,
                     return_all_layers: bool = False):
        B, Nq, L, H = evidence_hidden.shape
        device, dtype = evidence_hidden.device, evidence_hidden.dtype
        pad_kpm = ~valid_mask.bool()
        xattn = (self.cue_cond_method == "xattn")
        per_layer: list[list[torch.Tensor]] = [[] for _ in self.score_blocks]
        for i in range(Nq):
            rat = evidence_hidden[:, i] * gate[:, i].unsqueeze(-1)
            qvec = self.indicator_queries[i].view(1, 1, H).expand(B, -1, -1)
            if xattn:
                mem, mem_kpm = rat, pad_kpm
                x = qvec
                x_kpm = torch.zeros(B, 1, dtype=torch.bool, device=device)
                cond = None
                if self.use_film:
                    pmem, pmem_kpm = self._prior_memory(i, B, device, dtype)
                    cond = self._prior_cond(pmem, pmem_kpm)
            else:
                x = torch.cat([rat, qvec], dim=1)
                x_kpm = torch.cat(
                    [pad_kpm, torch.zeros(B, 1, dtype=torch.bool, device=device)],
                    dim=1)
                mem = mem_kpm = None
                cond = None
                if self.use_prior or self.use_film:
                    mem, mem_kpm = self._prior_memory(i, B, device, dtype)
                    if self.use_film:
                        cond = self._prior_cond(mem, mem_kpm)
            for li, block in enumerate(self.score_blocks):
                x, _, _ = block(x, x_kpm, mem, mem_kpm,
                                need_self=False, need_cross=False)
                if self.use_film:
                    x = self.score_film[li](x, cond)
                q_hidden = self.score_norm(x[:, -1, :])
                per_layer[li].append(self.mlp(q_hidden))
        layers = [torch.stack(per_layer[li], dim=1)
                  for li in range(len(self.score_blocks))]
        if return_all_layers:
            return layers
        return layers[-1]

    @staticmethod
    def select_evidence(cue_logits, valid_mask, sample: bool):
        prob = torch.sigmoid(cue_logits)
        if sample:
            z = torch.bernoulli(prob)
        else:
            z = (prob > 0.5).float()
        return z * valid_mask.unsqueeze(1).to(z.dtype)

    def _gumbel_sigmoid(self, cue_logits, valid_mask, eps: float = 1e-6):
        vm = valid_mask.unsqueeze(1).to(cue_logits.dtype)
        u = torch.rand_like(cue_logits).clamp_(eps, 1.0 - eps)
        noise = torch.log(u) - torch.log1p(-u)
        soft = torch.sigmoid((cue_logits + noise) / max(self.gumbel_tau, eps))
        return soft * vm

    def forward(self, input_ids, attention_mask, ids=None,
                return_prior_attn: bool = False, cue_targets=None) -> dict:
        ev = self.evidence_forward(input_ids, attention_mask, ids,
                                   capture=return_prior_attn)
        cue_logits, valid = ev["cue_logits"], ev["valid_mask"]
        vm = valid.unsqueeze(1).to(cue_logits.dtype)
        z_pred = (torch.sigmoid(cue_logits) > 0.5).to(cue_logits.dtype) * vm

        if not self.training:
            gate = z_pred
        elif self.cue_sampling:
            if self.use_gumbel_sigmoid:
                gate = self._gumbel_sigmoid(cue_logits, valid)
            else:
                gate = self.select_evidence(cue_logits, valid, sample=True)
        elif cue_targets is not None:
            gate = cue_targets.to(cue_logits.dtype).clamp(0.0, 1.0) * vm
        else:
            gate = z_pred
        ord_layers = self.score_decode(
            ev["evidence_hidden"], gate, valid, return_all_layers=True)

        ordinal_logits = ord_layers[-1]

        result = {
            "ordinal_logits":      ordinal_logits,
            "aux_ordinal_logits":  ord_layers[:-1],
            "cue_logits":          ev["cue_logits"],
            "cue_logits_layers":   ev["cue_logits_layers"],
            "confid_logits":       ev["confid_logits"],
            "confid_logits_layers": ev["confid_logits_layers"],
            "attention_layers":    ev["attention_layers"],
            "attn_full_layers":    ev["attn_full_layers"],
            "evidence_hidden":     ev["evidence_hidden"],
            "evidence_mask":       z_pred,
            "valid_mask":          ev["valid_mask"],
            "query_diversity_loss":    ordinal_logits.new_zeros(()),
            "query_diversity_between":  ordinal_logits.new_zeros(()),
            "query_diversity_all":      ordinal_logits.new_zeros(()),
        }
        for k in ("prior_attention", "attention", "attention_prebias",
                  "attention_prior"):
            if k in ev:
                result[k] = ev[k]
        return result
