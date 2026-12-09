from __future__ import annotations

import html
import sys
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

from helpers import (
    _HTML_STYLE, _DISCOURSE_HIGHLIGHT_COLOR, _is_special_token,
    _attn_latex_code, _attn_latex_preamble, _num_word,
    _overlay_html, _score_table_html, INDICATOR_NAMES, INDICATOR_COLORS)
from wellbeing_dataset import INDICATORS
from model import ordinal_to_class_probs

_PRED_CUE_COLOR = "#7c3aed"

__all__ = ["plot_discourse_cue_choice", "plot_discourse_cues_per_construct",
           "render_samples_html_rationale", "plot_step_series",
           "plot_lexicon_projection", "plot_val_uncertainty",
           "plot_discourse_uncertainty",
           "token_cue_sigma", "discourse_cue_sigma", "ordinal_sigma"]


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def token_cue_sigma(cue_logits_row):
    p = _sig(cue_logits_row)
    return np.sqrt(np.clip(p * (1.0 - p), 0.0, None))


def discourse_cue_sigma(cue_logits_row, valid=None):
    p = _sig(cue_logits_row)
    v = np.ones_like(p) if valid is None else np.asarray(valid, dtype=float)
    T = max(float(v.sum()), 1.0)
    return float(np.sqrt((p * (1.0 - p) * v).sum()) / T)


def ordinal_sigma(ordinal_logits_row):
    eta = _sig(ordinal_logits_row)
    s = np.arange(len(eta))
    Ey = eta.sum()
    Ey2 = ((2 * s + 1) * eta).sum()
    return float(np.sqrt(max(Ey2 - Ey * Ey, 0.0)))


@torch.no_grad()
def plot_lexicon_projection(model, tokenizer, device, path: Path,
                            prior: str = "wordnet", construct_names=None,
                            colors=None, indicators=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("ggplot")
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from prior_memory import load_priors

    if colors is None:
        colors = INDICATOR_COLORS
    entries = load_priors()
    if indicators:
        by_id = {e.get("id"): e for e in entries}
        entries = [by_id[i] for i in indicators if i in by_id]
    ent_ids = [e.get("id") for e in entries]
    words, labels = [], []
    for ci, e in enumerate(entries):
        for w in (e.get("lexicons", {}).get(prior) or []):
            words.append(str(w)); labels.append(ci)
    if len(words) < 3:
        return
    names = construct_names or [f"Construct {i+1}" for i in range(len(entries))]

    model.eval()
    enc = tokenizer(words, padding=True, truncation=True, max_length=16,
                    return_tensors="pt")
    ids = enc["input_ids"].to(device); am = enc["attention_mask"].to(device)
    feats = []
    bs = 256
    for s in range(0, ids.size(0), bs):
        out = model.encoder(input_ids=ids[s:s + bs], attention_mask=am[s:s + bs])
        h = out.last_hidden_state
        m = am[s:s + bs].unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        pooled = model.proj(pooled)
        feats.append(pooled.detach().cpu())
    X = torch.cat(feats, 0).numpy()
    y = np.asarray(labels)

    pca = PCA(n_components=2).fit_transform(X)
    perp = max(5, min(30, (len(words) - 1) // 3))
    try:
        tsne = TSNE(n_components=2, perplexity=perp, init="pca",
                    random_state=42).fit_transform(X)
    except Exception:
        tsne = None

    ncols = 2 if tsne is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.2 * ncols, 5.2))
    if ncols == 1:
        axes = [axes]
    con_cols = [colors.get(_ind) if isinstance(colors, dict) else None
                for _ind in ent_ids]
    panels = [("PCA", pca)] + ([("t-SNE", tsne)] if tsne is not None else [])
    for ax, (title, emb) in zip(axes, panels):
        for ci in range(len(entries)):
            mask = y == ci
            if not mask.any():
                continue
            ax.scatter(emb[mask, 0], emb[mask, 1], s=18, alpha=0.75,
                       color=con_cols[ci], label=names[ci], edgecolors="none")
        for i in range(emb.shape[0]):
            ax.annotate(words[i], (emb[i, 0], emb[i, 1]), fontsize=3.0,
                        color=con_cols[int(y[i])], alpha=0.8,
                        xytext=(1.5, 1.5), textcoords="offset points")
        ax.set_title(title, fontsize=12)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(fontsize=9, loc="best", framealpha=0.9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_step_series(hist: dict, path: Path, key: str, ylabel: str,
                     color: str = "#7c3aed", trend: bool = False,
                     trend_color: str = "#ea580c") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("ggplot")

    reg = (hist or {}).get("regularizers", {}) or {}
    step = reg.get("step", []) or []
    vals = reg.get(key, []) or []
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    x = np.asarray(step, dtype=float)
    v = np.asarray([float(z) if z is not None else np.nan for z in vals], dtype=float)
    n = min(len(x), len(v))
    if n == 0 or not np.isfinite(v[:n]).any():
        ax.text(0.5, 0.5, "no trace (RL off / no cues)", ha="center", va="center",
                color="#6b7280", transform=ax.transAxes)
    else:
        x, v = x[:n], v[:n]
        ax.plot(x, v, color=color, linewidth=1.0,
                alpha=(0.5 if trend else 1.0), label=("per step" if trend else None))
        if trend:
            m = np.isfinite(v)
            if m.sum() >= 5:
                w = max(5, int(m.sum() // 20))
                vv = np.where(m, v, np.nan)
                filled = np.interp(np.arange(len(vv)),
                                   np.flatnonzero(m), v[m]) if m.any() else vv
                ker = np.ones(w)
                num = np.convolve(filled, ker, mode="same")
                den = np.convolve(np.ones(len(filled)), ker, mode="same")
                tr = num / np.clip(den, 1.0, None)
                ax.plot(x, tr, color=trend_color, linewidth=1.8, label="trend")
            ax.legend(fontsize=8)
    ax.set_xlabel("step"); ax.set_ylabel(ylabel); ax.grid(True, ls=":", alpha=0.4)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _hard_overlay_html(tokens: list[str], selected: list[bool], color: str) -> str:
    spans: list[str] = []
    for tok, sel in zip(tokens, selected):
        disp = tok[2:] if tok.startswith("##") else tok
        lead = "" if tok.startswith("##") else " "
        esc = html.escape(disp)
        if sel:
            spans.append(
                f'{lead}<span style="background:{color};color:#0f172a;'
                f'border-radius:3px;padding:0 2px">{esc}</span>')
        else:
            spans.append(f"{lead}<span>{esc}</span>")
    return "".join(spans).strip()


@torch.no_grad()
def plot_discourse_cue_choice(model, tokenizer, device, txt_path: Path,
                              html_path: Path, max_len: int = 250,
                              color: str | None = None,
                              rl_enabled: bool = True,
                              construct: int | None = None,
                              construct_name: str | None = None) -> bool:
    if color is None:
        color = _DISCOURSE_HIGHLIGHT_COLOR
    p = Path(txt_path)
    if not p.exists():
        return False
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return False

    model.eval()
    enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)
    out = model(input_ids, attn_mask)
    cue_layers = out.get("cue_logits_layers")
    if not cue_layers:
        return False

    valid = attn_mask[0].bool().cpu().numpy()
    raw_tokens_all = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
    kept = [(t, i) for i, (t, m) in enumerate(zip(raw_tokens_all, valid))
            if m and not _is_special_token(t)]
    raw_tokens = [t for t, _ in kept]
    kept_idx = [i for _, i in kept]
    if not raw_tokens:
        return False
    L = len(cue_layers)
    Nq = cue_layers[0].shape[1]
    if construct is not None and not (0 <= construct < Nq):
        return False
    who = (f"construct {construct_name}" if construct is not None
           else "OR across the constructs")

    def _selected(li):
        cl = cue_layers[li][0]
        prob = torch.sigmoid(cl)
        hard = (prob > 0.5)
        row = hard[construct] if construct is not None else hard.any(dim=0)
        return row.cpu().numpy()[kept_idx].tolist()

    parts: list[str] = []
    parts.append("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">")
    _ctag = f" ({construct_name})" if construct is not None else ""
    parts.append(f"<title>Rationale model -- discourse cue choice{_ctag}</title>")
    parts.append(_HTML_STYLE)
    parts.append("</head><body>")
    parts.append(f"<h1>Rationale model -- discourse cue choice{_ctag}</h1>")
    parts.append(
        f'<div class="subtitle">One discourse post, highlighting the cue '
        f'decoder\'s HARD evidence selection (p(cue) &gt; 0.5, {who}) at each '
        f'EvidenceDecoder layer. Highlight = token chosen as evidence z.</div>')
    parts.append(
        f'<div class="block"><h3>Original material:</h3>'
        f'<div class="prose">{html.escape(text).replace(chr(10), "<br>")}</div></div>')
    _pre_style = ("white-space:pre-wrap;font-family:'SF Mono',Menlo,Consolas,"
                  "monospace;font-size:12px;line-height:1.5;background:#0f172a;"
                  "color:#e2e8f0;padding:10px 12px;border-radius:6px;"
                  "overflow-x:auto;margin:4px 0")
    parts.append(
        f'<div class="block"><h3>LaTeX preamble (define once):</h3>'
        f'<pre style="{_pre_style}">{html.escape(_attn_latex_preamble(color))}'
        f'</pre></div>')
    parts.append('<div class="block"><h3>Per-layer cue selection '
                 '(rendered text + LaTeX code):</h3>')
    layer_codes: list[str] = []
    for li in range(L):
        sel = _selected(li)
        overlay = _hard_overlay_html(raw_tokens, sel, color)
        code = _attn_latex_code(raw_tokens, [1.0 if s else 0.0 for s in sel])
        layer_codes.append(code)
        n_sel = int(sum(sel))
        parts.append(
            f'<div class="overlay" style="border-left-color:{color}">'
            f'<b style="color:{color}">Layer #{li}</b>'
            f'<span style="color:#64748b;font-size:12px"> &mdash; '
            f'{n_sel}/{len(sel)} tokens selected</span>'
            f'<p class="tokens">{overlay}</p>'
            f'<div style="color:#64748b;font-size:11px;margin:6px 0 2px;'
            f'text-transform:uppercase;letter-spacing:0.06em">LaTeX code</div>'
            f'<pre style="{_pre_style}">{html.escape(code)}</pre></div>')
    parts.append('</div>')

    mode = "rl" if rl_enabled else "norl"
    rule = "% " + "-" * 69
    header = ("% Cue selection with reinforcement learning" if rl_enabled
              else "% Cue selection without reinforcement learning")
    combo = [rule, header, rule]
    for li, code in enumerate(layer_codes):
        combo.append(f"\\def\\{mode}layer{_num_word(li)}{{%")
        combo.append(code + "%")
        combo.append("}")
    combined = "\n".join(combo)
    parts.append(
        f'<div class="block"><h3>Ready-to-copy LaTeX &mdash; all layers '
        f'(<code>\\{mode}layer&hellip;</code>):</h3>'
        f'<pre style="{_pre_style}">{html.escape(combined)}</pre></div>')
    parts.append("</body></html>")

    Path(html_path).parent.mkdir(parents=True, exist_ok=True)
    Path(html_path).write_text("\n".join(parts), encoding="utf-8")
    return True


@torch.no_grad()
def plot_discourse_cues_per_construct(model, tokenizer, device, txt_path: Path,
                                      html_path: Path, max_len: int = 250,
                                      color: str | None = None,
                                      rl_enabled: bool = True,
                                      construct_names: list[str] | None = None) -> bool:
    if color is None:
        color = _DISCOURSE_HIGHLIGHT_COLOR
    p = Path(txt_path)
    if not p.exists():
        return False
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return False

    model.eval()
    enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)
    out = model(input_ids, attn_mask)
    cue_final = out.get("cue_logits")
    if cue_final is None:
        return False

    valid = attn_mask[0].bool().cpu().numpy()
    raw_tokens_all = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
    kept = [(t, i) for i, (t, m) in enumerate(zip(raw_tokens_all, valid))
            if m and not _is_special_token(t)]
    raw_tokens = [t for t, _ in kept]
    kept_idx = [i for _, i in kept]
    if not raw_tokens:
        return False
    cue_logits_np = cue_final[0].cpu().numpy()
    prob = _sig(cue_logits_np)
    hard = (prob > 0.5)
    ord_np = out.get("ordinal_logits")[0].cpu().numpy()
    Nq = hard.shape[0]
    names = construct_names or [f"Construct {i+1}" for i in range(Nq)]

    parts: list[str] = []
    parts.append("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">")
    parts.append("<title>Rationale model -- predicted cues per construct</title>")
    parts.append(_HTML_STYLE)
    parts.append("</head><body>")
    parts.append("<h1>Rationale model -- predicted cues per construct</h1>")
    parts.append(
        '<div class="subtitle">One discourse post; each block shows the cue '
        'decoder\'s FINAL predicted evidence as a probability gradient '
        '(opacity = p(cue), purple) for that construct.</div>')
    parts.append(
        f'<div class="block"><h3>Original material:</h3>'
        f'<div class="prose">{html.escape(text).replace(chr(10), "<br>")}</div></div>')
    _pre_style = ("white-space:pre-wrap;font-family:'SF Mono',Menlo,Consolas,"
                  "monospace;font-size:12px;line-height:1.5;background:#0f172a;"
                  "color:#e2e8f0;padding:10px 12px;border-radius:6px;"
                  "overflow-x:auto;margin:4px 0")
    parts.append(
        f'<div class="block"><h3>LaTeX preamble (define once):</h3>'
        f'<pre style="{_pre_style}">{html.escape(_attn_latex_preamble(color))}'
        f'</pre></div>')
    parts.append('<div class="block"><h3>Predicted cues per construct '
                 '(rendered text + LaTeX code):</h3>')
    mode = "rl" if rl_enabled else "norl"
    construct_codes: list[str] = []
    for i in range(Nq):
        p_row = prob[i][kept_idx]
        overlay = _overlay_html(raw_tokens, p_row, _PRED_CUE_COLOR)
        code = _attn_latex_code(raw_tokens, p_row)
        construct_codes.append(code)
        n_sel = int((p_row > 0.5).sum())
        sig_k = token_cue_sigma(cue_logits_np[i][kept_idx])
        d_cue = discourse_cue_sigma(cue_logits_np[i][kept_idx])
        s_ord = ordinal_sigma(ord_np[i])
        unc_overlay = _overlay_html(raw_tokens, sig_k, color)
        thr_vec = (ord_np[i] > 0.0).astype(int)
        class_probs = ordinal_to_class_probs(
            torch.from_numpy(ord_np[i])).numpy()
        pred_score = int(class_probs.argmax())
        ordinal_str = "(" + ",".join(str(t) for t in thr_vec.tolist()) + ")"
        probs_str = "(" + ",".join(f"{p:.2f}" for p in class_probs.tolist()) + ")"
        parts.append(
            f'<div class="overlay" style="border-left-color:{_PRED_CUE_COLOR}">'
            f'<b style="color:{_PRED_CUE_COLOR}">I{i+1} {html.escape(names[i])}</b>'
            f'<span style="color:#64748b;font-size:12px"> &mdash; '
            f'{n_sel}/{len(p_row)} tokens p&gt;0.5 &nbsp; '
            f'σcue(x)={d_cue:.3f}, σord={s_ord:.3f} &nbsp; '
            f'(predicted score={pred_score}, ordinal={html.escape(ordinal_str)}, '
            f'p={html.escape(probs_str)})</span>'
            f'<div style="color:#64748b;font-size:11px;margin:6px 0 2px;'
            f'text-transform:uppercase;letter-spacing:0.06em">predicted cues '
            f'(opacity = p(cue))</div>'
            f'<p class="tokens">{overlay}</p>'
            f'<div style="color:#64748b;font-size:11px;margin:6px 0 2px;'
            f'text-transform:uppercase;letter-spacing:0.06em">cue uncertainty '
            f'(opacity = σ_cue(x_t))</div>'
            f'<p class="tokens">{unc_overlay}</p>'
            f'<div style="color:#64748b;font-size:11px;margin:6px 0 2px;'
            f'text-transform:uppercase;letter-spacing:0.06em">LaTeX code</div>'
            f'<pre style="{_pre_style}">{html.escape(code)}</pre></div>')
    parts.append('</div>')

    rule = "% " + "-" * 69
    header = ("% Predicted cues per construct with reinforcement learning"
              if rl_enabled else
              "% Predicted cues per construct without reinforcement learning")
    combo = [rule, header, rule]
    for i, code in enumerate(construct_codes):
        combo.append(f"\\def\\{mode}cue{_num_word(i)}{{%")
        combo.append(code + "%")
        combo.append("}")
    combined = "\n".join(combo)
    parts.append(
        f'<div class="block"><h3>Ready-to-copy LaTeX &mdash; all constructs '
        f'(<code>\\{mode}cue&hellip;</code>):</h3>'
        f'<pre style="{_pre_style}">{html.escape(combined)}</pre></div>')
    parts.append("</body></html>")

    Path(html_path).parent.mkdir(parents=True, exist_ok=True)
    Path(html_path).write_text("\n".join(parts), encoding="utf-8")
    return True


def _cue_f1(pred_mask, true_mask) -> float:
    tp = float(((pred_mask > 0.5) & (true_mask > 0.5)).sum())
    fp = float(((pred_mask > 0.5) & (true_mask <= 0.5)).sum())
    fn = float(((pred_mask <= 0.5) & (true_mask > 0.5)).sum())
    if tp + fp + fn == 0:
        return float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


@torch.no_grad()
def render_samples_html_rationale(model, dataset, tokenizer, device, html_path: Path,
                                  n_samples: int = 10, sample_indices=None,
                                  indicator_colors=None) -> None:
    model.eval()
    if indicator_colors is None:
        indicator_colors = INDICATOR_COLORS
    if sample_indices is None:
        sample_indices = list(range(min(n_samples, len(dataset))))

    parts: list[str] = []
    parts.append("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">")
    parts.append("<title>Rationale model -- samples</title>")
    parts.append(_HTML_STYLE)
    parts.append("</head><body>")
    parts.append("<h1>Rationale model -- samples</h1>")
    parts.append('<div class="subtitle">Per indicator: TRUE CUES (annotator '
                 'ground truth) and PRED CUES (cue decoder hard choice, '
                 'p(cue) &gt; 0.5 = the selected evidence z).</div>')

    for idx in sample_indices:
        item = dataset[idx]
        input_ids = item["input_ids"].unsqueeze(0).to(device)
        attn_mask = item["attention_mask"].unsqueeze(0).to(device)
        ids = [item.get("post_id", item.get("id"))]
        out = model(input_ids, attn_mask, ids)
        cue_logits = out["cue_logits"][0].cpu().numpy()
        ord_logits = out["ordinal_logits"][0].cpu()
        probs = ordinal_to_class_probs(ord_logits.unsqueeze(0))[0]
        pred_class = probs.argmax(dim=-1).cpu().numpy()

        scores = item["scores"].cpu().numpy()
        ord_targets = item["ordinal_targets"].cpu().numpy()
        cue_targets = item["cue_targets"].cpu().numpy()
        valid = item["attention_mask"].bool().cpu().numpy()
        raw_all = tokenizer.convert_ids_to_tokens(item["input_ids"].tolist())
        kept = [(t, i) for i, (t, m) in enumerate(zip(raw_all, valid))
                if m and not _is_special_token(t)]
        raw_tokens = [t for t, _ in kept]
        kept_idx = [i for _, i in kept]

        rel = bool(item["flood_relevant"])
        rel_label = "flood-relevant" if rel else "not relevant"
        rel_class = "relevant" if rel else "irrelevant"
        parts.append('<section class="sample">')
        parts.append(f'<h2>Sample id: <code>{html.escape(str(item["id"]))}</code> '
                     f'<span class="{rel_class}">{rel_label}</span></h2>')
        parts.append('<div class="block"><h3>Original material:</h3>'
                     f'<div class="prose">'
                     f'{html.escape(item["text"]).replace(chr(10), "<br>")}</div></div>')
        parts.append('<div class="block"><h3>Scores '
                     '(Ordinal Labels = 1[y&gt;0], 1[y&gt;1], 1[y&gt;2]):</h3>'
                     f'{_score_table_html(scores, ord_targets, pred_class, dataset.indicators)}</div>')
        parts.append('<div class="block"><h3>Per-indicator cues '
                     '(true cues / pred cues / cue uncertainty):</h3>')
        cue_pred = (1.0 / (1.0 + np.exp(-cue_logits)))
        for i, ind in enumerate(dataset.indicators):
            color = indicator_colors.get(ind, _DISCOURSE_HIGHLIGHT_COLOR)
            true_k = cue_targets[i, kept_idx]
            pred_k = (cue_pred[i, kept_idx] > 0.5).astype(float)
            sig_k = token_cue_sigma(cue_logits[i, kept_idx])
            d_cue = discourse_cue_sigma(cue_logits[i, kept_idx])
            s_ord = ordinal_sigma(ord_logits[i].numpy())
            f1 = _cue_f1(pred_k, true_k)
            meta = ((f', cue F1={f1:.2f}' if f1 == f1 else ', cue F1=n/a')
                    + f', σcue(x)={d_cue:.3f}, σord={s_ord:.3f}')
            p_k = cue_pred[i, kept_idx]
            rows = [
                (f'<div class="attn-row"><span class="attn-tag">true cues</span>'
                 f'<p class="tokens">'
                 f'{_overlay_html(raw_tokens, true_k, color, binary=True)}</p></div>'),
                (f'<div class="attn-row"><span class="attn-tag">pred cues</span>'
                 f'<p class="tokens">'
                 f'{_overlay_html(raw_tokens, p_k, _PRED_CUE_COLOR)}</p></div>'),
                (f'<div class="attn-row"><span class="attn-tag">cue uncert</span>'
                 f'<p class="tokens">'
                 f'{_overlay_html(raw_tokens, sig_k, color)}</p></div>'),
            ]
            parts.append(
                f'<div class="overlay" style="border-left-color:{color}">'
                f'<b style="color:{color}">{html.escape(ind.split("_")[0])} '
                f'{html.escape(INDICATOR_NAMES.get(ind, ind))}</b> '
                f'<span class="meta">annot={int(scores[i])}, '
                f'pred={int(pred_class[i])}{meta}</span>'
                + "".join(rows) + '</div>')
        parts.append('</div></section>')
    parts.append("</body></html>")

    Path(html_path).parent.mkdir(parents=True, exist_ok=True)
    Path(html_path).write_text("\n".join(parts), encoding="utf-8")


def _con_colors(n):
    return [INDICATOR_COLORS.get(_ind) for _ind in INDICATORS[:n]]


def plot_val_uncertainty(val_stats: dict, path: Path, construct_names=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("ggplot")

    cu = val_stats.get("cue_uncertainty")
    ou = val_stats.get("ord_uncertainty")
    if cu is None or ou is None:
        return
    cu = np.asarray(cu, dtype=float); ou = np.asarray(ou, dtype=float)
    if cu.ndim != 2 or cu.shape[0] == 0:
        return
    Nq = cu.shape[1]
    names = construct_names or [f"Construct {i+1}" for i in range(Nq)]
    cols = _con_colors(Nq)
    fig, axes = plt.subplots(Nq, 2, figsize=(10, 2.7 * Nq), squeeze=False)
    for i in range(Nq):
        for j, (arr, lab) in enumerate(((cu, r"$\sigma_{cue}(x\mid c)$"),
                                        (ou, r"$\sigma_{ord}(x\mid c)$"))):
            ax = axes[i][j]
            v = arr[:, i]; v = v[np.isfinite(v)]
            if v.size:
                ax.hist(v, bins=30, color=cols[i], alpha=0.8, edgecolor="white")
                ax.axvline(float(np.mean(v)), color="#111827", ls="--", lw=1.2,
                           label=f"mean={np.mean(v):.3f}")
                ax.legend(fontsize=8)
            ax.set_title(names[i], fontsize=10)
            ax.set_xlabel(lab); ax.set_ylabel("posts")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


@torch.no_grad()
def plot_discourse_uncertainty(model, tokenizer, device, txt_path: Path,
                               rationale_path: Path, score_path: Path,
                               max_len: int = 250, construct_names=None) -> bool:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("ggplot")

    p = Path(txt_path)
    if not p.exists():
        return False
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return False
    model.eval()
    enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
    ids = enc["input_ids"].to(device); am = enc["attention_mask"].to(device)
    out = model(ids, am)
    cue = out.get("cue_logits")
    ordl = out.get("ordinal_logits")
    if cue is None or ordl is None:
        return False
    valid = am[0].bool().cpu().numpy()
    raw = tokenizer.convert_ids_to_tokens(ids[0].cpu().tolist())
    kept_idx = [i for i, (t, m) in enumerate(zip(raw, valid))
                if m and not _is_special_token(t)]
    if not kept_idx:
        return False
    cue = cue[0].cpu().numpy()
    ordl_t = out["ordinal_logits"][0].cpu()
    ordl = ordl_t.numpy()
    Nq = cue.shape[0]
    names = construct_names or [f"Construct {i+1}" for i in range(Nq)]
    cols = _con_colors(Nq)

    fig, axes = plt.subplots(1, Nq, figsize=(5.0 * Nq, 4.2), squeeze=False)
    for i in range(Nq):
        ax = axes[0][i]
        sig_tok = token_cue_sigma(cue[i][kept_idx])
        d_cue = discourse_cue_sigma(cue[i][kept_idx])
        ax.hist(sig_tok, bins=20, color=cols[i], alpha=0.85, edgecolor="white")
        ax.set_title(rf"{names[i]}   $\sigma_{{cue}}(x)$={d_cue:.3f}", fontsize=10)
        ax.set_xlabel(r"token $\sigma_{cue}(x_t)$"); ax.set_ylabel("tokens")
    fig.tight_layout()
    Path(rationale_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(rationale_path, bbox_inches="tight"); plt.close(fig)

    cls = ordinal_to_class_probs(ordl_t.unsqueeze(0))[0].numpy()
    K = cls.shape[1]
    fig, axes = plt.subplots(1, Nq, figsize=(5.0 * Nq, 4.2), squeeze=False)
    for i in range(Nq):
        ax = axes[0][i]
        eta = _sig(ordl[i]); Ey = float(eta.sum()); s_ord = ordinal_sigma(ordl[i])
        ax.bar(np.arange(K), cls[i], color=cols[i], alpha=0.85, edgecolor="white")
        ax.axvline(Ey, color="#111827", ls="--", lw=1.2)
        ax.set_title(rf"{names[i]}   E[y]={Ey:.2f}  $\sigma_{{ord}}$={s_ord:.3f}",
                     fontsize=10)
        ax.set_xlabel(r"ordinal level $y$"); ax.set_ylabel(r"$P(y=k\mid z,c)$")
        ax.set_xticks(np.arange(K))
    fig.tight_layout()
    Path(score_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(score_path, bbox_inches="tight"); plt.close(fig)
    return True
