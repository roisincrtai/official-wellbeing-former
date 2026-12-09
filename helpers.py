from __future__ import annotations

import html

import textwrap

from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt

plt.style.use("ggplot")

import numpy as np

import torch

from matplotlib.backends.backend_pdf import PdfPages

from matplotlib.colors import to_rgb

from model import ordinal_to_class_probs

from wellbeing_dataset import INDICATORS

def _reg_series(reg: dict, x, key):
    v = np.asarray(reg.get(key, []), dtype=float)
    if v.size < x.size:
        v = np.concatenate([v, np.full(x.size - v.size, np.nan)])
    return v[: x.size]

def _rolling_trend(v):
    finite = np.isfinite(v)
    if finite.sum() < 3:
        return None
    w = max(5, int(round(v.size * 0.05)))
    filled = np.where(finite, v, np.nan)
    out = np.full(v.size, np.nan)
    for i in range(v.size):
        seg = filled[max(0, i - w + 1): i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = seg.mean()
    return out

def _grid_step_plot(reg: dict, path: Path, panels: list, *,
                    max_cols: int = 3, ylim=None, ylabel: str = "",
                    xlabel: str = "step") -> None:
    step = reg.get("step", []) or []
    n = len(panels)
    ncols = min(max_cols, max(1, n))
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.6 * ncols, 3.4 * nrows),
                             squeeze=False)
    x = np.asarray(step, dtype=float) if step else None
    for idx, (key, title, col) in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        if x is not None and x.size:
            v = _reg_series(reg, x, key)
            if np.isfinite(v).any():
                ax.plot(x, v, color=col, linewidth=1.3)
            else:
                ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                        color="#9ca3af", transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, "no trace yet", ha="center", va="center",
                    color="#9ca3af", transform=ax.transAxes)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel)
        if ylabel:
            ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, linestyle=":", alpha=0.4)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def plot_loss(hist: dict, path: Path) -> None:
    reg = (hist or {}).get("regularizers", {}) or {}
    _grid_step_plot(reg, path, [
        ("total_loss",  "total loss",        "#111827"),
        ("ord_loss",    "ordinal (score) loss", "#2563eb"),
        ("aux_loss",    "aux (deep-sup: ord+cue+confid+rl)", "#60a5fa"),
        ("cue_loss",    "cue loss",          "#dc2626"),
        ("confid_loss", "confidence loss",   "#059669"),
        ("rl_loss",     "RL (GRPO) loss",    "#7c3aed"),
    ], max_cols=3, ylabel="loss")

def plot_acc(hist: dict, path: Path) -> None:
    reg = (hist or {}).get("regularizers", {}) or {}
    _grid_step_plot(reg, path, [
        ("confid_acc", "relevance accuracy",   "#059669"),
        ("ord_acc",    "ordinal accuracy",     "#2563eb"),
        ("cue_acc",    "cue accuracy",         "#dc2626"),
    ], max_cols=3, ylim=(0, 1.02), ylabel="acc")

def plot_val_acc(hist: dict, path: Path) -> None:
    hist = hist or {}

    def _series(key):
        v = np.asarray(hist.get(key, []) or [], dtype=float)
        return v

    panels = [
        ("relevance accuracy", "#059669", "train_confid_acc", "val_confid_acc"),
        ("ordinal accuracy",   "#2563eb", "train_acc",        "val_acc"),
        ("cue accuracy",       "#dc2626", "train_cue_acc",    "val_cue_acc"),
    ]
    ncols = min(3, len(panels))
    nrows = (len(panels) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.6 * ncols, 3.4 * nrows), squeeze=False)
    for idx, (title, col, tr_key, val_key) in enumerate(panels):
        ax = axes[idx // ncols][idx % ncols]
        tr = _series(tr_key); vl = _series(val_key)
        x_tr = np.arange(1, tr.size + 1)
        x_vl = np.arange(1, vl.size + 1)
        drew = False
        if np.isfinite(tr).any():
            ax.plot(x_tr, tr, color=col, linewidth=1.5, linestyle="--",
                    alpha=0.7, label="train")
            drew = True
        if np.isfinite(vl).any():
            ax.plot(x_vl, vl, color=col, linewidth=1.8, label="val")
            drew = True
        if not drew:
            ax.text(0.5, 0.5, "no trace yet", ha="center", va="center",
                    color="#9ca3af", transform=ax.transAxes)
        else:
            ax.legend(fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("epoch"); ax.set_ylabel("acc")
        ax.set_ylim(0, 1.02)
        ax.grid(True, linestyle=":", alpha=0.4)
    for j in range(len(panels), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def _agreement_confusions(val_stats: dict):
    from scipy.stats import kendalltau
    probs = val_stats["probs"]
    scores = val_stats["scores"]
    if probs.numel() == 0:
        return None
    K = int(probs.size(-1))
    Nq = int(probs.size(1))
    preds = probs.argmax(dim=-1).cpu().numpy()
    annots = scores.cpu().numpy().astype(int)
    conf_mats, kappas, kendalls = [], [], []
    for i in range(Nq):
        p = preds[:, i]; a = annots[:, i]
        cm = np.zeros((K, K), dtype=np.int64)
        for pa, pp in zip(a, p):
            cm[int(pa), int(pp)] += 1
        conf_mats.append(cm)
        kappas.append(_linear_weighted_kappa(cm, K))
        if len(a) >= 2:
            t = kendalltau(a, p, variant="b").correlation
            kendalls.append(float(t) if t == t else 0.0)
        else:
            kendalls.append(0.0)
    return conf_mats, kappas, kendalls, K, Nq

def _no_val_page(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.text(0.5, 0.5, "no validation predictions",
            ha="center", va="center", transform=ax.transAxes)
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)

def plot_agreement_heatmap(val_stats: dict, path: Path,
                           stat: str = "kappa",
                           indicators: list[str] | None = None) -> None:
    ind_ids = list(indicators) if indicators else INDICATORS
    got = _agreement_confusions(val_stats)
    if got is None:
        _no_val_page(path); return
    conf_mats, kappas, kendalls, K, Nq = got
    vals = kendalls if stat == "kendall" else kappas
    sym = r"\tau_b" if stat == "kendall" else r"\kappa_w"

    ncols = min(Nq, 3)
    nrows = (Nq + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(4 * ncols, 3.5 * nrows),
                              squeeze=False)
    for i in range(Nq):
        ax = axes.flat[i]
        cm = conf_mats[i]
        ax.imshow(cm, cmap="Blues", aspect="equal")
        ax.set_xticks(range(K)); ax.set_yticks(range(K))
        ax.set_xlabel("Prediction"); ax.set_ylabel("LLM Rater")
        ind = ind_ids[i] if i < len(ind_ids) else f"c_{i+1}"
        ax.set_title(f"{INDICATOR_NAMES.get(ind, ind)}  (${sym}={vals[i]:.2f}$)",
                     fontsize=9)
        vmax = cm.max()
        for y in range(K):
            for x in range(K):
                v = int(cm[y, x])
                if v == 0: continue
                colour = "white" if v > 0.6 * vmax else "#111"
                ax.text(x, y, str(v), ha="center", va="center",
                        fontsize=8, color=colour)
    for j in range(Nq, axes.size):
        axes.flat[j].axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def plot_agreement_bar(val_stats: dict, path: Path, stat: str = "kappa") -> None:
    got = _agreement_confusions(val_stats)
    if got is None:
        _no_val_page(path); return
    _conf_mats, kappas, kendalls, _K, Nq = got
    vals = kendalls if stat == "kendall" else kappas

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    bar_colours = ["#2E86AB" if v >= 0.6 else "#8e44ad" if v >= 0.4
                    else "#c0392b" for v in vals]
    ax.bar(np.arange(Nq), vals, color=bar_colours)
    ax.set_xticks(np.arange(Nq))
    ax.set_xticklabels([f"$c_{{{i+1}}}$" for i in range(Nq)], fontsize=9)
    ax.set_xlabel("constructs")
    ax.set_ylabel("Kendall" if stat == "kendall" else "Kappa")
    ax.axhline(0, color="#333", linewidth=0.8)
    if stat != "kendall":
        ax.axhline(0.4, color="#c0392b", linestyle=":", linewidth=0.7,
                   label="0.4  fair")
        ax.axhline(0.6, color="#8e44ad", linestyle=":", linewidth=0.7,
                   label="0.6  substantial")
        ax.axhline(0.8, color="#2E86AB", linestyle=":", linewidth=0.7,
                   label="0.8  almost-perfect")
        ax.legend(loc="lower right", fontsize=7)
    ax.set_ylim(-0.4, 1.0)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def per_indicator_agreement(probs, scores) -> dict:
    empty = {"confusion": [], "exact": [], "off1": [], "kappa": [],
             "kappa_mean": 0.0, "K": 0}
    try:
        n = probs.numel()
    except AttributeError:
        n = len(probs) if probs is not None else 0
    if not n:
        return empty
    preds = probs.argmax(dim=-1).cpu().numpy()
    annots = scores.cpu().numpy().astype(int)
    K = int(probs.size(-1))
    Nq = int(probs.size(1))
    confusion, exact, off1, kappa = [], [], [], []
    for i in range(Nq):
        a = annots[:, i]; p = preds[:, i]
        cm = np.zeros((K, K), dtype=np.int64)
        for pa, pp in zip(a, p):
            cm[int(pa), int(pp)] += 1
        confusion.append(cm)
        exact.append(float((p == a).mean()) if len(p) else 0.0)
        off1.append(float((np.abs(p - a) <= 1).mean()) if len(p) else 0.0)
        kappa.append(_linear_weighted_kappa(cm, K))
    return {
        "confusion": confusion,
        "exact": exact,
        "off1": off1,
        "kappa": kappa,
        "kappa_mean": float(np.mean(kappa)) if kappa else 0.0,
        "K": K,
    }

def _linear_weighted_kappa(cm: np.ndarray, K: int) -> float:
    N = float(cm.sum())
    if N <= 0:
        return 0.0
    W = 1.0 - np.abs(np.subtract.outer(np.arange(K), np.arange(K))) / max(K - 1, 1)
    p_o = (W * cm).sum() / N
    row = cm.sum(axis=1); col = cm.sum(axis=0)
    p_e = (W * np.outer(row, col)).sum() / (N * N)
    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        return 0.0
    return float((p_o - p_e) / denom)

def plot_prob(val_stats: dict, path: Path) -> None:
    probs = val_stats["probs"]
    scores = val_stats["scores"]
    if probs.numel() == 0:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.text(0.5, 0.5, "no validation predictions",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return
    K = probs.size(-1)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bottom = np.zeros(K)
    bar_x = np.arange(K)
    palette = ["#95a5a6", "#2E86AB", "#8e44ad", "#e67e22"]
    for k in range(K):
        heights = []
        for true_k in range(K):
            m = scores == true_k
            if m.sum() == 0:
                heights.append(0.0)
            else:
                heights.append(float(probs[m][:, k].mean().item()))
        heights = np.array(heights)
        ax.bar(bar_x, heights, bottom=bottom, label=f"P(y={k})",
               color=palette[k % len(palette)], edgecolor="white", linewidth=0.8)
        bottom += heights
    ax.set_xticks(bar_x)
    ax.set_xlabel("Score")
    ax.set_ylabel("Mean probability")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def plot_activation_alignment(hist: dict, path: Path,
                              overlap_metric: str = "rougel") -> None:
    reg = (hist or {}).get("regularizers", {}) or {}
    step = reg.get("step", []) or []
    keys = sorted((k for k in reg if k.startswith("explain_l")),
                  key=lambda k: int(k[len("explain_l"):]))
    metric_name = "ROUGE-L" if overlap_metric == "rougel" else "Jaccard"

    if not keys or not step:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.axis("off")
        ax.text(0.5, 0.5, "no per-layer explainability yet (needs cues + RL)",
                ha="center", va="center", color="#6b7280")
        fig.savefig(path, bbox_inches="tight"); plt.close(fig)
        return

    x = np.asarray(step, dtype=float)
    ncols = min(3, len(keys))
    nrows = (len(keys) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(4.8 * ncols, 3.4 * nrows), squeeze=False)
    for idx, key in enumerate(keys):
        li = int(key[len("explain_l"):])
        ax = axes[idx // ncols][idx % ncols]
        v = _reg_series(reg, x, key)
        if np.isfinite(v).any():
            ax.plot(x, v, color="#c4b5fd", linewidth=1.0, alpha=0.6)
            tr = _rolling_trend(v)
            if tr is not None:
                ax.plot(x, tr, color="#7c3aed", linewidth=1.9)
        else:
            ax.text(0.5, 0.5, "n/a", ha="center", va="center",
                    color="#9ca3af", transform=ax.transAxes)
        ax.set_title(f"Layer #{li}")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("step"); ax.set_ylabel("ROUGE-L")
        ax.grid(True, ls=":", alpha=0.4)
    for j in range(len(keys), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

_DISCOURSE_HIGHLIGHT_COLOR = "#f97316"

_LATEX_ESCAPE = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                 "_": r"\_", "{": r"\{", "}": r"\}",
                 "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                 "\\": r"\textbackslash{}"}

def _latex_escape(s: str) -> str:
    return "".join(_LATEX_ESCAPE.get(ch, ch) for ch in s)

def _attn_latex_code(tokens: list[str], weights: np.ndarray,
                     max_alpha: float = 0.85, thresh: float = 0.02) -> str:
    out = []
    for tok, w in zip(tokens, weights):
        t = _latex_escape(tok)
        wv = float(w) if (w is not None and w == w) else 0.0
        if wv <= thresh:
            out.append(t)
        else:
            pct = int(round(max_alpha * wv * 100))
            out.append(f"\\attn{{{max(1, min(100, pct))}}}{{{t}}}")
    return " ".join(out)

def _attn_latex_preamble(color: str) -> str:
    r, g, b = _rgb_255(color)
    return ("% All definitions are local to this tikzpicture.\n"
            f"\\definecolor{{attnorange}}{{RGB}}{{{r},{g},{b}}}\n"
            "\\setlength{\\fboxsep}{0.35pt}\n"
            "% HTML opacity is mapped to the corresponding xcolor percentage.\n"
            "\\def\\attn#1#2{%\n"
            "    \\colorbox{attnorange!#1}{\\strut #2}%\n"
            "}")

_NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven",
              "eight", "nine", "ten", "eleven", "twelve", "thirteen",
              "fourteen", "fifteen"]

def _num_word(n: int) -> str:
    return _NUM_WORDS[n] if 0 <= n < len(_NUM_WORDS) else str(n)

INDICATOR_NAMES: dict[str, str] = {
    "I1_distress":              "Distress",
    "I2_functional_disruption": "Functional disruption",
    "I3_alienation":            "Alienation",
}

@torch.no_grad()
def plot_query_projections(model, path: "Path") -> None:
    if not hasattr(model, "indicator_queries"):
        return
    q = model.indicator_queries.detach().cpu().numpy()
    Nq, D = q.shape

    if D < 2 or Nq < 2:
        print(f"[plot_query_projections] skipped (N_q={Nq}, hidden={D}; "
              f"need >= 2 of each)")
        return
    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
    except Exception as exc:
        print(f"[plot_query_projections] skipped ({exc})")
        return
    pca = PCA(n_components=2, random_state=42).fit(q)
    xy_pca = pca.transform(q)
    ev = pca.explained_variance_ratio_
    panels = [(xy_pca, "PCA",
               f"explained var: {ev[0]*100:.1f}% + {ev[1]*100:.1f}% "
               f"= {(ev[0]+ev[1])*100:.1f}%")]

    if Nq >= 3:
        perp = min(30, Nq - 1)
        tsne_kwargs = dict(n_components=2, init="pca",
                            learning_rate="auto", random_state=42,
                            perplexity=perp)
        try:
            tsne = TSNE(**tsne_kwargs, max_iter=1500)
        except TypeError:
            tsne = TSNE(**tsne_kwargs, n_iter=1500)
        panels.append((tsne.fit_transform(q), "t-SNE",
                       f"perplexity={perp}, seed=42"))

    ncols = len(panels)
    fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 6), dpi=110,
                             squeeze=False)
    for ax, (xy, title, subtitle) in zip(axes[0], panels):
        for i, ind in enumerate(INDICATORS):
            if i >= Nq: break
            color = INDICATOR_COLORS.get(ind, "#374151")
            name = INDICATOR_NAMES.get(ind, ind)
            ax.scatter(xy[i, 0], xy[i, 1], s=180, c=color,
                        edgecolors="white", linewidths=1.4, zorder=3)
            ax.annotate(name, (xy[i, 0], xy[i, 1]),
                         xytext=(8, 4), textcoords="offset points",
                         fontsize=10, color=color, zorder=4)
        ax.set_title(f"{title}\n{subtitle}", fontsize=10)
        ax.set_xlabel(f"{title} dim 1"); ax.set_ylabel(f"{title} dim 2")
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(f"Learned indicator queries  "
                  f"(hidden={D}, N_q={Nq})",
                  fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

_SPECIAL_TOKENS = {
    "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]",
    "<s>", "</s>", "<pad>", "<unk>", "<mask>",
    "<|endoftext|>", "<|bos|>", "<|eos|>",
}

def _is_special_token(t: str) -> bool:
    if t in _SPECIAL_TOKENS:
        return True
    return t.startswith("[") and t.endswith("]") and t.strip("[]").isupper()

import re as _re

def _normalise_attention(attn: np.ndarray,
                          low_pct: float = 40.0,
                          high_pct: float = 95.0,
                          ref: np.ndarray | None = None) -> np.ndarray:
    a = np.asarray(attn, dtype=float)
    if a.size == 0:
        return a
    src = np.asarray(ref, dtype=float) if ref is not None else a
    if src.size == 0:
        return np.zeros_like(a)
    lo, hi = np.percentile(src, [low_pct, high_pct])
    if hi <= lo:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)

_DEFAULT_HIGHLIGHT_COLOR = "#8b5cf6"

INDICATOR_COLORS: dict[str, str] = {
    "I1_distress":              "#dc2626",
    "I2_functional_disruption": "#2563eb",
    "I3_alienation":            "#ca8a04",
}

def _rgb_255(color: str) -> tuple[int, int, int]:
    r, g, b = to_rgb(color)
    return int(round(r * 255)), int(round(g * 255)), int(round(b * 255))

def _highlight_span(display: str, weight: float, rgb: tuple[int, int, int],
                     min_alpha: float = 0.0, max_alpha: float = 0.85) -> str:
    safe = html.escape(display)
    if weight <= 0.02:
        return f'<span style="padding:1px 2px;border-radius:2px">{safe}</span>'
    alpha = min_alpha + (max_alpha - min_alpha) * float(weight)
    r, g, b = rgb
    return (f'<span style="background-color:rgba({r},{g},{b},{alpha:.2f});'
            f'padding:1px 2px;border-radius:2px">{safe}</span>')

def _gpt2_char_to_byte() -> dict[str, int]:
    bs = (list(range(ord("!"), ord("~") + 1)) +
          list(range(ord("¡"), ord("¬") + 1)) +
          list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

_GPT2_CHAR_TO_BYTE = _gpt2_char_to_byte()

def _overlay_html(raw_tokens: list[str], attn: np.ndarray,
                  highlight_color: str = _DEFAULT_HIGHLIGHT_COLOR,
                  ref: np.ndarray | None = None,
                  binary: bool = False) -> str:
    if binary:
        a_norm = (np.asarray(attn, dtype=float) > 0.5).astype(float)
    else:
        a_norm = _normalise_attention(np.asarray(attn, dtype=float), ref=ref)
    rgb = _rgb_255(highlight_color)

    style = "bert"
    for t in raw_tokens:
        if t.startswith("Ġ"):
            style = "gpt2"
            break
        if t.startswith("##"):
            style = "bert"
            break

    parts: list[str] = []

    if style == "gpt2":
        import codecs
        dec = codecs.getincrementaldecoder("utf-8")("replace")
        for tok, w in zip(raw_tokens, a_norm):
            if _is_special_token(tok):
                continue
            try:
                raw = bytes(_GPT2_CHAR_TO_BYTE[c] for c in tok)
            except KeyError:
                raw = tok.encode("utf-8", "replace")
            display = dec.decode(raw)
            if not display:
                continue
            for k, seg in enumerate(display.split("\n")):
                if k > 0:
                    parts.append("<br>")
                if seg:
                    parts.append(_highlight_span(seg, float(w), rgb))
        return "".join(parts) or "&nbsp;"

    for i, (tok, w) in enumerate(zip(raw_tokens, a_norm)):
        if _is_special_token(tok):
            continue
        if tok.startswith("##"):
            display = tok[2:]; sep = ""
        else:
            display = tok
            sep = " " if parts else ""

        span = _highlight_span(display, float(w), rgb)
        parts.append(sep + span)

    return "".join(parts) or "&nbsp;"

def _score_table_html(scores: np.ndarray, ord_targets: np.ndarray,
                      pred_class: np.ndarray, indicators=None) -> str:
    ind_ids = list(indicators) if indicators else list(INDICATORS)
    rows = []
    for i, ind in enumerate(ind_ids):
        gt = int(scores[i])
        p = int(pred_class[i])
        ol_bits = ", ".join(str(int(x)) for x in ord_targets[i])
        pred_cls = "correct" if gt == p else "wrong"
        rows.append(
            f"<tr>"
            f"<td>{html.escape(ind.split('_')[0])}</td>"
            f"<td>{html.escape(INDICATOR_NAMES.get(ind, ind))}</td>"
            f"<td>{gt}</td>"
            f"<td>({ol_bits})</td>"
            f'<td class="{pred_cls}">{p}</td>'
            f"</tr>"
        )
    return (
        "<table>"
        "<thead><tr>"
        "<th>Indicator</th><th>Indicator name</th>"
        "<th>Annotated Score</th><th>Ordinal Labels</th>"
        "<th>Predictions</th>"
        "</tr></thead>"
        f'<tbody>{"".join(rows)}</tbody>'
        "</table>"
    )

_HTML_STYLE = """
<style>
  :root { --hi: #8b5cf6; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI',
                     Roboto, sans-serif; max-width: 980px;
         margin: 40px auto; padding: 0 24px; color: #1f2937; }
  h1 { font-size: 22px; margin-bottom: 6px; }
  .subtitle { color: #6b7280; font-size: 13px; margin-bottom: 30px; }
  section.sample { border-top: 3px solid #e5e7eb; padding-top: 22px;
                   margin-top: 40px; }
  h2 { font-size: 17px; margin: 6px 0 14px; }
  h3 { font-size: 13px; text-transform: uppercase; letter-spacing: .04em;
       color: #6b7280; margin: 18px 0 8px; }
  .relevant   { color: #059669; font-size: 12px; font-weight: normal;
                margin-left: 8px; }
  .irrelevant { color: #6b7280; font-size: 12px; font-weight: normal;
                margin-left: 8px; }
  code { font-family: 'SFMono-Regular', Menlo, monospace; font-size: 12px;
         background: #f3f4f6; padding: 1px 5px; border-radius: 3px; }
  .prose { font-family: Georgia, 'Times New Roman', serif; font-size: 14px;
           line-height: 1.55; background: #fafafa; padding: 12px 14px;
           border-radius: 4px; border-left: 3px solid #d1d5db; }
  table { border-collapse: collapse; margin: 6px 0 12px; font-size: 13px; }
  th { background: #34495e; color: #ffffff; padding: 7px 12px;
       text-align: left; font-weight: 600; }
  td { padding: 6px 12px; border-bottom: 1px solid #e5e7eb; }
  td.correct { background: #e8f6f2; }
  td.wrong   { background: #fdedec; }
  .overlay { margin: 12px 0; padding: 10px 14px; background: #ffffff;
             border-left: 3px solid var(--hi); border-radius: 3px; }
  .overlay b { font-size: 13px; color: #111827; }
  .overlay .meta { color: #6b7280; font-size: 12px; margin-left: 6px; }
  .overlay p.tokens { font-family: Georgia, 'Times New Roman', serif;
                      font-size: 14px; line-height: 1.85;
                      margin: 2px 0 0; word-spacing: 1px; }
  .attn-row { display: grid; grid-template-columns: 90px 1fr;
              column-gap: 12px; align-items: baseline;
              margin: 6px 0; }
  .attn-tag { font-size: 11px; color: #6b7280;
              font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI',
                           Roboto, sans-serif;
              text-transform: uppercase; letter-spacing: 0.06em;
              padding-top: 2px; text-align: right;
              border-right: 1px dashed #e5e7eb; padding-right: 10px; }
</style>
"""
