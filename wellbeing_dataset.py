from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import ijson
import torch
from torch.utils.data import Dataset


INDICATORS: list[str] = [
    "I1_distress",
    "I2_functional_disruption",
    "I3_alienation",
]


def parse_indicators(spec: str | list[str] | None) -> list[str]:
    if spec is None:
        return list(INDICATORS)
    if isinstance(spec, str):
        s = spec.strip()
        if s == "" or s.lower() == "all":
            return list(INDICATORS)
        wanted = [p for p in re.split(r"[,\s]+", s) if p]
    else:
        wanted = list(spec)
    unknown = [w for w in wanted if w not in INDICATORS]
    if unknown:
        raise ValueError(
            f"unknown indicator(s) {unknown}; valid ids are {INDICATORS} "
            f"(or 'all').")
    return [ind for ind in INDICATORS if ind in set(wanted)]


def _valid_cue_spans(raw) -> list[list[int]]:
    out: list[list[int]] = []
    if not isinstance(raw, list):
        return out
    for c in raw:
        if (isinstance(c, (list, tuple)) and len(c) == 2
                and isinstance(c[0], int) and not isinstance(c[0], bool)
                and isinstance(c[1], int) and not isinstance(c[1], bool)
                and c[0] >= 0 and c[1] >= 1):
            out.append([int(c[0]), int(c[1])])
    return out


class WellbeingDataset(Dataset):

    def __init__(
        self,
        dataset: str,
        tokenizer,
        max_length: int = 200,
        root: str | Path | None = None,
        annotators: list[str] | None = None,
        indicators: str | list[str] | None = None,
        annotations_root: str | Path | None = None,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.indicators = parse_indicators(indicators)

        project = Path(__file__).resolve().parent
        annotated_dir = (project / "dataset_annotated" if annotations_root is None
                         else Path(annotations_root)) / dataset
        if root is None:
            compiled_path = (project / "dataset_derived" / dataset
                              / f"digieire_wellbeing_dataset_{dataset}.json")
        else:
            compiled_path = (Path(root)
                              / f"digieire_wellbeing_dataset_{dataset}.json")

        annot_files = sorted(annotated_dir.glob(
            f"digieire_wellbeing_dataset_{dataset}_*_annotated.json"))
        if not annot_files:
            raise RuntimeError(
                f"no annotated JSONs found in {annotated_dir}\n"
                f"  looking for: digieire_wellbeing_dataset_{dataset}_"
                f"*_annotated.json")

        allowlist: set[str] | None
        if annotators is None or len(annotators) == 0:
            allowlist = None
            print(f"[dataset {dataset}] annotator filter: ALL "
                  f"({len(annot_files)} file(s) discovered)")
        else:
            allowlist = {str(a).strip() for a in annotators
                          if str(a).strip()}
            print(f"[dataset {dataset}] annotator filter: "
                  f"{sorted(allowlist)}  "
                  f"({len(annot_files)} file(s) discovered before filter)")
        matched_annotators: set[str] = set()

        merged: list[dict[str, Any]] = []
        per_annotator_counts: dict[str, int] = {}
        want_ids: set[str] = set()
        for fpath in annot_files:
            with fpath.open() as f:
                blob = json.load(f)
            ann_name = ((blob.get("metadata") or {}).get("annotator")
                         or fpath.stem)
            if allowlist is not None and ann_name not in allowlist:
                print(f"[dataset {dataset}]   skipped annotator "
                      f"{ann_name!r} (not in --dataset_annotators)")
                continue
            matched_annotators.add(ann_name)
            recs = blob.get("records", []) or []
            per_annotator_counts[ann_name] = len(recs)
            for r in recs:
                pid = str(r.get("id"))
                if not pid:
                    continue
                merged.append((pid, ann_name, r))
                want_ids.add(pid)

        if allowlist is not None:
            missing = sorted(allowlist - matched_annotators)
            if missing:
                print(f"[dataset {dataset}] WARNING: requested "
                      f"annotator(s) {missing} not found in any file "
                      f"under {annotated_dir} -- ignored.")
            if not merged:
                raise RuntimeError(
                    f"no records left after --dataset_annotators filter "
                    f"({sorted(allowlist)}) in {annotated_dir}. "
                    "Check spelling or drop the filter to load all "
                    "annotators.")

        import hashlib
        _key = hashlib.md5(
            ("\n".join(sorted(want_ids))).encode("utf-8")).hexdigest()[:16]
        _cache_dir = project / "cache" / "id_text"
        _cache_path = _cache_dir / f"{dataset}_{_key}.json"
        id_to_text: dict[str, str] = {}
        if _cache_path.exists():
            try:
                id_to_text = {str(k): v for k, v in
                              json.loads(_cache_path.read_text()).items()}
            except Exception:
                id_to_text = {}
        if not id_to_text:
            with compiled_path.open("rb") as f:
                for post in ijson.items(f, "item"):
                    pid = str(post.get("id"))
                    if pid in want_ids and post.get("text"):
                        id_to_text[pid] = post["text"]
                    if len(id_to_text) >= len(want_ids):
                        break
            try:
                _cache_dir.mkdir(parents=True, exist_ok=True)
                _cache_path.write_text(json.dumps(id_to_text, ensure_ascii=False))
            except Exception:
                pass

        self.items: list[dict[str, Any]] = []
        n_dropped = 0
        for pid, ann_name, rec in merged:
            text = id_to_text.get(pid)
            if not text:
                n_dropped += 1
                continue
            scores = {ind: int(rec["scores"][ind]["score"])
                      for ind in self.indicators}
            cues = {ind: _valid_cue_spans((rec["scores"].get(ind) or {}).get("cues"))
                    for ind in self.indicators}
            self.items.append({
                "id":             f"{pid}#{ann_name}",
                "post_id":        pid,
                "annotator":      ann_name,
                "text":           text,
                "flood_relevant": bool(rec.get("flood_relevant", False)),
                "scores":         scores,
                "cues":           cues,
            })

        n_rel = sum(1 for it in self.items if it["flood_relevant"])
        n_irr = len(self.items) - n_rel
        n_with_cues = sum(
            1 for it in self.items
            if any(it.get("cues", {}).get(ind) for ind in self.indicators))
        print(f"[dataset {dataset}] cue supervision: {n_with_cues}/"
              f"{len(self.items)} row(s) carry >=1 annotator cue span "
              f"(rows with no cues contribute no cue/RL signal)")
        print(f"[dataset {dataset}] merged {len(annot_files)} annotator file(s), "
              f"{len(self.items)} annotated rows total "
              f"(relevant={n_rel}, irrelevant={n_irr}"
              + (f", dropped {n_dropped} missing-text" if n_dropped else "")
              + ")")
        for ann, c in sorted(per_annotator_counts.items(),
                              key=lambda kv: -kv[1]):
            print(f"[dataset {dataset}]   annotator {ann:<20s} {c:>5,d} records")

        eps = 1e-6
        if not self.items:
            self.threshold_weights = torch.full((3,), 1.0 / 3.0,
                                                 dtype=torch.float)
            self.threshold_pos_freq = torch.zeros(3, dtype=torch.float)
        else:
            score_matrix = torch.tensor(
                [[it["scores"][ind] for ind in self.indicators]
                 for it in self.items],
                dtype=torch.long,
            )
            pos_freq = torch.stack([
                (score_matrix > 0).float().mean(),
                (score_matrix > 1).float().mean(),
                (score_matrix > 2).float().mean(),
            ])
            w = 1.0 / (pos_freq + eps)
            w = w / w.sum().clamp(min=eps)
            self.threshold_pos_freq = pos_freq
            self.threshold_weights = w

        print(f"[dataset {dataset}] whole-set positive-rate   "
              f"P(y>0)={self.threshold_pos_freq[0].item():.4f}  "
              f"P(y>1)={self.threshold_pos_freq[1].item():.4f}  "
              f"P(y>2)={self.threshold_pos_freq[2].item():.4f} "
              f"(informational; training re-derives weights from the "
              f"train split only)")

    def __len__(self) -> int:
        return len(self.items)

    @staticmethod
    def _cue_char_spans(text: str, cue_spans: list) -> list[tuple[int, int]]:
        if not cue_spans:
            return []
        words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        n = len(words)
        out: list[tuple[int, int]] = []
        for c in cue_spans:
            if not (isinstance(c, (list, tuple)) and len(c) == 2):
                continue
            loc, length = c[0], c[1]
            if not (isinstance(loc, int) and isinstance(length, int)):
                continue
            if isinstance(loc, bool) or isinstance(length, bool):
                continue
            if loc < 0 or length < 1 or loc >= n:
                continue
            end = min(loc + length, n)
            out.append((words[loc][0], words[end - 1][1]))
        return out

    def _cue_targets(self, text: str, offsets, cues: dict[str, list]):
        L = offsets.size(0)
        tgt = torch.zeros(len(self.indicators), L, dtype=torch.float)
        for i, ind in enumerate(self.indicators):
            spans = self._cue_char_spans(text, cues.get(ind, []))
            if not spans:
                continue
            for j in range(L):
                s = int(offsets[j, 0]); e = int(offsets[j, 1])
                if e <= s:
                    continue
                for (cs, ce) in spans:
                    if s < ce and cs < e:
                        tgt[i, j] = 1.0
                        break
        return tgt

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]

        enc = self.tokenizer(
            item["text"],
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        attention_mask = enc["attention_mask"].squeeze(0)
        offsets = enc["offset_mapping"].squeeze(0)

        cue_targets = self._cue_targets(item["text"], offsets,
                                        item.get("cues", {}))

        scores = torch.tensor(
            [item["scores"][ind] for ind in self.indicators], dtype=torch.long,
        )

        ordinal_targets = torch.stack([
            (scores > 0).float(),
            (scores > 1).float(),
            (scores > 2).float(),
        ], dim=-1)

        return {
            "input_ids":        input_ids,
            "attention_mask":   attention_mask,
            "scores":           scores,
            "ordinal_targets":  ordinal_targets,
            "cue_targets":      cue_targets,
            "flood_relevant":   torch.tensor(float(item["flood_relevant"])),
            "id":               item["id"],
            "post_id":          item["post_id"],
            "text":             item["text"],
        }


def wellbeing_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    keys_tensor = ("input_ids", "attention_mask", "scores",
                   "ordinal_targets", "cue_targets", "flood_relevant")
    for k in keys_tensor:
        out[k] = torch.stack([b[k] for b in batch])
    out["id"] = [b["id"] for b in batch]
    out["post_id"] = [b["post_id"] for b in batch]
    out["text"] = [b["text"] for b in batch]
    return out
