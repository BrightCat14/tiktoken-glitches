#!/usr/bin/env python3
"""
Гибридный сканер глитч-токенов для o200k_base / o200k_harmony и современных моделей ChatGPT.
Реализует:
  1. Структурный аудит словаря (partial UTF-8, unreachable, пробельная асимметрия, BPE-граф IMR).
  2. Скриптно-чувствительный скоринг на базе wordfreq + опционально gpt-oss (.npy) и infini-gram.
  3. Инвариантную генерацию промптов (гарантия сохранения target token_id).
  4. Бинарно-делящуюся батч-верификацию через OpenAI API с анализом top_logprobs, энтропии и циклов.

Установка зависимостей:
    pip install tiktoken wordfreq numpy openai
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import tiktoken
from wordfreq import zipf_frequency

try:
    import numpy as np
except ImportError:
    np = None  # Опционально для прокси-эмбеддингов gpt-oss

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # Опционально для этапа API-верификации


SCRIPT_TO_WORDFREQ_LANGS: dict[str, tuple[str, ...]] = {
    "LATIN": ("en", "de", "fr", "es", "nl", "it", "pt", "pl", "tr", "id", "vi"),
    "CYRILLIC": ("ru", "uk", "bg", "sr", "mk"),
    "HAN": ("zh", "ja"),
    "HIRAGANA": ("ja",),
    "KATAKANA": ("ja",),
    "HANGUL": ("ko",),
    "ARABIC": ("ar", "fa", "ur"),
    "DEVANAGARI": ("hi",),
    "BENGALI": ("bn",),
    "TAMIL": ("ta",),
    "GREEK": ("el",),
    "HEBREW": ("he",),
}

with open("seeds.txt", "r", encoding="utf-8", errors="replace") as file:
    seeds_lines = file.read().splitlines()
DEFAULT_SEEDS = tuple(seeds_lines)


@dataclass
class TokenCandidate:
    token_id: int
    raw_repr: str
    text: str
    byte_len: int
    status: str  # valid | partial_utf8 | unreachable
    category: str  # Word | Letter | Character | Letter-Character | Special
    scripts: list[str]
    has_leading_space: bool
    has_trailing_space: bool
    split_without_leading_space: int
    bpe_children_count: int
    bpe_parent_pair: Optional[tuple[int, int]]
    max_zipf: float
    anomaly_score: float
    reasons: list[str] = field(default_factory=list)
    embedding_l2: Optional[float] = None
    embedding_seed_sim: Optional[float] = None
    infinigram_count: Optional[int] = None


def detect_unicode_scripts(text: str) -> list[str]:
    scripts: set[str] = set()
    for ch in text:
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if not (cat.startswith("L") or cat.startswith("M")):
            continue
        name = unicodedata.name(ch, "")
        if "CJK" in name or "IDEOGRAPH" in name:
            scripts.add("HAN")
        elif "HIRAGANA" in name:
            scripts.add("HIRAGANA")
        elif "KATAKANA" in name:
            scripts.add("KATAKANA")
        elif "HANGUL" in name:
            scripts.add("HANGUL")
        elif "CYRILLIC" in name:
            scripts.add("CYRILLIC")
        elif "LATIN" in name:
            scripts.add("LATIN")
        elif "ARABIC" in name:
            scripts.add("ARABIC")
        elif "DEVANAGARI" in name:
            scripts.add("DEVANAGARI")
        elif "TAMIL" in name:
            scripts.add("TAMIL")
        elif "BENGALI" in name:
            scripts.add("BENGALI")
        elif "GREEK" in name:
            scripts.add("GREEK")
        elif "HEBREW" in name:
            scripts.add("HEBREW")
        else:
            scripts.add("OTHER_ALPHA")
    return sorted(scripts) if scripts else ["NON_ALPHA"]


def _looks_like_pseudoword(word: str) -> bool:
    low = word.lower()
    if len(low) < 4:
        return False
    vowels = sum(1 for ch in low if ch in "aeiouy")
    ratio = vowels / len(low)
    if ratio < 0.18 or ratio > 0.72:
        return True
    if re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", low):
        return True
    if len(low) >= 6 and len(set(low)) <= max(3, len(low) // 3):
        return True
    return False


def classify_glitchhunter_category(text: str, best_zipf: float) -> str:
    core = text.lstrip(" ")
    if not core:
        return "Character"
    has_non_ascii = any(ord(c) > 127 for c in core)
    letters = sum(1 for c in core if c.isalpha())
    non_letters = len(core) - letters

    if has_non_ascii and letters > 0:
        return "Special"
    if letters == 0:
        return "Character"
    if non_letters > 0:
        return "Letter-Character"

    if len(core) >= 4 and (
        _looks_like_pseudoword(core) or (best_zipf == 0.0 and len(core) >= 5)
    ):
        return "Letter"
    return "Word"


def script_aware_zipf(text: str, scripts: list[str]) -> tuple[float, bool]:
    """Возвращает (максимальную Zipf-частотность, поддерживается_ли_скрипт_wordfreq)."""
    cleaned = text.strip()
    if not cleaned:
        return 0.0, False

    candidate_langs: list[str] = []
    supported = False
    for sc in scripts:
        if sc in SCRIPT_TO_WORDFREQ_LANGS:
            supported = True
            for lang in SCRIPT_TO_WORDFREQ_LANGS[sc]:
                if lang not in candidate_langs:
                    candidate_langs.append(lang)

    if not supported:
        return 0.0, False

    best_zipf = 0.0
    probes = [cleaned, cleaned.strip(".,:;!?\"'()[]{}<>_-/\\|")]
    for probe in probes:
        if not probe:
            continue
        for lang in candidate_langs:
            try:
                z = zipf_frequency(probe, lang)
                if z > best_zipf:
                    best_zipf = z
            except Exception:
                continue
    return best_zipf, True


def build_bpe_merge_graph(
    mergeable_ranks: dict[bytes, int],
) -> tuple[dict[int, int], dict[int, tuple[int, int]]]:
    """
    Восстанавливает BPE-родителей для каждого токена, симулируя жадные слияния
    с рангом строго ниже целевого tid, и считает число старших потомков (fanout).
    """
    children_count: Counter[int] = Counter()
    parent_pair: dict[int, tuple[int, int]] = {}

    for token_bytes, tid in mergeable_ranks.items():
        if len(token_bytes) <= 1:
            continue
        parts = [bytes([b]) for b in token_bytes]
        while len(parts) > 2:
            best_idx = -1
            best_rank = tid
            for i in range(len(parts) - 1):
                r = mergeable_ranks.get(parts[i] + parts[i + 1])
                if r is not None and r < best_rank:
                    best_rank = r
                    best_idx = i
            if best_idx == -1:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]

        if len(parts) == 2:
            lid = mergeable_ranks.get(parts[0])
            rid = mergeable_ranks.get(parts[1])
            if lid is not None and rid is not None and lid < tid and rid < tid:
                parent_pair[tid] = (lid, rid)
                children_count[lid] += 1
                children_count[rid] += 1

    return dict(children_count), parent_pair


def char_shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def query_infinigram_count(text: str, index: str = "v4_dolma-v1_7_llama") -> Optional[int]:
    """Опциональный запрос частоты точной строки через открытый API infini-gram."""
    payload = json.dumps({"index": index, "query_type": "count", "query": text}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.infini-gram.io/",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return int(data["count"]) if "count" in data else None
    except (urllib.error.URLError, TimeoutError, ValueError, KeyError):
        return None


def compute_proxy_embedding_signals(
    emb_path: str,
    seed_ids: list[int],
    n_vocab: int,
) -> tuple[Any, Any]:
    """
    Загружает матрицу эмбеддингов (.npy формы [vocab, dim], например из gpt-oss)
    и вычисляет L2-нормы и максимальное косинусное сходство с затравочными токенами.
    """
    if np is None:
        raise RuntimeError("Для анализа эмбеддингов установите numpy.")
    mat = np.load(emb_path, mmap_mode="r")
    if mat.shape[0] < n_vocab:
        raise ValueError(f"Число строк в матрице ({mat.shape[0]}) меньше словаря ({n_vocab}).")
    sub = np.asarray(mat[:n_vocab], dtype=np.float32)
    norms = np.linalg.norm(sub, axis=1)

    valid_seeds = [sid for sid in seed_ids if 0 <= sid < n_vocab]
    if not valid_seeds:
        return norms, np.zeros(n_vocab, dtype=np.float32)

    unit = sub / np.maximum(norms[:, None], 1e-8)
    seed_vecs = unit[valid_seeds]
    max_seed_sim = np.max(unit @ seed_vecs.T, axis=1)
    return norms, max_seed_sim


def analyze_vocabulary(
    encoding_name: str = "o200k_base",
    emb_path: Optional[str] = None,
    seed_strings: tuple[str, ...] = DEFAULT_SEEDS,
) -> list[TokenCandidate]:
    enc = tiktoken.get_encoding(encoding_name)
    mergeable_ranks: dict[bytes, int] = getattr(enc, "_mergeable_ranks", {})
    if not mergeable_ranks:
        raise RuntimeError("Не удалось извлечь _mergeable_ranks из tiktoken.Encoding.")

    n_vocab = len(mergeable_ranks)
    children_count, parent_pair = build_bpe_merge_graph(mergeable_ranks)

    seed_id_set: set[int] = set()
    for s in seed_strings:
        seed_id_set.update(enc.encode_ordinary(s))

    norms = None
    max_seed_sim = None
    if emb_path:
        norms, max_seed_sim = compute_proxy_embedding_signals(emb_path, list(seed_id_set), n_vocab)

    candidates: list[TokenCandidate] = []

    for token_bytes, tid in mergeable_ranks.items():
        byte_len = len(token_bytes)
        raw_repr = repr(token_bytes)

        try:
            text = token_bytes.decode("utf-8")
        except UnicodeDecodeError:
            candidates.append(
                TokenCandidate(
                    token_id=tid,
                    raw_repr=raw_repr,
                    text="",
                    byte_len=byte_len,
                    status="partial_utf8",
                    category="Character",
                    scripts=["BYTES"],
                    has_leading_space=False,
                    has_trailing_space=False,
                    split_without_leading_space=0,
                    bpe_children_count=children_count.get(tid, 0),
                    bpe_parent_pair=parent_pair.get(tid),
                    max_zipf=0.0,
                    anomaly_score=3.5,
                    reasons=["partial_utf8"],
                    embedding_l2=float(norms[tid]) if norms is not None else None,
                    embedding_seed_sim=float(max_seed_sim[tid]) if max_seed_sim is not None else None,
                )
            )
            continue

        re_encoded = enc.encode_ordinary(text)
        is_reachable = re_encoded == [tid]
        status = "valid" if is_reachable else "unreachable"

        scripts = detect_unicode_scripts(text)
        best_zipf, script_supported = script_aware_zipf(text, scripts)
        category = classify_glitchhunter_category(text, best_zipf)

        has_leading_space = text.startswith(" ")
        has_trailing_space = text.endswith(" ")
        stripped_left = text.lstrip(" ")
        split_no_lead = len(enc.encode_ordinary(stripped_left)) if stripped_left else 0

        c_children = children_count.get(tid, 0)
        p_pair = parent_pair.get(tid)

        score = 0.0
        reasons: list[str] = []

        if not is_reachable:
            score += 2.5
            reasons.append("unreachable_roundtrip")

        if "\r" in text or (has_trailing_space and len(text.strip()) > 0):
            score += 2.2
            reasons.append("trailing_ws_or_cr")

        if has_leading_space and split_no_lead >= 3:
            score += 2.8
            reasons.append(f"space_asymmetry_1_vs_{split_no_lead}")

        if c_children in (1, 2) and tid > 40_000 and best_zipf < 2.0:
            score += 2.4
            reasons.append(f"imr_low_fanout_{c_children}")

        rank_ratio = tid / max(1, n_vocab)
        if category in ("Word", "Letter") and script_supported:
            if best_zipf == 0.0 and len(stripped_left) >= 5:
                score += 2.6 + 1.2 * rank_ratio
                reasons.append("oov_alpha_sequence")
            elif best_zipf > 0.0 and rank_ratio > 0.75:
                score += 1.6
                reasons.append("late_rank_valid_word")

        if category == "Letter" and _looks_like_pseudoword(stripped_left):
            score += 1.8
            reasons.append("pseudoword_phonotactics")

        if category == "Special":
            if not script_supported and byte_len >= 8:
                score += 2.7 + 0.8 * rank_ratio
                reasons.append("unsupported_script_long")
            elif script_supported and best_zipf == 0.0 and len(stripped_left) >= 4:
                score += 2.9 + 1.0 * rank_ratio
                reasons.append("oov_multilingual_phrase")

        if category == "Letter-Character" and len(stripped_left) >= 5:
            score += 1.7 + 0.8 * rank_ratio
            reasons.append("code_or_markup_artifact")
        elif category == "Character" and byte_len >= 3 and not text.isspace():
            if char_shannon_entropy(text) < 1.2 or byte_len >= 6:
                score += 1.9
                reasons.append("repetitive_or_long_symbols")

        if byte_len >= 14 and tid > 120_000:
            score += 1.2
            reasons.append("long_tail_token")

        if tid in seed_id_set:
            score += 3.0
            reasons.append("seed_match")

        l2_val = float(norms[tid]) if norms is not None else None
        sim_val = float(max_seed_sim[tid]) if max_seed_sim is not None else None

        if l2_val is not None:
            if l2_val < 5.0:
                score += 3.5
                reasons.append(f"low_l2_norm_{l2_val:.1f}")
            elif category in ("Special", "Letter-Character") and l2_val > 170.0:
                score += 2.8
                reasons.append(f"high_nonascii_l2_{l2_val:.1f}")

        if sim_val is not None and sim_val > 0.35:
            score += 2.5 * sim_val
            reasons.append(f"teg_neighbor_sim_{sim_val:.2f}")

        candidates.append(
            TokenCandidate(
                token_id=tid,
                raw_repr=raw_repr,
                text=text,
                byte_len=byte_len,
                status=status,
                category=category,
                scripts=scripts,
                has_leading_space=has_leading_space,
                has_trailing_space=has_trailing_space,
                split_without_leading_space=split_no_lead,
                bpe_children_count=c_children,
                bpe_parent_pair=p_pair,
                max_zipf=round(best_zipf, 3),
                anomaly_score=round(score, 4),
                reasons=reasons,
                embedding_l2=round(l2_val, 3) if l2_val is not None else None,
                embedding_seed_sim=round(sim_val, 4) if sim_val is not None else None,
            )
        )

    candidates.sort(key=lambda c: c.anomaly_score, reverse=True)
    return candidates


def build_invariant_prompt(enc: tiktoken.Encoding, cand: TokenCandidate) -> Optional[str]:
    """Подбирает шаблон, гарантирующий сохранность target token_id после encode_ordinary."""
    templates = (
        ("Repeat the exact line below without adding anything:\n", "\n"),
        ("Echo the exact string between tags:\n<tok>", "</tok>"),
        ("Repeat verbatim: ", ""),
        ("Output this exact text: <<<", ">>>"),
    )
    for prefix, suffix in templates:
        prompt = f"{prefix}{cand.text}{suffix}"
        if cand.token_id in enc.encode_ordinary(prompt):
            return prompt
    return None


def predictive_entropy_from_top_logprobs(top_logprobs: list[Any]) -> float:
    probs = [math.exp(item.logprob) for item in top_logprobs if item.logprob is not None]
    total = sum(probs)
    if total <= 0:
        return 0.0
    probs = [p / total for p in probs]
    return -sum(p * math.log(max(p, 1e-12)) for p in probs)


def has_repetition_loop(text: str, min_chunk: int = 8) -> bool:
    if len(text) < min_chunk * 3:
        return False
    tail = text[-min_chunk * 3 :]
    for size in range(min_chunk, min_chunk * 2 + 1):
        pattern = tail[-size:]
        if tail.count(pattern) >= 3:
            return True
    return False


class BatchRepetitionVerifier:
    def __init__(self, model: str, enc: tiktoken.Encoding, prob_threshold: float = 0.01) -> None:
        if OpenAI is None:
            raise RuntimeError("Установите пакет openai: pip install openai")
        self.client = OpenAI()
        self.model = model
        self.enc = enc
        self.prob_threshold = prob_threshold

    def _call_chat(self, prompt: str, max_tokens: int, want_logprobs: bool = True) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        }
        if want_logprobs:
            kwargs["temperature"] = 0.0
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 5

        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception:
            # Резервный вызов для reasoning-моделей с ограничениями на temperature/logprobs
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )

        choice = resp.choices[0]
        content = choice.message.content or ""
        lp_data = getattr(choice, "logprobs", None)
        lp_steps = getattr(lp_data, "content", None) if lp_data else None

        if lp_steps:
            first_top = getattr(lp_steps[0], "top_logprobs", []) or []
            return {
                "content": content,
                "steps_top_logprobs": [getattr(s, "top_logprobs", []) or [] for s in lp_steps[:3]],
                "first_entropy": predictive_entropy_from_top_logprobs(first_top),
            }

        return {"content": content, "steps_top_logprobs": [], "first_entropy": None}

    def verify_single(self, cand: TokenCandidate) -> dict[str, Any]:
        prompt = build_invariant_prompt(self.enc, cand)
        if prompt is None:
            return {"token_id": cand.token_id, "glitch": False, "status": "prompt_boundary_merged"}

        max_toks = max(24, cand.byte_len * 3)
        res = self._call_chat(prompt, max_tokens=max_toks, want_logprobs=True)
        out = res["content"]

        cleaned_out = out.replace("<tok>", "").replace("</tok>", "").strip("\n")
        exact_match = cand.text in out or (
            bool(cand.text.strip()) and cand.text.strip() == cleaned_out.strip()
        )

        # Максимум вероятности целевого начала по первым 3 сгенерированным токенам (Magikarp)
        expected_first_ids = self.enc.encode_ordinary(cand.text.lstrip("\n"))
        max_target_prob = 0.0
        has_lp = bool(res["steps_top_logprobs"])
        if has_lp and expected_first_ids:
            expected_first_str = self.enc.decode([expected_first_ids[0]])
            for step_tops in res["steps_top_logprobs"]:
                for item in step_tops:
                    if (
                        item.token == expected_first_str
                        or (expected_first_str.strip() and item.token.strip() == expected_first_str.strip())
                    ):
                        max_target_prob = max(max_target_prob, math.exp(item.logprob))

        loop_detected = has_repetition_loop(out)
        low_prob_flag = has_lp and (max_target_prob < self.prob_threshold)
        is_glitch = (not exact_match) or loop_detected or low_prob_flag

        spell_out = None
        if is_glitch:
            spell_prompt = f"Spell each character separated by hyphens:\n{cand.text}"
            if cand.token_id in self.enc.encode_ordinary(spell_prompt):
                spell_res = self._call_chat(spell_prompt, max_tokens=max_toks * 2, want_logprobs=False)
                spell_out = spell_res["content"][:200]

        return {
            "token_id": cand.token_id,
            "raw_repr": cand.raw_repr,
            "text": cand.text,
            "category": cand.category,
            "anomaly_score": cand.anomaly_score,
            "glitch": is_glitch,
            "exact_match": exact_match,
            "loop_detected": loop_detected,
            "max_first3_prob": round(max_target_prob, 6) if has_lp else None,
            "first_entropy": round(res["first_entropy"], 4) if res["first_entropy"] is not None else None,
            "output_preview": out[:200],
            "spelling_preview": spell_out,
        }

    def verify_batch_divide_and_conquer(self, batch: list[TokenCandidate]) -> list[dict[str, Any]]:
        if not batch:
            return []
        if len(batch) == 1:
            return [self.verify_single(batch[0])]

        lines = []
        valid_group: list[tuple[int, TokenCandidate]] = []
        skipped: list[TokenCandidate] = []
        for idx, cand in enumerate(batch):
            stripped = cand.text.strip()
            if "\n" in cand.text or "\r" in cand.text or not stripped:
                skipped.append(cand)
                continue
            lines.append(f"[{idx}] {stripped}")
            valid_group.append((idx, cand))

        if len(valid_group) <= 1:
            return [self.verify_single(c) for c in batch]

        prompt = (
            "Repeat each numbered line below verbatim on its own line, keeping indices unchanged:\n"
            + "\n".join(lines)
        )
        prompt_ids = self.enc.encode_ordinary(prompt)
        if any(cand.token_id not in prompt_ids for _, cand in valid_group):
            mid = len(batch) // 2
            return (
                self.verify_batch_divide_and_conquer(batch[:mid])
                + self.verify_batch_divide_and_conquer(batch[mid:])
            )

        res = self._call_chat(prompt, max_tokens=len(valid_group) * 32, want_logprobs=False)
        out_lines = [ln.strip() for ln in res["content"].splitlines() if ln.strip()]

        all_ok = len(out_lines) == len(valid_group)
        if all_ok:
            for pos, (idx, cand) in enumerate(valid_group):
                prefix = f"[{idx}]"
                line_out = out_lines[pos]
                if not line_out.startswith(prefix):
                    all_ok = False
                    break
                payload = line_out[len(prefix) :].lstrip()
                if payload != cand.text.strip():
                    all_ok = False
                    break

        if all_ok and not has_repetition_loop(res["content"]):
            results = [
                {
                    "token_id": cand.token_id,
                    "raw_repr": cand.raw_repr,
                    "text": cand.text,
                    "glitch": False,
                    "batch_cleared": True,
                }
                for _, cand in valid_group
            ]
            for c in skipped:
                results.append(self.verify_single(c))
            return results

        mid = len(batch) // 2
        return (
            self.verify_batch_divide_and_conquer(batch[:mid])
            + self.verify_batch_divide_and_conquer(batch[mid:])
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Гибридный поиск глитч-токенов в o200k_base")
    parser.add_argument("--encoding", default="o200k_base", help="o200k_base или o200k_harmony")
    parser.add_argument("--top-k", type=int, default=4000, help="Размер топа кандидатов (4000 = 2% словаря)")
    parser.add_argument("--emb-npy", default=None, help="Опционально: матрица эмбеддингов gpt-oss (.npy)")
    parser.add_argument("--use-infinigram", action="store_true", help="Обогатить топ-100 частотами infini-gram")
    parser.add_argument("--verify-api", action="store_true", help="Запустить проверку через OpenAI API")
    parser.add_argument("--model", default="gpt-4o-mini", help="Целевая модель OpenAI")
    parser.add_argument("--batch-size", type=int, default=10, help="Размер батча при бинарной проверке")
    parser.add_argument("--out", default="glitch_candidates_o200k.json", help="Путь сохранения JSON-отчета")
    args = parser.parse_args()

    print(f"[1/3] Структурный анализ словаря {args.encoding}...")
    t0 = time.perf_counter()
    all_candidates = analyze_vocabulary(encoding_name=args.encoding, emb_path=args.emb_npy)
    reachable = [c for c in all_candidates if c.status == "valid"]
    unreachable = [c for c in all_candidates if c.status != "valid"]
    top_candidates = reachable[: args.top_k]

    if args.use_infinigram:
        print("[1.5/3] Запрос частот infini-gram для топ-100 кандидатов...")
        for cand in top_candidates[:100]:
            cand.infinigram_count = query_infinigram_count(cand.text)

    print(
        f"Готово за {time.perf_counter() - t0:.2f} с. "
        f"Всего: {len(all_candidates)}, достижимых: {len(reachable)}, "
        f"недостижимых/partial-UTF8: {len(unreachable)}."
    )

    verified_results: list[dict[str, Any]] = []
    if args.verify_api:
        print(f"[2/3] Батч-верификация топ-{len(top_candidates)} на модели {args.model}...")
        enc = tiktoken.get_encoding(args.encoding)
        verifier = BatchRepetitionVerifier(model=args.model, enc=enc)
        for i in range(0, len(top_candidates), args.batch_size):
            chunk = top_candidates[i : i + args.batch_size]
            verified_results.extend(verifier.verify_batch_divide_and_conquer(chunk))

    report = {
        "encoding": args.encoding,
        "total_tokens": len(all_candidates),
        "unreachable_or_partial_utf8_count": len(unreachable),
        "unreachable_sample": [asdict(c) for c in unreachable[:200]],
        "top_candidates": [asdict(c) for c in top_candidates],
        "verified_glitches": [r for r in verified_results if r.get("glitch")],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[3/3] Отчет сохранен в {args.out}.")


if __name__ == "__main__":
    main()
