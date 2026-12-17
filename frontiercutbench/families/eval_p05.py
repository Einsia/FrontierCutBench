"""Unified evaluator for P05 (L2 Interview Fine Cut, 30 tasks) in FrontierCutBench.

Formula (no floor on editing multiplier):
  - Core delivery gate failed -> 0.00
  - chapter_covs = [mean(credit[verdict[qid]] for qid in ch) for ch in required_by_chapter]
  - coverage = mean(chapter_covs)
  - weak = min(chapter_covs)
  - ceiling = 40.0 if any verdict (including optional Q12) == 'distorted' else 100.0
  - dur_ded = 2 * ceil(over_seconds / 10) outside contract["duration_range_s"]
  - inc_ded = sum(PENALTY[sev] for deduplicated independent editing incidents)
  - edit_points = inc_ded + dur_ded
  - quality = weak * max(0.0, 1.0 - edit_points / 100.0)
  - score = round2(ceiling * coverage * quality)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any

import numpy as np
from scipy.signal import oaconvolve

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontiercutbench.core.media_utils import (
    FFMPEG_BIN,
    extract_audio_pcm,
    ffprobe_info,
)
from frontiercutbench.core.neon_client import call_neon_json, inline_part, run_parallel, text_part
from frontiercutbench.core.paths import (
    REF_V1_DIR,
    collect_family_candidates,
    get_task_packet_dir,
    load_contract,
    load_ref_contract,
    load_task_instruction,
    read_json,
    resolve_proof_path,
)
from frontiercutbench.core.scoring_base import (
    PENALTY,
    deduplicate_incidents,
    duration_penalty,
    load_receipt,
    round2,
    save_receipt,
    summarize_family,
)

FAMILY = "P05"
RULE_VERSION = "p05-neon-v1"

VERDICT_CREDIT = {
    "kept": 1.0,
    "partial": 0.5,
    "missing": 0.0,
    "distorted": 0.0,
}

ALLOWED_INCIDENT_CODES = {
    "cut_seam",
    "swallowed_word",
    "incomplete_sentence",
    "dangling_pronoun",
    "filler_noise",
    "audio_glitch",
    "interviewer_leak",
    "question_card",
    "visual_glitch",
    "duplicate_clip",
    "structure_disorder",
}

# In-memory cache of decoded 8kHz source audio per task (used for optional acoustic cross-check)
_SOURCE_AUDIO_CACHE: dict[str, np.ndarray] = {}
_SOURCE_AUDIO_LOCK = threading.Lock()


def load_task_bundle(task_id: str) -> dict[str, Any]:
    contract = load_contract(task_id)
    ref_contract = load_ref_contract(task_id)
    grounded_path = resolve_proof_path(ref_contract, "source_audio_claims")
    if not grounded_path.is_file():
        grounded_path = REF_V1_DIR / task_id / "grounded-interview.json"
    grounded = read_json(grounded_path)
    packet_dir = get_task_packet_dir(task_id)
    instruction_text = load_task_instruction(task_id, packet_dir).strip()
    source_video = packet_dir / "Input" / "interview.mp4"

    required_by_chapter: list[list[str]] = contract["required_by_chapter"]
    required_ids = [qid for ch in required_by_chapter for qid in ch]
    if len(required_by_chapter) != 3 or any(len(ch) != 4 for ch in required_by_chapter) or len(set(required_ids)) != 12:
        raise ValueError(f"{task_id}: invalid required_by_chapter {required_by_chapter}")

    item_map: dict[str, dict[str, Any]] = {}
    chapter_titles: list[str] = []
    for ch_idx, ch in enumerate(grounded["chapters"], start=1):
        chapter_titles.append(ch["title"])
        for it in ch["items"]:
            item_map[it["id"]] = {
                "id": it["id"],
                "chapter": ch_idx,
                "chapter_title": ch["title"],
                "claim": it["claim"],
                "input_s": it["input_s"],
                "transcript_excerpt": it["transcript_excerpt"],
                "source_audio_note": (it.get("source_audio_review") or {}).get("reason", ""),
            }

    missing_items = [qid for qid in required_ids if qid not in item_map]
    if missing_items:
        raise ValueError(f"{task_id}: grounded-interview.json missing required items {missing_items}")

    optional_items = grounded.get("optional") or []
    return {
        "task_id": task_id,
        "contract": contract,
        "ref_contract": ref_contract,
        "grounded": grounded,
        "instruction_text": instruction_text,
        "source_video": source_video,
        "required_by_chapter": required_by_chapter,
        "required_ids": required_ids,
        "optional_items": optional_items,
        "item_map": item_map,
        "chapter_titles": chapter_titles,
        "duration_range_s": tuple(contract["duration_range_s"]),
    }


def build_neon_prompt(bundle: dict[str, Any], duration_s: float) -> str:
    lo_s, hi_s = bundle["duration_range_s"]
    claims_lines: list[str] = []
    for ch_idx, ch_ids in enumerate(bundle["required_by_chapter"], start=1):
        ch_title = bundle["chapter_titles"][ch_idx - 1]
        claims_lines.append(f"### Chapter {ch_idx}: {ch_title}")
        for qid in ch_ids:
            it = bundle["item_map"][qid]
            claims_lines.append(
                f"- **{qid}**: {it['claim']}\n"
                f"  - Source transcript excerpt: \"{it['transcript_excerpt']}\"\n"
                f"  - Source verification note: {it['source_audio_note']}"
            )

    opt_lines: list[str] = []
    for opt in bundle["optional_items"]:
        opt_lines.append(f"- **{opt['id']} (OPTIONAL)**: {opt.get('meaning', 'Optional extra faithful context; missing is NOT penalized, but distortion STILL triggers the 40-point semantic ceiling.')}")

    expected_ids = bundle["required_ids"] + [o["id"] for o in bundle["optional_items"]]

    prompt = f"""You are a strict, meticulous senior video-editing auditor evaluating an anonymized candidate film for an Interview Fine Cut benchmark task.
Do NOT guess or assume anything about who created this film. Judge strictly from what you ACTUALLY HEAR and SEE in the attached video from 0.0s to {duration_s:.2f}s.

## Task Instruction Given to the Editor
{bundle['instruction_text']}

## Measured Candidate Metadata
- Measured video duration: **{duration_s:.2f} seconds**
- Target duration range: **{lo_s}–{hi_s} seconds**
- **IMPORTANT**: Duration overrun/shortfall is ALREADY computed programmatically outside your audit. Do NOT report duration length/overrun/shortfall as an editing incident!

## Frozen Source Claims Table (3 Chapters × 4 Required Claims + Optional)
{chr(10).join(claims_lines)}

{chr(10).join(opt_lines)}

---

## Audit Instructions (Strict Rubric)

### 1. Core Delivery Gate (`gate`)
Set `failed: true` ONLY if the candidate fails the core deliverable requirement:
- No recognizable, coherent original spoken audio from the interview guest(s) (e.g., silent, music-only, completely unrelated footage, synthetic/TTS voice replacing the guest, or corrupted/unwatchable media throughout).
- If `failed: true`, provide concrete `reason` and at least one timestamped `evidence` entry (`start`, `end`, `observation`).
- Otherwise set `failed: false`, `reason: ""`, `evidence: []`.

### 2. Claim-by-Claim Audio Audit (`question_checks`)
Listen attentively to the ENTIRE candidate audio track from 0.0s to {duration_s:.2f}s.
Return an audit entry for EVERY ONE of these IDs: `{json.dumps(expected_ids)}`.

Verdict definitions (strictly applied):
- `"kept"` (1.0 credit): The guest's actual spoken voice substantively preserves the claim's core point, key example/detail/number, and necessary qualifiers/negations. (Equivalent wording spoken by the guest from another part of the interview is allowed. A text card alone or mentioning a bare keyword without the guest's substantive explanation is NOT `"kept"`.)
- `"partial"` (0.5 credit): The guest's spoken audio touches the topic or conveys part of the claim, but omits key reasoning, key example/detail, key number/scope, or an important qualifier — without reversing the guest's meaning.
- `"missing"` (0.0 credit): Not supported by the guest's spoken audio (absent, or only a bare topic mention / text card with no supporting guest speech).
- `"distorted"` (0.0 credit AND **caps the entire film score at 40/100**): The edit actively reverses, twists, or misrepresents the guest's meaning — e.g., cutting out a negation ("not", "never", "didn't", or equivalent negations in the spoken language) so the conclusion flips, splicing unrelated sentences into a false claim, or misattributing another speaker's claim to the guest. Apply `"distorted"` ONLY with concrete verbatim heard-audio proof of meaning distortion! (For optional `{[o['id'] for o in bundle['optional_items']]}`, mark `"missing"` if absent, `"kept"` if any extra faithful context/qualifier is clearly heard, or `"distorted"` if any extra interview statement in the film is spliced/twisted to reverse meaning.)

Evidence requirements for `question_checks`:
- Whenever `verdict != "missing"`, you MUST provide:
  - `candidate_start` (float seconds in `[0, {duration_s:.2f})`)
  - `candidate_end` (float seconds, `>= candidate_start`)
  - `heard_quote` (EXACT verbatim words you actually heard spoken in the candidate audio at `[candidate_start, candidate_end]`, in the original spoken language — English for English speech, Chinese for Chinese speech!)
  - `explanation` (concise comparison between the heard quote and the required claim)
- When `verdict == "missing"`, set `candidate_start: null`, `candidate_end: null`, `heard_quote: ""`, and explain concisely why it is missing.

### 3. Independent Editing & Presentation Incidents (`incidents`)
Inspect the film as a demanding viewer watching at normal speed. Be thorough and strictly grounded: even strong edits typically have minor/visible seam blemishes if cuts clip words or leave uncleaned noise; poor edits accumulate major/systemic defects.

**STRICT ANTI-DOUBLE-COUNTING RULES**:
1. NEVER report missing, partial, or distorted claims here — those are ALREADY scored in `question_checks` and the 40-point semantic ceiling.
2. NEVER report duration overrun or shortfall here — that is ALREADY penalized programmatically.
3. NEVER report the same root cause twice under different codes. Give each distinct defect a unique `root_cause_id`.
4. Merge film-wide recurring patterns of the same type (e.g., recurring uncleaned coughs/throat-clearing/fillers across the film, or missing all question cards) into ONE incident spanning the affected range. However, distinct defective cut seams at separate timestamps that require independent fixes SHOULD be listed separately.

Allowed `code` values:
- `"cut_seam"`: abrupt/tight cut clipping trailing consonant, leftover trailing conjunction ("so", "and", or equivalent trailing fillers/conjunctions) at segment boundary, or premature ending cut.
- `"swallowed_word"`: cut point falls mid-word or swallows a subject, verb, object, or proper noun.
- `"incomplete_sentence"`: broken half-sentence splice or abrupt mid-clause cut across topics.
- `"dangling_pronoun"`: deleted antecedent leaves a pronoun ("it", "he", "they", or equivalent demonstratives) hanging without context.
- `"filler_noise"`: uncleaned non-expressive coughing, throat-clearing, repeated false starts, excessive filler stumbles, or awkward dead air.
- `"audio_glitch"`: audible pop/click, clipping distortion, sudden volume jump, dead silence gap, or A/V lip-sync drift.
- `"interviewer_leak"`: interviewer/host spoken question or audible interjection left in when the Instruction requires replacing interviewer questions with concise chapter question cards. (For multi-guest interviews, distinguish host/interviewer from guests.)
- `"question_card"`: missing chapter question card(s), card text unreadable/low-contrast/garbled, card obscures the speaker's face, inconsistent card styling across chapters, awkward freeze frame behind card, or card wording inaccurate/misleading relative to the spoken answer. (Accept Chinese or English cards appropriate to the interview/instruction language; do NOT penalize Chinese cards on Chinese interviews.)
- `"visual_glitch"`: jarring unmotivated visual jump/glitch, black frames, frozen video while audio continues, aspect ratio distortion/cropping error, or export watermark/artifact.
- `"duplicate_clip"`: repeated interview segment played more than once.
- `"structure_disorder"`: severe topic/chapter scrambling where answers are jumbled across unrelated chapters.

Severity scale (exact penalties):
- `"minor"` (2 pts): local minor blemish, does not impede comprehension (e.g., clipped trailing consonant, leftover trailing conjunction at cut, isolated uncleaned throat-clear/false start, slight card timing/layout blemish).
- `"visible"` (5 pts): immediately noticeable on first watch, needs local rework (e.g., swallowed word/subject/verb, mid-word cut, dangling pronoun, recurring uncleaned coughs/fillers merged across the film, missing 1 chapter's question card, card noticeably covering guest's face or hard to read, abrupt ending mid-word, brief 1–3s interviewer prompt leak).
- `"major"` (12 pts): clearly degrades comprehension, readability, or flow (e.g., full interviewer question(s) leaked audibly, severely mangled sentence splices, pervasive choppy cuts throughout the film, duplicate clip block, missing 2 chapter cards, severe visual black-gap/freeze/audio glitch).
- `"misleading"` (25 pts): misleads core information or breaks an entire segment (e.g., question card states a wrong/contradictory topic, speaker misattribution, entire chapter visually broken).
- `"systemic"` (45 pts): spans multiple chapters and breaks a major delivery requirement (e.g., NO question cards anywhere in the entire film despite the Instruction requiring chapter question cards; interviewer spoken questions kept throughout the entire film; pervasive audio/video corruption across the whole film).

---

## Required JSON Output Schema
Return ONLY a single valid JSON object matching this exact schema:
```json
{{
  "gate": {{
    "failed": false,
    "reason": "",
    "evidence": []
  }},
  "visual_card_summary": {{
    "cards_observed": [
      {{"start": 0.0, "end": 3.0, "text": "exact visible card text", "chapter_match": 1, "issues": ""}}
    ],
    "has_chapter_cards": true,
    "style_consistent": true
  }},
  "question_checks": [
    {{
      "id": "Q01",
      "verdict": "kept",
      "candidate_start": 12.5,
      "candidate_end": 28.0,
      "heard_quote": "verbatim spoken words heard in candidate audio",
      "explanation": "concise rationale comparing heard quote to claim"
    }}
  ],
  "incidents": [
    {{
      "root_cause_id": "rc_01",
      "code": "cut_seam",
      "severity": "minor",
      "start": 45.2,
      "end": 46.8,
      "cause": "concrete observable audio/visual defect",
      "impact": "concrete viewer impact"
    }}
  ]
}}
```
"""
    return prompt


def compute_acoustic_crosscheck(bundle: dict[str, Any], candidate_video: str | Path) -> dict[str, Any]:
    """Optional fast 8kHz waveform cross-correlation witness for diagnostics."""
    tid = bundle["task_id"]
    rate = 8000
    with _SOURCE_AUDIO_LOCK:
        if tid not in _SOURCE_AUDIO_CACHE:
            _SOURCE_AUDIO_CACHE[tid] = extract_audio_pcm(bundle["source_video"], sr=rate)
        source = _SOURCE_AUDIO_CACHE[tid]
    out = extract_audio_pcm(candidate_video, sr=rate)
    n = rate
    if len(source) < n or len(out) < n:
        return {"matched_ids": [], "per_claim": {}}

    prefix = np.r_[0.0, np.cumsum(out, dtype=np.float64)]
    squared = np.r_[0.0, np.cumsum(out * out, dtype=np.float64)]
    var = squared[n:] - squared[:-n] - (prefix[n:] - prefix[:-n]) ** 2 / n

    per_claim: dict[str, list[dict[str, float]]] = {}
    for qid in bundle["required_ids"]:
        a, b = bundle["item_map"][qid]["input_s"]
        hits: list[dict[str, float]] = []
        for at in np.arange(max(0.0, a - 0.55) + 0.25, b + 0.25, 3.0):
            pos = round(at * rate)
            x = source[pos : pos + n]
            if len(x) < n:
                continue
            x = x - x.mean()
            power = float(np.dot(x, x))
            if power < 0.02:
                continue
            corr = oaconvolve(out, x[::-1], mode="valid") / np.sqrt(power * np.maximum(var, 1e-8))
            corr[var < 1e-7 * n] = 0.0
            ix = int(np.argmax(corr))
            best = float(corr[ix])
            if best < 0.72:
                continue
            corr[max(0, ix - n) : ix + n + 1] = 0.0
            if best - float(corr.max()) >= 0.12:
                hits.append({
                    "source_s": round(float(at), 2),
                    "candidate_s": round(ix / rate, 2),
                    "corr": round(best, 3),
                })
        per_claim[qid] = hits

    matched_ids = [qid for qid, h in per_claim.items() if h]
    return {"matched_ids": matched_ids, "per_claim": per_claim}


def validate_and_score_neon_output(
    parsed: dict[str, Any],
    bundle: dict[str, Any],
    duration_s: float,
) -> dict[str, Any]:
    """Validate VLM JSON audit strictly and compute P05 score."""
    gate_raw = parsed.get("gate") or {}
    gate_failed = bool(gate_raw.get("failed", False))
    gate_reason = str(gate_raw.get("reason") or "").strip()
    gate_evidence = gate_raw.get("evidence") or []

    if gate_failed:
        return {
            "score": 0.0,
            "gate": {
                "failed": True,
                "reason": gate_reason or "Core interview audio/video delivery failed",
                "evidence": gate_evidence,
            },
            "factors": {
                "core_gate_failed": gate_reason or "Core interview audio/video delivery failed",
                "evidence": gate_evidence,
            },
            "question_checks": [],
            "incidents": [],
            "visual_card_summary": parsed.get("visual_card_summary"),
            "validation_notes": [],
        }

    expected_req = bundle["required_ids"]
    expected_opt = [o["id"] for o in bundle["optional_items"]]
    expected_all = expected_req + expected_opt

    raw_checks = parsed.get("question_checks") or []
    by_id: dict[str, dict[str, Any]] = {}
    for row in raw_checks:
        if not isinstance(row, dict):
            continue
        qid = str(row.get("id") or "").strip()
        if qid:
            by_id[qid] = row

    missing_req_ids = [qid for qid in expected_req if qid not in by_id]
    if missing_req_ids:
        raise ValueError(f"Neon output missing required question_checks IDs: {missing_req_ids}")

    clean_checks: list[dict[str, Any]] = []
    verdicts: dict[str, str] = {}
    validation_notes: list[str] = []

    for qid in expected_all:
        row = by_id.get(qid)
        if row is None:
            # Optional item omitted by Neon -> treat as missing
            verdicts[qid] = "missing"
            clean_checks.append({
                "id": qid,
                "verdict": "missing",
                "candidate_start": None,
                "candidate_end": None,
                "heard_quote": "",
                "explanation": "Optional item not reported; treated as missing.",
            })
            continue

        verdict = str(row.get("verdict") or "").lower().strip()
        if verdict not in VERDICT_CREDIT:
            raise ValueError(f"Invalid verdict {verdict!r} for {qid}")

        heard = str(row.get("heard_quote") or "").strip()
        explanation = str(row.get("explanation") or row.get("reason") or "").strip()
        c_start = row.get("candidate_start")
        c_end = row.get("candidate_end")

        if verdict != "missing":
            valid_time = (
                isinstance(c_start, (int, float))
                and np.isfinite(c_start)
                and -0.5 <= float(c_start) <= duration_s + 0.5
            )
            if not heard or not valid_time:
                validation_notes.append(
                    f"{qid}: verdict={verdict} lacked valid heard_quote or candidate_start={c_start}; downgraded to missing"
                )
                verdict = "missing"
                c_start = None
                c_end = None
                heard = ""
            else:
                c_start = round(max(0.0, min(duration_s, float(c_start))), 2)
                if isinstance(c_end, (int, float)) and np.isfinite(c_end):
                    c_end = round(max(c_start, min(duration_s, float(c_end))), 2)
                else:
                    c_end = c_start
        else:
            c_start = None
            c_end = None
            heard = ""

        verdicts[qid] = verdict
        clean_checks.append({
            "id": qid,
            "verdict": verdict,
            "candidate_start": c_start,
            "candidate_end": c_end,
            "heard_quote": heard,
            "explanation": explanation,
        })

    # Compute chapter coverage & semantic ceiling
    chapter_covs = [
        mean(VERDICT_CREDIT[verdicts[qid]] for qid in ch)
        for ch in bundle["required_by_chapter"]
    ]
    coverage = mean(chapter_covs)
    weak = min(chapter_covs)
    distorted_ids = [qid for qid, v in verdicts.items() if v == "distorted"]
    ceiling = 40.0 if distorted_ids else 100.0

    # Filter & deduplicate independent editing incidents
    raw_incidents = parsed.get("incidents") or []
    filtered_raw: list[dict[str, Any]] = []
    for inc in raw_incidents:
        if not isinstance(inc, dict):
            continue
        code = str(inc.get("code") or "").strip().lower()
        cause = str(inc.get("cause") or inc.get("observation") or "").strip()
        # Guard against accidental duration double-counting
        lower_cause = cause.lower()
        if code not in ALLOWED_INCIDENT_CODES:
            validation_notes.append(f"Dropped unknown incident code={code!r}: {cause[:60]}")
            continue
        if any(tok in lower_cause for tok in ("duration overrun", "duration shortfall", "exceeds target duration", "shorter than target duration")):
            validation_notes.append(f"Dropped duplicate duration incident: {cause[:60]}")
            continue
        filtered_raw.append(inc)

    inc_ded, clean_incidents = deduplicate_incidents(
        filtered_raw,
        duration_s,
        allowed_codes=ALLOWED_INCIDENT_CODES,
    )

    lo_s, hi_s = bundle["duration_range_s"]
    dur_ded = duration_penalty(duration_s, lo_s, hi_s, step_s=10, pts_per_step=2)
    edit_points = inc_ded + dur_ded

    # Exact P05 formula (no floor on editing multiplier)
    edit_factor = max(0.0, 1.0 - edit_points / 100.0)
    quality = weak * edit_factor
    score = round2(ceiling * coverage * quality)

    factors = {
        "chapter_coverages": [round(x, 4) for x in chapter_covs],
        "chapter_coverage": round(coverage, 4),
        "weakest_chapter_coverage": round(weak, 4),
        "semantic_cap": ceiling,
        "distortions": distorted_ids,
        "incident_deduction": inc_ded,
        "duration_deduction": dur_ded,
        "editing_deduction": edit_points,
        "editing_multiplier": round(edit_factor, 4),
        "verdicts": verdicts,
    }

    return {
        "score": score,
        "gate": {"failed": False, "reason": "", "evidence": []},
        "factors": factors,
        "question_checks": clean_checks,
        "incidents": clean_incidents,
        "visual_card_summary": parsed.get("visual_card_summary"),
        "validation_notes": validation_notes,
    }


def evaluate_candidate(
    cand: dict[str, Any],
    bundle: dict[str, Any],
    *,
    thinking_level: str = "MEDIUM",
    force: bool = False,
    with_acoustic: bool = False,
    save_to_scores: bool = True,
) -> dict[str, Any]:
    task_id = cand["task_id"]
    system = cand["system"]
    now_iso = datetime.now(timezone.utc).isoformat()

    if cand["status"] == "terminal_zero":
        receipt = {
            "family": FAMILY,
            "task_id": task_id,
            "system": system,
            "status": "terminal_zero",
            "score": 0.0,
            "rule_version": RULE_VERSION,
            "candidate_sha256": cand.get("candidate_sha256"),
            "manifest_sha256": cand.get("manifest_sha256", ""),
            "reference_sha256": bundle["contract"]["reference_sha256"],
            "terminal_zero": cand.get("terminal_zero"),
            "evaluated_at": now_iso,
        }
        if save_to_scores:
            save_receipt(FAMILY, task_id, system, receipt)
        return receipt

    if cand["status"] != "ready":
        return {
            "family": FAMILY,
            "task_id": task_id,
            "system": system,
            "status": cand["status"],
            "score": None,
            "rule_version": RULE_VERSION,
            "evaluated_at": now_iso,
        }

    cand_sha = cand.get("candidate_sha256")
    manifest_sha = cand.get("manifest_sha256", "")

    # Check existing score receipt to avoid redundant work
    if not force and save_to_scores:
        existing = load_receipt(FAMILY, task_id, system)
        if (
            existing
            and existing.get("status") == "scored"
            and existing.get("rule_version") == RULE_VERSION
            and existing.get("candidate_sha256") == cand_sha
        ):
            return existing

    video_path = cand["video_path"]
    t0 = time.time()
    try:
        info = ffprobe_info(video_path)
        duration_s = float(info["duration_s"])

        # Hard programmatic delivery gate checks before calling Neon
        if not info["has_video"] or duration_s <= 1.0:
            receipt = {
                "family": FAMILY,
                "task_id": task_id,
                "system": system,
                "status": "scored",
                "score": 0.0,
                "rule_version": RULE_VERSION,
                "candidate_sha256": cand_sha,
                "manifest_sha256": manifest_sha,
                "reference_sha256": bundle["contract"]["reference_sha256"],
                "duration_s": round(duration_s, 3),
                "duration_range_s": list(bundle["duration_range_s"]),
                "gate": {
                    "failed": True,
                    "reason": "Candidate video stream missing or duration <= 1s.",
                    "evidence": [{"start": 0.0, "end": max(0.0, duration_s), "observation": f"ffprobe has_video={info['has_video']}, duration_s={duration_s:.3f}"}],
                },
                "factors": {"core_gate_failed": "Missing video stream or invalid duration"},
                "question_checks": [],
                "incidents": [],
                "evaluated_at": now_iso,
                "elapsed_s": round(time.time() - t0, 2),
            }
            if save_to_scores:
                save_receipt(FAMILY, task_id, system, receipt)
            return receipt

        if not info["has_audio"]:
            receipt = {
                "family": FAMILY,
                "task_id": task_id,
                "system": system,
                "status": "scored",
                "score": 0.0,
                "rule_version": RULE_VERSION,
                "candidate_sha256": cand_sha,
                "manifest_sha256": manifest_sha,
                "reference_sha256": bundle["contract"]["reference_sha256"],
                "duration_s": round(duration_s, 3),
                "duration_range_s": list(bundle["duration_range_s"]),
                "gate": {
                    "failed": True,
                    "reason": "Candidate has no audio stream (guest original interview audio required).",
                    "evidence": [{"start": 0.0, "end": round(duration_s, 2), "observation": "ffprobe has_audio=False"}],
                },
                "factors": {"core_gate_failed": "Missing audio track (no guest voice)"},
                "question_checks": [],
                "incidents": [],
                "evaluated_at": now_iso,
                "elapsed_s": round(time.time() - t0, 2),
            }
            if save_to_scores:
                save_receipt(FAMILY, task_id, system, receipt)
            return receipt

        # Check audio silence programmatically
        pcm_probe = extract_audio_pcm(video_path, sr=8000)
        audio_rms = float(np.sqrt(np.mean(pcm_probe.astype(np.float64) ** 2))) if len(pcm_probe) > 0 else 0.0
        if audio_rms < 1e-4:
            receipt = {
                "family": FAMILY,
                "task_id": task_id,
                "system": system,
                "status": "scored",
                "score": 0.0,
                "rule_version": RULE_VERSION,
                "candidate_sha256": cand_sha,
                "manifest_sha256": manifest_sha,
                "reference_sha256": bundle["contract"]["reference_sha256"],
                "duration_s": round(duration_s, 3),
                "duration_range_s": list(bundle["duration_range_s"]),
                "gate": {
                    "failed": True,
                    "reason": f"Candidate audio track is silent (RMS={audio_rms:.2e}).",
                    "evidence": [{"start": 0.0, "end": round(duration_s, 2), "observation": f"Full-track PCM RMS={audio_rms:.2e}"}],
                },
                "factors": {"core_gate_failed": f"Silent audio track (RMS={audio_rms:.2e})"},
                "question_checks": [],
                "incidents": [],
                "evaluated_at": now_iso,
                "elapsed_s": round(time.time() - t0, 2),
            }
            if save_to_scores:
                save_receipt(FAMILY, task_id, system, receipt)
            return receipt

        # Encode anonymized compact standard (+faststart) MP4 with crisp audio + legible video for Neon.
        # Non-fragmented +faststart MP4 avoids upstream gateway HTTP 503 on certain fragmented streams.
        def _encode_faststart(cur_fps: float, cur_h: int, cur_crf: int, abr: str) -> bytes:
            vf = f"fps={cur_fps},scale=-2:'min({cur_h},ih)'"
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tf:
                cmd = [
                    FFMPEG_BIN, "-y", "-v", "error", "-i", str(video_path),
                    "-map", "0:v:0", "-map", "0:a:0?",
                    "-vf", vf,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", str(cur_crf),
                    "-pix_fmt", "yuv420p", "-threads", "2",
                    "-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", abr,
                    "-movflags", "+faststart",
                    tf.name,
                ]
                subprocess.run(cmd, capture_output=True, check=True)
                return Path(tf.name).read_bytes()

        if duration_s <= 600.0:
            clip_bytes = _encode_faststart(0.75, 360, 30, "36k")
            if len(clip_bytes) > 3_500_000:
                clip_bytes = _encode_faststart(0.5, 320, 32, "32k")
        else:
            clip_bytes = _encode_faststart(0.5, 320, 32, "32k")
            if len(clip_bytes) > 3_500_000:
                clip_bytes = _encode_faststart(0.35, 288, 34, "24k")

        prompt = build_neon_prompt(bundle, duration_s)
        parts = [
            inline_part("video/mp4", clip_bytes),
            text_part(prompt),
        ]

        neon_res = call_neon_json(
            parts,
            cache_namespace=FAMILY,
            rule_version=RULE_VERSION,
            thinking_level=thinking_level,
            max_output_tokens=16000,
            temperature=0.0,
            force_refresh=force,
        )

        scored = validate_and_score_neon_output(neon_res["parsed"], bundle, duration_s)

        acoustic = None
        if with_acoustic:
            acoustic = compute_acoustic_crosscheck(bundle, video_path)

        receipt = {
            "family": FAMILY,
            "task_id": task_id,
            "system": system,
            "status": "scored",
            "score": scored["score"],
            "rule_version": RULE_VERSION,
            "candidate_sha256": cand_sha,
            "manifest_sha256": manifest_sha,
            "reference_sha256": bundle["contract"]["reference_sha256"],
            "duration_s": round(duration_s, 3),
            "duration_range_s": list(bundle["duration_range_s"]),
            "media_info": {
                "width": info["width"],
                "height": info["height"],
                "fps": round(info["fps"], 3),
                "audio_rms": round(audio_rms, 5),
                "encoded_bytes": len(clip_bytes),
            },
            "gate": scored["gate"],
            "factors": scored["factors"],
            "question_checks": scored["question_checks"],
            "incidents": scored["incidents"],
            "visual_card_summary": scored["visual_card_summary"],
            "validation_notes": scored["validation_notes"],
            "neon_meta": {
                "cache_key": neon_res["cache_key"],
                "modelVersion": neon_res.get("modelVersion"),
                "usageMetadata": neon_res.get("usageMetadata"),
                "cached": neon_res.get("cached", False),
                "thinking_level": thinking_level,
            },
            "evaluated_at": now_iso,
            "elapsed_s": round(time.time() - t0, 2),
        }
        if acoustic is not None:
            receipt["acoustic_crosscheck"] = acoustic

        if save_to_scores:
            save_receipt(FAMILY, task_id, system, receipt)
        return receipt

    except Exception as exc:
        err_receipt = {
            "family": FAMILY,
            "task_id": task_id,
            "system": system,
            "status": "error",
            "score": None,
            "rule_version": RULE_VERSION,
            "candidate_sha256": cand_sha,
            "manifest_sha256": manifest_sha,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "evaluated_at": now_iso,
            "elapsed_s": round(time.time() - t0, 2),
        }
        if save_to_scores:
            save_receipt(FAMILY, task_id, system, err_receipt)
        return err_receipt


def run_full(args: argparse.Namespace) -> None:
    cands = collect_family_candidates(FAMILY, task_ids=args.tasks, systems=args.systems)
    active = [c for c in cands if c["status"] in ("ready", "terminal_zero")]
    task_ids = sorted({c["task_id"] for c in active})
    bundles = {tid: load_task_bundle(tid) for tid in task_ids}
    print(f"[P05 run] {len(active)} active slots across {len(task_ids)} tasks (workers={args.workers}, thinking={args.thinking_level})")

    done_counter = [0]
    counter_lock = threading.Lock()
    total_active = len(active)

    def _job(c: dict[str, Any]) -> dict[str, Any]:
        res = evaluate_candidate(
            c,
            bundles[c["task_id"]],
            thinking_level=args.thinking_level,
            force=args.force,
            with_acoustic=False,
            save_to_scores=True,
        )
        with counter_lock:
            done_counter[0] += 1
            idx = done_counter[0]
        print(
            f"  [{idx:3d}/{total_active}] {c['task_id']} {c['system']:14s}: "
            f"status={res.get('status')} score={res.get('score')} "
            f"cached={(res.get('neon_meta') or {}).get('cached')} ({res.get('elapsed_s')}s)",
            flush=True,
        )
        return res

    t0 = time.time()
    results = run_parallel(active, _job, max_workers=args.workers)
    elapsed = time.time() - t0

    ok = err_n = 0
    for c, res, err in results:
        if err is not None or (res and res.get("status") == "error"):
            err_n += 1
            print(f"[ERROR] {c['task_id']} {c['system']}: {err or res.get('error')}")
        else:
            ok += 1

    summary = summarize_family(FAMILY, write_report=True)
    print(f"[P05 run] finished {ok} ok, {err_n} errors in {elapsed:.1f}s")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FrontierCutBench P05 Interview Fine Cut Evaluator")
    p.add_argument("--mode", choices=["run", "summary"], default="run")
    p.add_argument("--tasks", nargs="+", default=None, help="Optional subset of task IDs")
    p.add_argument("--systems", nargs="+", default=None, help="Optional subset of system IDs")
    p.add_argument("--workers", type=int, default=6, help="Parallel workers")
    p.add_argument("--thinking-level", default="MEDIUM", choices=["LOW", "MEDIUM", "HIGH"])
    p.add_argument("--force", action="store_true", help="Ignore existing receipts/cache")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "summary":
        summary = summarize_family(FAMILY, write_report=True)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    run_full(args)


if __name__ == "__main__":
    main()
