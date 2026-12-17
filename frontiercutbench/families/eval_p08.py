#!/usr/bin/env python3
"""Unified P08 (L3 Long-form Summary) Evaluator - Two-Stage Blinded VLM Forensic Pipeline.

Covers all 15 P08 tasks across all 4 rubric profiles:
  - documentary
  - fiction
  - visual_fiction
  - lecture

Scoring formula:
  - Retelling units: orientation, mechanism, evidence, resolution -> level 0..4 -> (0, 0.20, 0.45, 0.70, 1.0)
  - Source corroboration: mechanism, evidence -> level 0..4 -> (0, 0.20, 0.45, 0.70, 1.0)
  - clarity[u] = mean(retell[u], corrob[u]) for mechanism & evidence; retell[u] for orientation & resolution
  - fidelity -> level 0..5 -> (0, 0.15, 0.35, 0.60, 0.80, 1.0)
  - core = min(mean(clarity.values()), fidelity)  [weakest-link coupling]
  - delivery = (continuity * readability * voice) ** (1/3)  [geometric mean of 0..5 craft dimensions]
  - incidents: only independent L3 technical codes {render_gap, export_overlay, unrequested_audio, duplicate_block}
  - duration_deduction: 2 pts per started 5s outside contract["duration_range_s"]
  - score = 0 if gate failed (or not same source, or duration_ded >= 100) else round2(max(0, 100 * core * delivery - total_ded))
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time
from typing import Any

# Ensure package root is importable
EVAL_ROOT = Path(__file__).resolve().parents[1]
if str(EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(EVAL_ROOT))

from frontiercutbench.core.media_utils import (
    FFMPEG_BIN,
    ffprobe_info,
)
from frontiercutbench.core.neon_client import call_neon_json, inline_part, run_parallel, text_part
from frontiercutbench.core.paths import (
    CACHE_DIR,
    REF_BASE_DIR,
    REF_V1_DIR,
    collect_family_candidates,
    get_family_tasks,
    get_task_packet_dir,
    load_contract,
    load_task_instruction,
    read_json,
    sha256_file,
)
from frontiercutbench.core.scoring_base import (
    ANCHORS_5,
    ANCHORS_6,
    deduplicate_incidents,
    duration_penalty,
    load_receipt,
    round2,
    save_receipt,
    summarize_family,
)

RULE_VERSION = "p08-neon-v3"
RETELL_KEYS = ("orientation", "mechanism", "evidence", "resolution")
CORROB_KEYS = ("mechanism", "evidence")
CRAFT_KEYS = ("continuity", "readability", "voice")
ALLOWED_INCIDENT_CODES = {
    "render_gap",
    "export_overlay",
    "unrequested_audio",
    "duplicate_block",
}

OFFICIAL_METHOD = (
    "Judge from a single first-time watch at normal playback speed. "
    "The 6-level base quality scale reflects absolute deliverable capability: "
    "0 = core functionality missing; "
    "1 = scattered recognizable pieces, unusable; "
    "2 = partially usable, viewer frequently must guess; "
    "3 = followable from start to finish but requires clear rework; "
    "4 = ready to deliver with only minor polish needed; "
    "5 = near-flawless with evidence spanning the full video. "
    "For every dimension, cite concrete normal-playback counterexamples, timestamps, and actual viewer impact; "
    "levels 4 and 5 require cross-segment verification across early, middle, and late sections "
    "(citing only the first and last seconds does not substitute for middle evidence). "
    "L3 dimensions compute the base quality; deduct additionally ONLY for independently locatable technical delivery "
    "incidents not already scored in the dimensions: "
    "minor = locally visible without hurting comprehension (2 pts); "
    "visible = noticeable on first watch, requires local rework (5 pts); "
    "major = information, readability, or flow clearly degraded (12 pts); "
    "misleading = misleads core information or invalidates an entire segment (25 pts); "
    "systemic = spans multiple stages and breaks the primary task deliverable (45 pts). "
    "Merge a single continuous or shared-root-cause fault into one incident; "
    "do not double-penalize the same defect under multiple labels, and do not re-log issues already scored under "
    "continuity, readability, or voice."
)


def _encoding_profile(duration_s: float) -> tuple[float, int, int, str]:
    """Choose deterministic fps, height, crf that keep subtitles readable and MP4 < 12MB."""
    if duration_s <= 200.0:
        return (1.5, 480, 28, "f15_h480_c28")
    if duration_s <= 360.0:
        return (1.0, 480, 29, "f10_h480_c29")
    return (0.75, 432, 30, "f075_h432_c30")


def encode_anonymized_video(
    video_path: str | Path,
    candidate_sha256: str,
    duration_s: float,
    has_audio: bool,
    max_bytes: int = 12 * 1024 * 1024,
) -> bytes:
    """Encode anonymized candidate MP4 with stripped metadata, cached by candidate SHA."""
    fps, max_h, crf, tag = _encoding_profile(duration_s)
    media_cache_dir = CACHE_DIR / "p08_media"
    media_cache_dir.mkdir(parents=True, exist_ok=True)
    audio_tag = "a1" if has_audio else "a0"
    cache_file = media_cache_dir / f"{candidate_sha256}_{tag}_{audio_tag}.mp4"
    if cache_file.is_file() and cache_file.stat().st_size > 1024:
        return cache_file.read_bytes()

    def _run_ffmpeg(cur_fps: float, cur_h: int, cur_crf: int) -> bytes:
        cmd = [
            FFMPEG_BIN,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-map_metadata",
            "-1",
            "-map",
            "0:v:0",
        ]
        if has_audio:
            cmd += ["-map", "0:a:0?"]
        cmd += [
            "-vf",
            f"fps={cur_fps},scale=-2:'min({cur_h},ih)'",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(cur_crf),
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
        ]
        if has_audio:
            cmd += ["-c:a", "aac", "-ac", "1", "-ar", "24000", "-b:a", "32k"]
        else:
            cmd += ["-an"]
        cmd += ["-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "pipe:1"]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        return proc.stdout

    data = _run_ffmpeg(fps, max_h, crf)
    if len(data) > max_bytes:
        for cur_fps, cur_h, cur_crf in (
            (min(fps, 1.0), min(max_h, 384), max(crf, 30)),
            (min(fps, 0.75), min(max_h, 360), max(crf, 32)),
            (0.5, 320, 34),
            (0.35, 288, 36),
        ):
            data = _run_ffmpeg(cur_fps, cur_h, cur_crf)
            if len(data) <= max_bytes:
                break

    tmp = cache_file.with_suffix(".mp4.tmp")
    tmp.write_bytes(data)
    tmp.replace(cache_file)
    return data


def load_task_context(task_id: str) -> dict[str, Any]:
    """Load contract, public task instruction, and frozen source ground truth for a P08 task."""
    contract = load_contract(task_id)
    packet_dir = get_task_packet_dir(task_id)
    instruction_text = load_task_instruction(task_id, packet_dir).strip()

    nw_path = REF_V1_DIR / task_id / "narrative-witness.json"
    narrative_witness = read_json(nw_path)

    nar_path = REF_BASE_DIR / task_id / "neon-audio-reference.json"
    audio_ref = read_json(nar_path) if nar_path.is_file() else None

    vis_path = REF_BASE_DIR / task_id / "neon-narrative-visual.json"
    visual_ref = read_json(vis_path) if vis_path.is_file() else None

    return {
        "task_id": task_id,
        "contract": contract,
        "instruction_text": instruction_text,
        "narrative_witness": narrative_witness,
        "audio_ref": audio_ref,
        "visual_ref": visual_ref,
    }


def _format_source_ground_truth(ctx: dict[str, Any]) -> str:
    """Serialize frozen source ground truth concisely and faithfully for Stage 2."""
    nw = ctx["narrative_witness"]
    audio_ref = ctx["audio_ref"]
    visual_ref = ctx["visual_ref"]

    lines: list[str] = ["## Frozen Source Ground Truth Evidence", ""]

    if audio_ref and isinstance(audio_ref.get("annotation"), dict):
        ann = audio_ref["annotation"]
        lines.append(f"- Source subject: {ann.get('subject', '')}")
        lines.append(f"- Media kind: {ann.get('media_kind', '')}")
        if ann.get("reason"):
            lines.append(f"- Audio track overview: {ann['reason']}")
        claims = ann.get("claims") or []
        if claims:
            lines.append("")
            lines.append("### Source Audio Verified Claims (neon-audio-reference)")
            for idx, cl in enumerate(claims, 1):
                s0 = cl.get("start_s")
                s1 = cl.get("end_s")
                tstr = f"[{s0:.1f}s-{s1:.1f}s]" if isinstance(s0, (int, float)) and isinstance(s1, (int, float)) else ""
                topic = cl.get("topic", "")
                claim = cl.get("claim", "")
                quote = cl.get("quote", "")
                qpart = f' Quote: "{quote}"' if quote else ""
                lines.append(f"{idx}. {tstr} ({topic}) {claim}{qpart}")

    if visual_ref and visual_ref.get("observations"):
        lines.append("")
        lines.append("### Source Visual & On-Screen Title-Card Anchors (neon-narrative-visual)")
        for obs in visual_ref["observations"]:
            ss = obs.get("source_s", 0.0)
            lines.append(f"- [{ss:.1f}s] ({obs.get('role', '')}) {obs.get('action', '')}")

    anchors = nw.get("anchors") or []
    lines.append("")
    lines.append("### Segment-by-Segment Audiovisual Narrative Anchors (narrative-witness, role: orientation/mechanism/evidence/resolution)")
    for a in anchors:
        clk = a.get("scene_clock_s") or [a.get("source_action_s", 0), a.get("source_action_s", 0)]
        lines.append(
            f"- {a['id']} [{a['role']}] source {clk[0]:.0f}s-{clk[1]:.0f}s | Claim: {a['claim']} | Source evidence: {a['evidence']}"
        )

    return "\n".join(lines)


def build_stage1_prompt(ctx: dict[str, Any], duration_s: float) -> str:
    contract = ctx["contract"]
    profile = contract["rubric_profile"]
    lo_s, hi_s = contract["duration_range_s"]
    unit_labels = contract["independent_retelling_units"]
    unit_map = dict(zip(RETELL_KEYS, unit_labels))
    rubric = contract["rubric"]
    anchors = rubric["anchors"]

    profile_note = ""
    if profile == "visual_fiction":
        profile_note = (
            "\n[Special Note (visual_fiction - silent/non-dialogue narrative film)]: "
            "The source film tells its story through visuals, performance, and original intertitles without conventional spoken dialogue. "
            "Dialogue-free footage accompanied by original score, ambient sound, or original silence is standard expression; "
            "do NOT penalize the absence of voice-over narration. Evaluate based on visual causality, editing continuity, "
            "legibility of original/explanatory title cards, and consistency of visual storytelling.\n"
        )
    elif profile == "fiction":
        profile_note = (
            "\n[Profile Note (fiction summary)]: Focus on whether a first-time viewer can understand the core characters' goals, "
            "conflicts and choices, verifiable turning points, and actual consequences/resolution through source shots, dialogue, "
            "and essential title cards.\n"
        )
    elif profile == "lecture":
        profile_note = (
            "\n[Profile Note (lecture / instructional summary)]: Focus on whether a first-time viewer can follow the problem "
            "the speaker addresses, the core reasoning chain or procedural steps, at least one concrete example, and the conditions "
            "under which the conclusion applies.\n"
        )
    else:
        profile_note = (
            "\n[Profile Note (documentary summary)]: Focus on whether a first-time viewer can hear/read and understand the core issue, "
            "causes and competing viewpoints, concrete evidence with attribution, and the conclusion, responses, and qualifying conditions.\n"
        )

    craft_rubric_lines = []
    for k in CRAFT_KEYS:
        craft_rubric_lines.append(f"#### {k}: {rubric['dimensions'][k]}")
        for lvl, desc in enumerate(anchors[k]):
            craft_rubric_lines.append(f"  - Level {lvl} ({int(ANCHORS_6[lvl]*100)}%): {desc}")

    return f"""You are a strict, objective, completely anonymous video editing evaluation expert. You are conducting [Stage 1: Blinded First-Time Viewer Retelling & Craft Forensics].
You have NEVER seen the source video. Do NOT use outside world knowledge to fill in any character, number, causal link, or outcome not communicated in the candidate video. Base your evaluation strictly on what you actually see and hear during a single watch at normal playback speed.

## Public Task Requirements
{ctx["instruction_text"]}
- Task profile: {profile}
- Contract target duration: {lo_s}-{hi_s} seconds; actual candidate duration: {duration_s:.1f} seconds
{profile_note}
## Evaluation Principles (Must Be Strictly Followed)
{OFFICIAL_METHOD}

## Evaluation Task 1: Core Delivery Gate (`gate`)
Gate definition: {rubric["gate"]}
Mark `failed: true` ONLY for hard failures: prolonged black/corrupted/unwatchable video, completely unrelated or wrong source footage, or completely incomprehensible fragmented/nonsensical cuts that totally destroy the summary deliverable. Do NOT falsely mark ordinary poor quality or incomplete coverage as gate failed; instead, score those accurately with low levels in the dimensions below.

## Evaluation Task 2: Blinded Viewer Free Retelling (`retelling`)
In 100-250 words of English, faithfully retell what a first-time viewer who has never seen the source video actually understood after watching this candidate once at normal speed. If any part was unclear or jumped logically, explicitly state where comprehension broke down instead of rationalizing on behalf of the video.

## Evaluation Task 3: Four Independent Retelling Units (`blind_retelling`, integer level 0-4 each)
Mapping for this task:
- `orientation` ({unit_map["orientation"]})
- `mechanism` ({unit_map["mechanism"]})
- `evidence` ({unit_map["evidence"]})
- `resolution` ({unit_map["resolution"]})

Strict 5-level scale (0=0%, 1=20%, 2=45%, 3=70%, 4=100%):
- Level 0: Missing, self-contradictory, or requires the viewer to guess using outside background knowledge.
- Level 1: Only scattered topic words, chapter titles, or disconnected shots/quotes.
- Level 2: Conveys basic surface facts, but key actors, causal chains, supporting links, or boundary conditions still require guessing (isolated numbers, slogans, or unelaborated title cards cap at Level 2).
- Level 3: Overall gist can be retold, but the main spine has clear missing links, unclear turning points/references, or incomplete conclusions/responses.
- Level 4: A first-time viewer can independently and accurately retell the unit's core content and contextual relationships solely from the candidate's dialogue, visuals, and title cards, with no material ambiguity. Note: because long-form summaries operate within a target duration, omitting minor subplots or earlier backstory is expected; as long as the main spine and necessary context for this unit are clearly communicated without requiring outside guesswork, award Level 4 rather than artificially capping at Level 3.

[Anti-Partial-Clip Red Line]: This task requires a **full-program summary** of the complete source video (matching the public task title and all requirements). If the candidate merely excerpts a single local segment, one sub-topic, or one Q&A over a single static slide while plainly omitting other core subjects named in the task, then even if that local excerpt is clear, all four retelling units must cap at Levels 1-2 and MUST NOT receive Levels 3-4.

For each unit, provide valid in-video timestamp seconds `seconds` (within 0 to {duration_s:.1f}), `evidence` quoting in-video dialogue/subtitles/visuals, and `limitation` identifying concrete shortcomings or confirming no material limitation.

## Evaluation Task 4: Delivery Craft Dimensions (`craft`, integer level 0-5 each)
Strictly apply the 0-5 contract anchors below to distinguish polished deliverables, ordinary watchable cuts, and rough splices:
- **Level 5 (100%)**: Nearly flawless across early, middle, and late sections; seamless transitions, text and visuals never compete, highly restrained and accurate audiovisual execution.
- **Level 4 (80%)**: "Ready to deliver with only minor polish." For example: overall editing flows naturally with only occasional seams to refine; subtitles, title cards, and identity/attribution bars are well-formatted and readable on first watch with only rare non-critical flaws; sound, visuals, and pacing align and shots mostly serve the active storyline. **If a candidate genuinely meets Level 4 with cross-segment evidence (early/middle/late), award Level 4 rather than lumping polished cuts together with rough cuts at Level 3.**
- **Level 3 (60%)**: "Watchable in one pass, with clear rework items" (e.g., clipped words, dangling references, several abrupt hard cuts, local subtitle collisions with burned-in text or hard-to-read long lines, or filler shots padding time).
- **Level 2 (35%) and below**: Multiple mid-sentence hard cuts or mismatches, persistent subtitle occlusion/overlap or lack of essential readability, or clearly feels like a collage of disconnected clips.

Dimension anchors:
{chr(10).join(craft_rubric_lines)}

## Evaluation Task 5: Independent Technical Delivery Incidents (`incidents`)
Record ONLY purely technical delivery faults that are NOT already accounted for in the three craft dimensions and can be independently located and fixed. `code` is strictly restricted to one of:
- `render_gap`: unintended black frames, frozen frames, unexplained dead-silence dropouts, decoding artifacts/green screens
- `export_overlay`: unrequested software watermarks, editor UI/export banners, unreplaced template placeholder text
- `unrequested_audio`: unrequested background music that clearly interferes with comprehension, severe distortion/clipping, clearly erroneous AI narration or audio bleed
- `duplicate_block`: accidentally repeated footage segments, duplicated audio, or duplicated subtitle blocks
If there are no such independent technical incidents, return an empty array `[]`. Do NOT double-count ordinary stiff editing, clipped words, or mediocre layout as incidents.

## Output Format
Return ONLY a valid JSON object with the exact schema below (no extra prose):
{{
  "gate": {{
    "failed": false,
    "reason": "",
    "evidence": [{{"start": 0.0, "end": 5.0, "observation": "..."}}]
  }},
  "retelling": "100-250 word blinded first-time viewer retelling",
  "blind_retelling": {{
    "orientation": {{"level": 0, "seconds": [0.0], "evidence": "...", "limitation": "..."}},
    "mechanism": {{"level": 0, "seconds": [0.0], "evidence": "...", "limitation": "..."}},
    "evidence": {{"level": 0, "seconds": [0.0], "evidence": "...", "limitation": "..."}},
    "resolution": {{"level": 0, "seconds": [0.0], "evidence": "...", "limitation": "..."}}
  }},
  "craft": {{
    "continuity": {{"level": 3, "reason": "...", "evidence": [{{"start": 0.0, "end": 10.0, "observation": "..."}}]}},
    "readability": {{"level": 3, "reason": "...", "evidence": [{{"start": 0.0, "end": 10.0, "observation": "..."}}]}},
    "voice": {{"level": 3, "reason": "...", "evidence": [{{"start": 0.0, "end": 10.0, "observation": "..."}}]}}
  }},
  "incidents": [
    {{"code": "render_gap", "root_cause_id": "rc_1", "severity": "visible", "start": 10.0, "end": 13.0, "cause": "...", "impact": "..."}}
  ]
}}
"""


def build_stage2_prompt(
    ctx: dict[str, Any],
    duration_s: float,
    stage1_parsed: dict[str, Any],
) -> str:
    contract = ctx["contract"]
    profile = contract["rubric_profile"]
    unit_labels = contract["independent_retelling_units"]
    unit_map = dict(zip(RETELL_KEYS, unit_labels))
    rubric = contract["rubric"]
    fid_anchors = rubric["anchors"]["fidelity"]

    fid_lines = [f"  - Level {lvl} ({int(ANCHORS_6[lvl]*100)}%): {desc}" for lvl, desc in enumerate(fid_anchors)]
    gt_text = _format_source_ground_truth(ctx)

    s1_summary = {
        "retelling": stage1_parsed.get("retelling", ""),
        "blind_retelling": {
            k: {
                "level": stage1_parsed["blind_retelling"][k]["level"],
                "seconds": stage1_parsed["blind_retelling"][k]["seconds"],
                "evidence": stage1_parsed["blind_retelling"][k]["evidence"],
                "limitation": stage1_parsed["blind_retelling"][k]["limitation"],
            }
            for k in RETELL_KEYS
        },
    }

    profile_fid_note = ""
    if profile == "visual_fiction":
        profile_fid_note = (
            "\n[visual_fiction Fidelity Red Line]: The source film is a non-dialogue visual narrative. "
            "If candidate editorial title cards or narration fabricate spoken dialogue, psychological motives, "
            "or false historical conclusions not present in the source film, fidelity MUST be strictly capped at <= Level 2.\n"
        )

    return f"""You are a strict fact-checking and source-provenance video auditing expert. You are conducting [Stage 2: Source Fidelity (`fidelity`) & Independent Source Corroboration (`source_corroboration`) Against Frozen Source Ground Truth].
Watch the anonymous candidate video (duration {duration_s:.1f} seconds) alongside what the blinded Stage 1 viewer actually received, and cross-check every item against the frozen source ground truth below.

## Public Task Requirements
{ctx["instruction_text"]}
- Task profile: {profile}
{profile_fid_note}
## Stage 1 Blinded Viewer Retelling (What a First-Time Viewer Actually Received)
{json.dumps(s1_summary, ensure_ascii=False, indent=2)}

{gt_text}

## Audit Task 1: Same-Source Verification (`source_gate`)
Confirm whether the candidate video is actually constructed from this task's source footage. If it clearly uses unrelated footage or purely generated visuals unrelated to the source, set `is_same_source: false`. List matched source anchor IDs in `matched_source_anchors` (e.g., `["N001", "N018"]`).

## Audit Task 2: Source Fidelity (`fidelity`, integer level 0-5)
Definition: {rubric["dimensions"]["fidelity"]}
Note: `fidelity` acts as a weakest-link cap (`core = min(mean_clarity, fidelity)`). Strictly separate high, medium, and low fidelity; do not hand out lenient high scores.
Strict 6-level anchors:
{chr(10).join(fid_lines)}

Verification Checklist (log every confirmed issue in `violations` and strictly lower the level):
1. **Fabrication / Reversal / Misattribution**: Inventing causal links, motives, numbers, or identities not in the source; attributing speaker A's statement to speaker B; or quoting out of context to invert the source's stance -> cap at Levels 0-2.
2. **Cherry-Picking / Passing a Single Excerpt Off as a Full Summary**: Comparing against the frozen source ground truth spanning early, middle, and late themes/anchors, if the candidate only excerpts a single local segment, sub-topic, or single Q&A block (e.g., covering only 1-2 local anchors of an entire lecture/documentary/film while ignoring the rest of the core arc), that is severe scope distortion -> cap `fidelity` at Levels 2-3 AND cap both `source_corroboration` units below at Levels 1-2.
3. **Missing Attribution, Source, Year, Chronology, or Crucial Qualifiers**: e.g., citing claims/data without stating who said them or what year/scope they cover; presenting one interviewee's personal view as the film's settled conclusion; stripping crucial source caveats or counter-conditions; or over-generalizing in editorial title cards -> if at least one clear omission or ambiguity occurs, cap at Level 3 (60%).
4. **Level 4 (80%)**: Covers the full main arc; major claims, subjects, numbers, dates, order, and causality verify back to the source with only minor imprecision and zero distortion.
5. **Level 5 (100%)**: Extremely strict. Covers the full main arc and every key assertion, attribution, quote, timeline, and source caveat/objection is faithfully locatable, with zero distortion, zero over-generalization, and zero dropped critical qualifiers.

## Audit Task 3: Independent Source Corroboration (`source_corroboration`, ONLY `mechanism` and `evidence`, integer level 0-4 each)
Against the frozen source ground truth, independently verify whether the candidate's presentation of the two units below covers the full core arc, is backed by authentic source evidence, and provides sufficient explanatory depth (guarding against conclusion-only title cards without source proof, isolated numbers/clips detached from causal context, and single-excerpt cherry-picking passed off as a full summary):
- `mechanism` ({unit_map["mechanism"]}): Does the candidate's causal chain, conflict driver, or reasoning workflow genuinely come from the source and preserve the real links among drivers, process, and outcomes?
- `evidence` ({unit_map["evidence"]}): Do the candidate's concrete cases, numbers, key turning points, or worked examples map back to source anchors/audio proof with attribution and context that genuinely support the claims?

Strict 5-level scale (0=0%, 1=20%, 2=45%, 3=70%, 4=100%):
- Level 0: Completely absent, contradicts the source, or relies solely on unsupported editorial summaries instead of source evidence.
- Level 1: Touches only minimal source fragments, leaving causal/supporting links unverifiable.
- Level 2: Traces a basic fact back to the source, but as an isolated number/clip lacking attribution/context, or with broken key links.
- Level 3: Backed by clearly locatable source clips/quotes/visuals, but still has clear gaps in depth, attribution completeness, or coverage.
- Level 4: Fully and faithfully supports the core mechanism or key examples with locatable source proof (multiple anchors or sufficiently complete clip context) without requiring viewer guesswork or distorting the source (a summary need not cover all dozen source anchors; Level 4 is appropriate when the core driver chain or key examples are solidly grounded in source proof with clear attribution and intact context).

## Output Format
Return ONLY a valid JSON object (no extra prose):
{{
  "source_gate": {{
    "is_same_source": true,
    "reason": "...",
    "matched_source_anchors": ["N001"]
  }},
  "fidelity": {{
    "level": 3,
    "reason": "...",
    "violations": ["Return empty array if none; otherwise list candidate timestamp and the source conflict or dropped qualifier/attribution"],
    "evidence": [{{"start": 0.0, "end": 15.0, "observation": "Candidate timestamp + matched source anchor / verification finding"}}]
  }},
  "source_corroboration": {{
    "mechanism": {{
      "level": 3,
      "matched_anchor_ids": ["N018"],
      "seconds": [30.0],
      "evidence": "...",
      "limitation": "..."
    }},
    "evidence": {{
      "level": 3,
      "matched_anchor_ids": ["N032"],
      "seconds": [60.0],
      "evidence": "...",
      "limitation": "..."
    }}
  }}
}}
"""


def _clamp_seconds(vals: Any, duration_s: float) -> list[float]:
    if not isinstance(vals, list):
        return []
    out = []
    for v in vals:
        if isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= float(v) <= duration_s + 1.0:
            out.append(round(min(duration_s, max(0.0, float(v))), 2))
    return out


def _validate_stage1(parsed: Any, duration_s: float) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError("Stage 1 output is not a JSON object")
    gate = parsed.get("gate")
    if not isinstance(gate, dict) or not isinstance(gate.get("failed"), bool):
        raise ValueError("Stage 1 missing valid gate.failed boolean")
    retelling = str(parsed.get("retelling") or "").strip()
    if not retelling and not gate["failed"]:
        raise ValueError("Stage 1 missing retelling text")

    br = parsed.get("blind_retelling")
    if not isinstance(br, dict) or set(br.keys()) != set(RETELL_KEYS):
        raise ValueError(f"Stage 1 blind_retelling keys mismatch: {list(br.keys()) if isinstance(br, dict) else type(br)}")
    clean_br: dict[str, Any] = {}
    for k in RETELL_KEYS:
        item = br[k]
        lvl = item.get("level")
        if type(lvl) is not int or not (0 <= lvl <= 4):
            raise ValueError(f"Stage 1 blind_retelling.{k}.level invalid: {lvl}")
        ev = str(item.get("evidence") or "").strip()
        if not ev and not gate["failed"]:
            raise ValueError(f"Stage 1 blind_retelling.{k} missing evidence")
        clean_br[k] = {
            "level": lvl,
            "seconds": _clamp_seconds(item.get("seconds"), duration_s),
            "evidence": ev,
            "limitation": str(item.get("limitation") or "").strip(),
        }

    craft = parsed.get("craft")
    if not isinstance(craft, dict) or set(craft.keys()) != set(CRAFT_KEYS):
        raise ValueError(f"Stage 1 craft keys mismatch: {list(craft.keys()) if isinstance(craft, dict) else type(craft)}")
    clean_craft: dict[str, Any] = {}
    for k in CRAFT_KEYS:
        item = craft[k]
        lvl = item.get("level")
        if type(lvl) is not int or not (0 <= lvl <= 5):
            raise ValueError(f"Stage 1 craft.{k}.level invalid: {lvl}")
        reason = str(item.get("reason") or "").strip()
        evs = item.get("evidence") or []
        if not reason and not gate["failed"]:
            raise ValueError(f"Stage 1 craft.{k} missing reason")
        clean_evs = []
        for w in evs:
            if not isinstance(w, dict):
                continue
            obs = str(w.get("observation") or "").strip()
            if not obs:
                continue
            s = max(0.0, min(duration_s, float(w.get("start", 0.0))))
            e = max(s, min(duration_s + 0.5, float(w.get("end", s))))
            clean_evs.append({"start": round(s, 2), "end": round(e, 2), "observation": obs})
        clean_craft[k] = {"level": lvl, "reason": reason, "evidence": clean_evs}

    gate_evs = []
    for w in gate.get("evidence") or []:
        if isinstance(w, dict) and str(w.get("observation") or "").strip():
            s = max(0.0, min(duration_s, float(w.get("start", 0.0))))
            e = max(s, min(duration_s + 0.5, float(w.get("end", s))))
            gate_evs.append({"start": round(s, 2), "end": round(e, 2), "observation": str(w["observation"]).strip()})

    return {
        "gate": {
            "failed": bool(gate["failed"]),
            "reason": str(gate.get("reason") or "").strip(),
            "evidence": gate_evs,
        },
        "retelling": retelling,
        "blind_retelling": clean_br,
        "craft": clean_craft,
        "incidents": parsed.get("incidents") if isinstance(parsed.get("incidents"), list) else [],
    }


def _validate_stage2(parsed: Any, duration_s: float) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError("Stage 2 output is not a JSON object")
    sg = parsed.get("source_gate")
    if not isinstance(sg, dict) or not isinstance(sg.get("is_same_source"), bool):
        raise ValueError("Stage 2 missing valid source_gate.is_same_source boolean")

    fid = parsed.get("fidelity")
    if not isinstance(fid, dict):
        raise ValueError("Stage 2 missing fidelity object")
    flvl = fid.get("level")
    if type(flvl) is not int or not (0 <= flvl <= 5):
        raise ValueError(f"Stage 2 fidelity.level invalid: {flvl}")
    freason = str(fid.get("reason") or "").strip()
    if not freason:
        raise ValueError("Stage 2 fidelity missing reason")
    fevs = []
    for w in fid.get("evidence") or []:
        if isinstance(w, dict) and str(w.get("observation") or "").strip():
            s = max(0.0, min(duration_s, float(w.get("start", 0.0))))
            e = max(s, min(duration_s + 0.5, float(w.get("end", s))))
            fevs.append({"start": round(s, 2), "end": round(e, 2), "observation": str(w["observation"]).strip()})

    sc = parsed.get("source_corroboration")
    if not isinstance(sc, dict) or set(sc.keys()) != set(CORROB_KEYS):
        raise ValueError(f"Stage 2 source_corroboration keys mismatch: {list(sc.keys()) if isinstance(sc, dict) else type(sc)}")
    clean_sc: dict[str, Any] = {}
    for k in CORROB_KEYS:
        item = sc[k]
        lvl = item.get("level")
        if type(lvl) is not int or not (0 <= lvl <= 4):
            raise ValueError(f"Stage 2 source_corroboration.{k}.level invalid: {lvl}")
        ev = str(item.get("evidence") or "").strip()
        if not ev:
            raise ValueError(f"Stage 2 source_corroboration.{k} missing evidence")
        clean_sc[k] = {
            "level": lvl,
            "matched_anchor_ids": [str(x) for x in (item.get("matched_anchor_ids") or [])],
            "seconds": _clamp_seconds(item.get("seconds"), duration_s),
            "evidence": ev,
            "limitation": str(item.get("limitation") or "").strip(),
        }

    return {
        "source_gate": {
            "is_same_source": bool(sg["is_same_source"]),
            "reason": str(sg.get("reason") or "").strip(),
            "matched_source_anchors": [str(x) for x in (sg.get("matched_source_anchors") or [])],
        },
        "fidelity": {
            "level": flvl,
            "reason": freason,
            "violations": [str(v).strip() for v in (fid.get("violations") or []) if str(v).strip()],
            "evidence": fevs,
        },
        "source_corroboration": clean_sc,
    }


def compute_p08_score(
    stage1: dict[str, Any],
    stage2: dict[str, Any],
    duration_s: float,
    duration_range_s: list[float] | tuple[float, float],
) -> tuple[float, dict[str, Any]]:
    """Apply the exact P08 scoring formula."""
    lo_s, hi_s = float(duration_range_s[0]), float(duration_range_s[1])
    dur_ded = duration_penalty(duration_s, lo_s, hi_s, step_s=5.0, pts_per_step=2)

    inc_ded, kept_incidents = deduplicate_incidents(
        stage1.get("incidents", []),
        duration_s,
        allowed_codes=ALLOWED_INCIDENT_CODES,
    )
    total_ded = inc_ded + dur_ded

    retell_levels = {u: stage1["blind_retelling"][u]["level"] for u in RETELL_KEYS}
    corrob_levels = {u: stage2["source_corroboration"][u]["level"] for u in CORROB_KEYS}
    craft_levels = {k: stage1["craft"][k]["level"] for k in CRAFT_KEYS}
    fid_level = stage2["fidelity"]["level"]

    retell_scores = {u: ANCHORS_5[retell_levels[u]] for u in RETELL_KEYS}
    corrob_scores = {u: ANCHORS_5[corrob_levels[u]] for u in CORROB_KEYS}
    clarity = {
        "orientation": retell_scores["orientation"],
        "mechanism": mean([retell_scores["mechanism"], corrob_scores["mechanism"]]),
        "evidence": mean([retell_scores["evidence"], corrob_scores["evidence"]]),
        "resolution": retell_scores["resolution"],
    }
    clarity_mean = mean(clarity.values())
    fidelity = ANCHORS_6[fid_level]
    core = min(clarity_mean, fidelity)

    craft_scores = {k: ANCHORS_6[craft_levels[k]] for k in CRAFT_KEYS}
    delivery = (craft_scores["continuity"] * craft_scores["readability"] * craft_scores["voice"]) ** (1.0 / 3.0)

    gate_failed = bool(stage1["gate"]["failed"]) or (not bool(stage2["source_gate"]["is_same_source"]))
    gate_reason = ""
    if stage1["gate"]["failed"]:
        gate_reason = f"stage1_gate: {stage1['gate']['reason']}"
    elif not stage2["source_gate"]["is_same_source"]:
        gate_reason = f"source_mismatch: {stage2['source_gate']['reason']}"

    if gate_failed:
        final_score = 0.0
        alt_mvp_score = 0.0
    else:
        final_score = round2(max(0.0, 100.0 * core * delivery - total_ded))
        alt_mvp_score = round2(max(0.0, 100.0 * core * (0.8 + 0.2 * delivery) - total_ded))

    factors = {
        "gate_failed": gate_failed,
        "gate_reason": gate_reason,
        "duration_s": round(duration_s, 2),
        "duration_range_s": [lo_s, hi_s],
        "retell_levels": retell_levels,
        "corrob_levels": corrob_levels,
        "clarity": {k: round(v, 4) for k, v in clarity.items()},
        "clarity_mean": round(clarity_mean, 4),
        "fidelity_level": fid_level,
        "fidelity": fidelity,
        "core": round(core, 4),
        "craft_levels": craft_levels,
        "craft_scores": craft_scores,
        "delivery": round(delivery, 4),
        "incident_deduction": inc_ded,
        "duration_deduction": dur_ded,
        "total_deduction": total_ded,
        "kept_incidents": kept_incidents,
        "formula_score": final_score,
        "diagnostic_mvp_delivery_formula_score": alt_mvp_score,
    }
    return final_score, factors


def evaluate_video_file(
    *,
    task_id: str,
    label_id: str,
    video_path: str | Path,
    candidate_sha256: str,
    manifest_sha256: str,
    ctx: dict[str, Any] | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Evaluate a single anonymized video file on a P08 task.

    NOTE: `label_id` is stored ONLY in the returned receipt, NEVER sent to Neon!
    """
    t0 = time.time()
    ctx = ctx if ctx is not None else load_task_context(task_id)
    contract = ctx["contract"]
    lo_s, hi_s = contract["duration_range_s"]

    vpath = Path(video_path)
    if not vpath.is_file():
        return {
            "family": "P08",
            "task_id": task_id,
            "system": label_id,
            "rule_version": RULE_VERSION,
            "status": "error",
            "score": None,
            "error": f"Video file not found: {vpath}",
            "candidate_sha256": candidate_sha256,
            "manifest_sha256": manifest_sha256,
        }

    try:
        probe = ffprobe_info(vpath)
    except Exception as exc:
        return {
            "family": "P08",
            "task_id": task_id,
            "system": label_id,
            "rule_version": RULE_VERSION,
            "status": "error",
            "score": None,
            "error": f"ffprobe failed: {exc}",
            "candidate_sha256": candidate_sha256,
            "manifest_sha256": manifest_sha256,
        }

    duration_s = float(probe["duration_s"])
    if not probe["has_video"] or duration_s <= 0.0:
        return {
            "family": "P08",
            "task_id": task_id,
            "system": label_id,
            "rule_version": RULE_VERSION,
            "status": "scored",
            "score": 0.0,
            "alt_mvp_score": 0.0,
            "candidate_sha256": candidate_sha256,
            "manifest_sha256": manifest_sha256,
            "rubric_profile": contract["rubric_profile"],
            "factors": {
                "gate_failed": True,
                "gate_reason": "unplayable_or_no_video_stream",
                "duration_s": round(duration_s, 2),
                "duration_range_s": [lo_s, hi_s],
                "formula_score": 0.0,
                "diagnostic_mvp_delivery_formula_score": 0.0,
            },
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Exact mathematical duration kill-switch: if duration_ded >= 100, score is guaranteed 0.00!
    dur_ded = duration_penalty(duration_s, lo_s, hi_s, step_s=5.0, pts_per_step=2)
    if dur_ded >= 100:
        return {
            "family": "P08",
            "task_id": task_id,
            "system": label_id,
            "rule_version": RULE_VERSION,
            "status": "scored",
            "score": 0.0,
            "alt_mvp_score": 0.0,
            "candidate_sha256": candidate_sha256,
            "manifest_sha256": manifest_sha256,
            "rubric_profile": contract["rubric_profile"],
            "factors": {
                "gate_failed": True,
                "gate_reason": (
                    f"extreme_duration_violation: {duration_s:.1f}s vs contract [{lo_s}, {hi_s}]s "
                    f"(duration_deduction={dur_ded} >= 100, guaranteed 0.00)"
                ),
                "duration_s": round(duration_s, 2),
                "duration_range_s": [lo_s, hi_s],
                "duration_deduction": dur_ded,
                "total_deduction": dur_ded,
                "formula_score": 0.0,
                "diagnostic_mvp_delivery_formula_score": 0.0,
            },
            "media_probe": {k: v for k, v in probe.items() if k != "raw"},
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Encode anonymized video once for both Stage 1 and Stage 2
    mp4_bytes = encode_anonymized_video(
        vpath,
        candidate_sha256=candidate_sha256,
        duration_s=duration_s,
        has_audio=bool(probe["has_audio"]),
    )
    video_part = inline_part("video/mp4", mp4_bytes)

    # ---- Stage 1: Blinded First-View Retelling + Craft + Incidents ----
    s1_prompt = build_stage1_prompt(ctx, duration_s)
    s1_parts = [text_part(s1_prompt), video_part]
    s1_resp = None
    stage1 = None
    last_s1_err: Exception | None = None
    for attempt in range(2):
        s1_resp = call_neon_json(
            s1_parts,
            cache_namespace="p08_stage1_blind",
            rule_version=RULE_VERSION,
            thinking_level="MEDIUM",
            max_output_tokens=16000,
            temperature=0.0,
            force_refresh=force_refresh or (attempt > 0),
        )
        try:
            stage1 = _validate_stage1(s1_resp["parsed"], duration_s)
            break
        except Exception as exc:
            last_s1_err = exc
    if stage1 is None or s1_resp is None:
        raise RuntimeError(f"Stage 1 schema validation failed: {last_s1_err}")

    # ---- Stage 2: Source Fidelity & Independent Corroboration ----
    s2_prompt = build_stage2_prompt(ctx, duration_s, stage1)
    s2_parts = [text_part(s2_prompt), video_part]
    s2_resp = None
    stage2 = None
    last_s2_err: Exception | None = None
    for attempt in range(2):
        s2_resp = call_neon_json(
            s2_parts,
            cache_namespace="p08_stage2_fidelity",
            rule_version=RULE_VERSION,
            thinking_level="MEDIUM",
            max_output_tokens=16000,
            temperature=0.0,
            force_refresh=force_refresh or (attempt > 0),
        )
        try:
            stage2 = _validate_stage2(s2_resp["parsed"], duration_s)
            break
        except Exception as exc:
            last_s2_err = exc
    if stage2 is None or s2_resp is None:
        raise RuntimeError(f"Stage 2 schema validation failed: {last_s2_err}")

    final_score, factors = compute_p08_score(
        stage1=stage1,
        stage2=stage2,
        duration_s=duration_s,
        duration_range_s=contract["duration_range_s"],
    )

    return {
        "family": "P08",
        "task_id": task_id,
        "system": label_id,
        "rule_version": RULE_VERSION,
        "status": "scored",
        "score": final_score,
        "alt_mvp_score": factors["diagnostic_mvp_delivery_formula_score"],
        "candidate_sha256": candidate_sha256,
        "manifest_sha256": manifest_sha256,
        "rubric_profile": contract["rubric_profile"],
        "factors": factors,
        "stage1_blind": stage1,
        "stage2_fidelity": stage2,
        "neon_cache": {
            "stage1_cache_key": s1_resp.get("cache_key"),
            "stage1_cached": bool(s1_resp.get("cached")),
            "stage1_model": s1_resp.get("modelVersion"),
            "stage1_usage": s1_resp.get("usageMetadata"),
            "stage2_cache_key": s2_resp.get("cache_key"),
            "stage2_cached": bool(s2_resp.get("cached")),
            "stage2_model": s2_resp.get("modelVersion"),
            "stage2_usage": s2_resp.get("usageMetadata"),
            "encoded_video_bytes": len(mp4_bytes),
        },
        "media_probe": {k: v for k, v in probe.items() if k != "raw"},
        "elapsed_s": round(time.time() - t0, 2),
    }


def evaluate_candidate(
    entry: dict[str, Any],
    *,
    ctx_cache: dict[str, dict[str, Any]],
    skip_existing: bool = True,
    force_refresh: bool = False,
    save_to_scores: bool = True,
) -> dict[str, Any]:
    task_id = entry["task_id"]
    sys_id = entry["system"]
    status = entry["status"]

    if status == "terminal_zero":
        receipt = {
            "family": "P08",
            "task_id": task_id,
            "system": sys_id,
            "rule_version": RULE_VERSION,
            "status": "terminal_zero",
            "score": 0.0,
            "alt_mvp_score": 0.0,
            "candidate_sha256": entry.get("candidate_sha256"),
            "manifest_sha256": entry.get("manifest_sha256"),
            "terminal_zero": entry.get("terminal_zero"),
        }
        if save_to_scores:
            save_receipt("P08", task_id, sys_id, receipt)
        return receipt

    if status != "ready":
        return {
            "family": "P08",
            "task_id": task_id,
            "system": sys_id,
            "rule_version": RULE_VERSION,
            "status": status,
            "score": None,
            "candidate_sha256": entry.get("candidate_sha256"),
            "manifest_sha256": entry.get("manifest_sha256"),
        }

    csha = entry["candidate_sha256"] or sha256_file(entry["video_path"])

    if skip_existing and save_to_scores and not force_refresh:
        existing = load_receipt("P08", task_id, sys_id)
        if (
            existing
            and existing.get("status") == "scored"
            and existing.get("rule_version") == RULE_VERSION
            and existing.get("candidate_sha256") == csha
        ):
            return existing

    try:
        ctx = ctx_cache[task_id]
        receipt = evaluate_video_file(
            task_id=task_id,
            label_id=sys_id,
            video_path=entry["video_path"],
            candidate_sha256=csha,
            manifest_sha256=entry.get("manifest_sha256", ""),
            ctx=ctx,
            force_refresh=force_refresh,
        )
    except Exception as exc:
        receipt = {
            "family": "P08",
            "task_id": task_id,
            "system": sys_id,
            "rule_version": RULE_VERSION,
            "status": "error",
            "score": None,
            "error": str(exc),
            "candidate_sha256": csha,
            "manifest_sha256": entry.get("manifest_sha256"),
        }

    if save_to_scores:
        save_receipt("P08", task_id, sys_id, receipt)
    return receipt


def run_full(args: argparse.Namespace) -> None:
    tasks = args.tasks or get_family_tasks("P08")
    cands = collect_family_candidates("P08", task_ids=tasks, systems=args.systems)
    active = [c for c in cands if c["status"] in ("ready", "terminal_zero")]
    pending = [c for c in cands if c["status"] not in ("ready", "terminal_zero")]

    ctx_cache = {tid: load_task_context(tid) for tid in sorted({c["task_id"] for c in active})}
    print(f"=== P08 Full Run ({RULE_VERSION}) ===", flush=True)
    print(
        f"Tasks: {len(tasks)} | Active slots: {len(active)} (pending/missing skipped: {len(pending)}) | Workers: {args.workers}",
        flush=True,
    )

    t0 = time.time()
    done = 0

    def _worker(ent: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        rec = evaluate_candidate(
            ent,
            ctx_cache=ctx_cache,
            skip_existing=not args.force,
            force_refresh=args.force,
            save_to_scores=True,
        )
        done += 1
        print(
            f"  [{done:3d}/{len(active)}] {rec['task_id']} {rec['system']:15s} "
            f"score={rec.get('score')} status={rec['status']} elapsed={rec.get('elapsed_s')}s",
            flush=True,
        )
        return rec

    results = run_parallel(active, _worker, max_workers=args.workers)
    errs = [e for _, _, e in results if e is not None]
    summary = summarize_family("P08", write_report=True)
    print(f"\nCompleted in {time.time() - t0:.1f}s | Unhandled worker errors: {len(errs)}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FrontierCutBench P08 Long-form Summary Two-Stage Blinded Evaluator")
    p.add_argument("--mode", choices=("run",), default="run")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tasks", nargs="*", default=None, help="Optional subset of P08 task IDs")
    p.add_argument("--systems", nargs="*", default=None, help="Optional subset of system IDs")
    p.add_argument("--force", action="store_true", help="Re-evaluate ignoring cached receipts & VLM cache")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_full(args)


if __name__ == "__main__":
    main()
