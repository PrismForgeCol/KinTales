"""Parse [IMAGE]/[WRITING]/[OTHER] DEV feedback, maintain learned skill playbooks, and log feedback."""
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / "knowledge" / "learned_skills"
WRITING_SKILLS_PATH = SKILLS_DIR / "writing_skills.md"
IMAGE_SKILLS_PATH = SKILLS_DIR / "image_skills.md"
OTHER_NOTES_PATH = SKILLS_DIR / "other_notes.md"
FEEDBACK_LOG_PATH = ROOT / "knowledge" / "feedback_log.jsonl"

MAX_ACTIVE_RULES = 15
MAX_OTHER_NOTES = 40

HEADERS = {
    "writing": (
        "# KinTales Learned Writing Skills\n\n"
        "<!-- Auto-maintained by KinTales DEV Feedback Loop (max 15 concise reusable rules). You can freely edit or prune rules here. -->\n\n"
    ),
    "image": (
        "# KinTales Learned Image & Illustration Skills\n\n"
        "<!-- Auto-maintained by KinTales DEV Feedback Loop (max 15 concise reusable rules). You can freely edit or prune rules here. -->\n\n"
    ),
    "other": (
        "# KinTales Product & Pipeline Notes ([OTHER] Feedback)\n\n"
        "<!-- Auto-maintained from [OTHER] and end-of-story DEV feedback. Not injected into AI generation prompts. -->\n\n"
    ),
}

TAG_RE = re.compile(r"\[\s*(IMAGE|WRITING|OTHER)\s*\]\s*:?", re.IGNORECASE)


def parse_feedback_tags(raw_text: str) -> Dict[str, str]:
    """Extract [IMAGE], [WRITING], and [OTHER] sections from a freeform feedback string."""
    text = (raw_text or "").strip()
    buckets: Dict[str, List[str]] = {"image": [], "writing": [], "other": []}
    if not text:
        return {k: "" for k in buckets}

    matches = list(TAG_RE.finditer(text))
    if not matches:
        return {"image": "", "writing": "", "other": text}

    # Any leading untagged text goes into 'other'
    prefix = text[: matches[0].start()].strip()
    if prefix:
        buckets["other"].append(prefix)

    for idx, m in enumerate(matches):
        key = m.group(1).lower()
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        chunk = text[start:end].strip()
        if chunk:
            buckets[key].append(chunk)

    return {k: "\n".join(v).strip() for k, v in buckets.items()}


def _read_bullets(path: Path) -> List[str]:
    if not path.exists():
        return []
    rules: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("- ") and len(s) > 2:
            rules.append(s[2:].strip())
    return rules


def _write_bullets(path: Path, kind: str, items: List[str], cap: int) -> List[str]:
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    cleaned: List[str] = []
    seen = set()
    for item in items:
        s = re.sub(r"\s+", " ", str(item or "").strip().lstrip("-•*").strip())
        if not s:
            continue
        low = s.lower()
        if low in seen:
            continue
        seen.add(low)
        cleaned.append(s)
        if len(cleaned) >= cap:
            break
    body = "".join(f"- {rule}\n" for rule in cleaned)
    path.write_text(HEADERS[kind] + body, encoding="utf-8")
    return cleaned


def load_all_skills() -> Dict[str, List[str]]:
    return {
        "writing": _read_bullets(WRITING_SKILLS_PATH),
        "image": _read_bullets(IMAGE_SKILLS_PATH),
        "other": _read_bullets(OTHER_NOTES_PATH),
    }


def format_writing_skills_prompt() -> str:
    rules = _read_bullets(WRITING_SKILLS_PATH)
    if not rules:
        return ""
    return "Learned KinTales writing guidelines (follow strictly): " + " ".join(f"({i + 1}) {r}" for i, r in enumerate(rules))


def format_image_skills_prompt() -> str:
    rules = _read_bullets(IMAGE_SKILLS_PATH)
    if not rules:
        return ""
    return "Learned KinTales illustration rules: " + "; ".join(rules) + "."


def append_feedback_log(entry: Dict[str, Any]) -> None:
    FEEDBACK_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **entry}
    with FEEDBACK_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


async def distill_and_update_skills(
    parsed: Dict[str, str],
    context: Dict[str, Any],
    llm_call: Callable[[str, str, int], Awaitable[str]],
) -> Dict[str, Any]:
    """Use the Story LLM to merge generalizable lessons into learned_skills/*.md without prompt bloat."""
    current = load_all_skills()
    if not any(parsed.values()):
        return {"updated": False, "summary": "No feedback text provided.", "skills": current}

    system = (
        "You maintain KinTales' compact learned skill playbooks for children's story writing and illustration. "
        "Your job is to inspect new editorial feedback and decide what is a ONE-OFF fix for a single page vs. "
        "a REUSABLE rule that improves future stories and illustrations. "
        "Do not generalize a local cast restriction into a ban on guests. New characters are welcome. "
        "For Hall matches preserve existing identities. Never store names or personal details from a story as global rules. "
        "Merge duplicates, resolve contradictions in favor of the latest feedback, and keep every rule short and actionable. "
        "Return ONLY valid compact JSON with keys: writing_rules (array, max 15), image_rules (array, max 15), "
        "other_notes (array, max 40), learned_summary (short 1-sentence string)."
    )
    user = (
        f"Scope: {context.get('scope', 'page')} | Edition: {context.get('reader_profile', 'picture')} | "
        f"Format: {context.get('book_format', 'storybook')} | Art style: {context.get('art_style', 'auto')}\n\n"
        f"CURRENT writing_rules:\n{json.dumps(current['writing'], ensure_ascii=False)}\n\n"
        f"CURRENT image_rules:\n{json.dumps(current['image'], ensure_ascii=False)}\n\n"
        f"CURRENT other_notes:\n{json.dumps(current['other'], ensure_ascii=False)}\n\n"
        f"NEW FEEDBACK:\n"
        f"- [WRITING]: {parsed['writing'] or '(none)'}\n"
        f"- [IMAGE]: {parsed['image'] or '(none)'}\n"
        f"- [OTHER]: {parsed['other'] or '(none)'}\n\n"
        "Instructions:\n"
        "1) If a section is '(none)', return its current list unchanged.\n"
        "2) Ignore purely one-off single-page edits (e.g., 'move the cup left on page 2') for global rules, "
        "unless they reveal a recurring quality/consistency principle.\n"
        "3) For generalizable improvements, add or refine a concise 1-sentence rule (deduplicated, max 15 active writing/image rules).\n"
        "4) Return ONLY JSON: {\"writing_rules\":[...],\"image_rules\":[...],\"other_notes\":[...],\"learned_summary\":\"...\"}"
    )

    try:
        raw = await llm_call(system, user, 1200)
        cleaned = re.sub(r"<think>.*?</think>|<\|channel>thought.*?<channel\|>", "", raw, flags=re.S)
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip(), flags=re.I | re.S).strip()
        data = json.loads(cleaned[cleaned.index("{") : cleaned.rindex("}") + 1])

        updated_writing = current["writing"]
        updated_image = current["image"]
        updated_other = current["other"]

        if parsed["writing"] and isinstance(data.get("writing_rules"), list):
            updated_writing = _write_bullets(WRITING_SKILLS_PATH, "writing", data["writing_rules"], MAX_ACTIVE_RULES)
        if parsed["image"] and isinstance(data.get("image_rules"), list):
            updated_image = _write_bullets(IMAGE_SKILLS_PATH, "image", data["image_rules"], MAX_ACTIVE_RULES)
        if parsed["other"] and isinstance(data.get("other_notes"), list):
            updated_other = _write_bullets(OTHER_NOTES_PATH, "other", data["other_notes"], MAX_OTHER_NOTES)

        summary = str(data.get("learned_summary") or "Feedback logged and skill playbooks updated.").strip()
        return {
            "updated": True,
            "summary": summary,
            "skills": {"writing": updated_writing, "image": updated_image, "other": updated_other},
        }
    except Exception as err:
        # Fallback: never lose [OTHER] notes or crash the feedback flow
        if parsed["other"]:
            current["other"] = _write_bullets(OTHER_NOTES_PATH, "other", current["other"] + [parsed["other"]], MAX_OTHER_NOTES)
        return {
            "updated": False,
            "summary": f"Feedback logged (skill distillation skipped: {err})",
            "skills": current,
        }
