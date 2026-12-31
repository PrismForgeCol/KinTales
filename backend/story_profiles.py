"""Adapt the publishing guide's print categories to short, illustrated KinTales."""
import re
from functools import lru_cache
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "knowledge/Content_Writer/publishing_framework.md"

# Section title, short-form writing direction, default visual treatment.
PROFILES = {
    "board": ("Board Books", "Use 1–5 words per page. Repeat a concrete, rhythmic phrase with one tiny change. End with a comforting reveal.", "High-contrast cut-paper shapes, one large subject, uncluttered background"),
    "picture": ("Picture Books", "Use 2–4 short, musical read-aloud sentences per page. Invite prediction with a repeated line and a playful surprise.", "Expressive watercolor and gouache picture-book art"),
    "early": ("Early Readers", "Use 3–5 short sentences per page. Prefer decodable words, repeated sound patterns and one clear action at a time.", "Clean line work with flat colors and clear action cues"),
    "middle": ("Middle Grade", "Write 50–80 words per page. Give the hero agency, a difficult choice, lively dialogue and earned consequences.", "Painterly digital adventure illustration with atmospheric depth"),
    "ya": ("Young Adult", "Write 70–110 words per page. Use an authentic teen voice, subtext, interior conflict and an earned resolution without preaching.", "Cinematic conceptual illustration with symbolic details"),
    "toon": ("Early Comic/TOON Books", "Use 1–15 words per panel. Use sound words, simple dialogue, clear sequencing and a visual punchline.", "Bold cartoon outlines, clean shapes and large expressive gestures"),
    "juvenile": ("Juvenile Graphic Novels", "Use 20–30 words per panel in short speech turns or captions. Carry action across panels with escalating comic complications.", "Crisp cartoon inks and vibrant cel shading"),
    "graphic": ("Middle Grade Graphic Novels", "Use 25–50 words per panel. Balance dialogue with reflective captions, visual pauses and emotional shifts.", "Textured brushwork and soft ink washes"),
    "ya_comic": ("Young Adult (YA) Comics", "Vary sparse dialogue and introspective captions up to 70 words per panel. Use cinematic cuts, subtext and visual symbolism.", "Expressive graphic ink and cinematic shadows"),
}

STYLES = {
    "3d": "Stylized 3D animation, expressive faces, soft cinematic light",
    "watercolor": "Hand-painted watercolor washes on textured paper",
    "ink": "Graphic ink outlines and flat cel shading",
    "paper": "Layered cut-paper collage with tactile edges",
}


@lru_cache(maxsize=1)
def sections():
    parts = re.split(r"^### (.+?) \(Ages (.+?)\)\s*$", GUIDE.read_text(encoding="utf-8"), flags=re.M)
    return {parts[i]: (parts[i + 1], parts[i + 2]) for i in range(1, len(parts), 3)}


def story_directions(profile, style):
    title, writing, medium = PROFILES[profile]
    ages, section = sections()[title]

    def field(label):
        return section.split("- **" + label + ":**", 1)[1].splitlines()[0].strip()

    comic = profile in {"toon", "juvenile", "graphic", "ya_comic"}
    form = ("Each page is ONE comic panel. Write dialogue or captions in text, with line breaks between speakers. "
            "Let the picture tell the action. No panel grids or lettering in the art."
            if comic else "Write illustrated prose. Let the image add something the words leave unsaid.")
    pacing = field('Narrative Pacing & The "Page Turn"')
    instructions = (
        f"{title}, reader ages {ages}. Reader age is independent of character ages. "
        f"{field('Developmental Profile')} {pacing} "
        f"Adapt to the requested short length. {form} {writing} Keep content family-friendly."
    )
    art = f"{STYLES.get(style, medium)}. {field('Color Palettes')}"
    return instructions, art
