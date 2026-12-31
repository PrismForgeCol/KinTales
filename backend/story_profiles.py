"""Shared KinTales edition sizes and age-aware writing and illustration briefs."""
import json
from pathlib import Path

EDITIONS = json.loads((Path(__file__).resolve().parents[1] / "book_editions.json").read_text(encoding="utf-8"))
TEST_LENGTHS = (4, 6, 8)

# The publishing review supersedes the original guide's graphic-novel pacing and word quotas.
PROFILES = {
    "board": ("Use 1–5 concrete words per spread. Repeat a rhythmic phrase with one tiny change. Name a visible object. End on a comforting reveal.",
              "High-contrast cut-paper shapes, one large subject and one warm accent on a quiet background"),
    "picture": ("Use 1–3 musical read-aloud sentences per page. Repeat a line with variation. Let a visual clue precede a reveal. Alternate anticipation with quiet turns.",
                "Expressive watercolor and gouache, clear areas of light, warm color at the reveal"),
    "early": ("Use 3–5 short sentences per page with familiar sounds, a repeated phrase and one clear action. Build confidence through short episodes.",
              "Clean lines, clear silhouettes and flat color, with minimal distractions around the action"),
    "middle": ("Aim for about 150 words per story page. Give the hero agency, difficult choices, lively dialogue and earned consequences. Vary chapter endings.",
               "Atmospheric adventure illustration, strong tonal contrast and a recurring color for clues"),
    "ya": ("Aim for about 220 words per story page. Use a credible teen voice, subtext and an earned resolution. Let the teen's choice matter. Avoid preaching.",
           "Cinematic ink illustration, expressive light and a recurring symbolic motif"),
    "toon": ("Show cause then effect from a stable viewpoint. Use silence, one sound or one short balloon per panel. Let a reaction deliver a visual joke.",
             "Bold outlines, simple flat colors, clear silhouettes and large expressive gestures"),
    "juvenile": ("Use a visual clue and a reversal. Keep each panel to one action and at most two short speech turns. Let the reader notice something first.",
                 "Crisp cartoon inks, contrasting outlines and distinct character silhouettes, bright accents for clues"),
    "graphic": ("Establish geography before action. Plant fair clues. Show a choice, its consequences and a reaction. Vary short dialogue with silent moments.",
                "Dynamic inks with clear landmarks, bright action accents and consistent direction of movement"),
    "ya_comic": ("Center this issue on a decision with a cost. Give speakers distinct voices. Use silent beats, subtext and close-ups to show consequences.",
                 "Expressive graphic ink, cinematic light and a symbolic color motif, uncluttered faces"),
}

STYLES = {
    "3d": "Stylized 3D animation, expressive faces, soft cinematic light",
    "watercolor": "Hand-painted watercolor washes on textured paper",
    "ink": "Graphic ink outlines and flat cel shading",
    "paper": "Layered cut-paper collage with tactile edges",
}


def story_directions(profile, style):
    edition = EDITIONS[profile]
    writing, medium = PROFILES[profile]
    form = (
        "Create one self-contained comic issue. Keep a clear left-to-right reading order. "
        "Write speaker names with dialogue or use a brief caption. Silent panels may have empty text. "
        "Let art advance the action without duplicating the words."
        if edition["format"] == "comic" else
        "Write continuous prose. Let the art add something the words leave unsaid."
    )
    return (f"Reader ages {edition['label']}. Reader age is independent of character ages. "
            f"{form} {writing} Keep content family-friendly.", STYLES.get(style, medium))
