"""Request-scoped identity resolution. Never search another account or add a guest as a lead."""
import re
import unicodedata
from collections import defaultdict


def key(value):
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().split()).replace("’", "'")


def portrait(profile):
    angles = {a.get("key"): a.get("url") for a in profile.turnarounds or []}
    return next((url for url in (angles.get("three_quarter"), angles.get("front"), profile.avatar)
                 if isinstance(url, str) and url.startswith(("https://", "http://", "data:image/"))), None)


class Hall:
    def __init__(self, selected, others):
        by_name = defaultdict(list)
        for c in selected:
            by_name[key(c.name)].append(c)
        self.selected = set(by_name)
        for c in others or []:
            if key(c.name) not in self.selected:
                by_name[key(c.name)].append(c)
        by_name.pop("", None)
        self.profiles = {n: group[0] for n, group in by_name.items() if len(group) == 1}
        self.ambiguous = set(by_name) - self.profiles.keys()
        # Match longest names first. A guest named Ann must not match Anna or Ann Lee.
        names = sorted(by_name, key=len, reverse=True)
        self.pattern = re.compile(r"(?<![\w-])(?:" + "|".join(map(re.escape, names)) + r")(?![\w-])") if names else None

    def find(self, text):
        return list(dict.fromkeys(self.pattern.findall(key(text)))) if self.pattern else []

    def guidance(self, context):
        """Only surface relevant profiles to the writer. A mention is not a casting request."""
        lines = []
        for n in self.find(context):
            if n in self.profiles and n not in self.selected:
                c = self.profiles[n]
                lines.append(" | ".join(x for x in (c.name, c.role, c.quirk, c.visual_description) if x))
        return ("New characters are welcome. Keep the chosen leads central. Name visible characters in "
                "scene prompts and tags. Keep offstage mentions out of the illustration. "
                + ("Hall of Heroes reference facts only if these characters appear (optional, never add "
                   "them just because they are listed):\n" + "\n".join(lines) if lines else "") + "\n")

    def resolve(self, frame, *, rewrite=False, correction=""):
        scene = self.find(frame.get("scene_prompt"))
        text = self.find(frame.get("text"))
        tags = {}
        for name in frame.get("featured_characters") or []:
            if key(name):
                tags.setdefault(key(name), name.strip())
        if rewrite:
            # Old tags are stale after the editor rewrites the action.
            combined = key(frame.get("scene_prompt"))
            tags = {n: v for n, v in tags.items() if
                    n in scene or (n not in self.profiles and n in combined)}
        # Check newly named subjects on an image-only edit too. Negative instructions
        # should never bring a removed portrait back into a new illustration.
        exclude = set()
        if correction and self.pattern:
            edit = key(correction)
            for m in self.pattern.finditer(edit):
                n = m.group()
                if re.search(r"\b(?:remove|omit|exclude|without|no|not|delete|do not show)\s+(?:the\s+)?$", edit[:m.start()]):
                    exclude.add(n)
                elif n not in scene:
                    scene.append(n)
        visible = [n for n in dict.fromkeys([*scene, *tags]) if n not in exclude]
        mentioned = list(dict.fromkeys([*visible, *text]))
        matches = [self.profiles[n].name for n in mentioned if n in self.profiles]
        frame["hall_matches"] = matches
        frame["hall_ambiguous"] = [n for n in mentioned if n in self.ambiguous]
        frame["featured_characters"] = [self.profiles[n].name if n in self.profiles else tags.get(n, n)
                                        for n in visible]
        refs, sources, guidance = [], [], []
        for n in visible:
            c = self.profiles.get(n)
            if not c:
                continue
            ref = portrait(c)
            if ref and ref not in refs and len(refs) < 2:
                refs.append(ref)
                sources.append(c.name)
            if c.visual_description and key(c.visual_description) != "none":
                guidance.append(f"{c.name}: {c.visual_description}")
        frame["reference_characters"] = sources
        instruction = ""
        if guidance:
            instruction += " Hall identity details override conflicting descriptions. Keep the scene action and setting. " + " ".join(guidance)
        if sources:
            instruction += " Portraits in order: " + ", ".join(sources) + "."
        if matches:
            instruction += " Show each visible character once, with distinct markings."
        return instruction, refs
