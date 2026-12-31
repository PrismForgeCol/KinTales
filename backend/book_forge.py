"""Plan a complete edition, draft bounded sequences and paginate the finished manuscript."""
import json
from math import ceil

if __package__:
    from .story_profiles import EDITIONS
else:
    from story_profiles import EDITIONS


def layout(req):
    """Return a list of page counts by chapter/sequence, plus panels per story page."""
    edition = EDITIONS[req.reader_profile]
    count = req.num_pages - (0 if req.test_mode else edition["reserve"])
    pattern = edition.get("panels", [])
    panels = [pattern[i % len(pattern)] for i in range(count)] if pattern else []
    if req.test_mode:
        return [count], panels
    if req.reader_profile in ("board", "picture"):
        # Keep both sides of each illustrated spread in the same sequence.
        return [min(8, count - start) for start in range(0, count, 8)], panels
    target = 4 if panels else 11 if req.reader_profile == "early" else 12
    sequences = ceil(count / target)
    size, extra = divmod(count, sequences)
    return [size + int(i < extra) for i in range(sequences)], panels


def output_schema(*, beats=0, length=0, panels=()):
    """Exact array lengths for Spark structured decoding. Validate again after parsing."""
    def obj(**fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    def array(item, count):
        return {"type": "array", "items": item, "minItems": count, "maxItems": count}

    string = {"type": "string"}
    if beats:
        return obj(title=string, subtitle=string, beats=array(string, beats))
    frame = dict(text=string, scene_prompt=string,
                 featured_characters={"type": "array", "items": string, "maxItems": 2})
    if panels:
        # Request a single strip and split it into pages here. Nested arrays of
        # different lengths can make the writer stall on a one-panel page.
        return obj(title=string, subtitle=string, panels=array(obj(**frame), sum(panels)))
    return obj(title=string, subtitle=string, pages=array(obj(heading=string, **frame), length))


def validate_outline(book, count):
    beats = book.get("beats")
    if not isinstance(beats, list) or len(beats) != count:
        raise ValueError(f"Expected exactly {count} outline beats")
    if not all(isinstance(s, str) and s.strip() for s in beats + [book.get("title")]):
        raise ValueError("Missing title or outline beat")


def validate_pages(book, count, panels):
    pages = book.get("pages")
    if panels:
        strip = book.get("panels")
        if not isinstance(strip, list) or len(strip) != sum(panels):
            raise ValueError(f"Expected exactly {sum(panels)} panels")
        pages = []
        pos = 0
        for size in panels:
            pages.append({"panels": strip[pos:pos + size]})
            pos += size
        book["pages"] = pages
    if not isinstance(pages, list) or len(pages) != count:
        raise ValueError(f"Expected exactly {count} pages")
    for i, page in enumerate(pages):
        if not isinstance(page, dict):
            raise ValueError("Expected page object")
        frames = page.get("panels") if panels else [page]
        if not isinstance(frames, list) or (panels and len(frames) != panels[i]):
            raise ValueError(f"Incorrect panel count on batch page {i + 1}")
        for frame in frames:
            if not isinstance(frame, dict) or not isinstance(frame.get("text"), str):
                raise ValueError("Missing text field")
            if not panels and not frame["text"].strip():
                raise ValueError("Empty prose page")
            if not isinstance(frame.get("scene_prompt"), str) or not frame["scene_prompt"].strip():
                raise ValueError("Missing scene direction")
            names = frame.get("featured_characters", [])
            if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
                raise ValueError("Invalid character list")


def clean_frame(frame):
    return {"text": frame["text"].strip(), "scene_prompt": frame["scene_prompt"].strip(),
            "featured_characters": frame.get("featured_characters", [])[:2]}


async def draft(req, brief, art, complete):
    """Yield progress and then a full draft. Do not render art until all batches validate."""
    sizes, panels = layout(req)
    total = sum(sizes)
    novel = req.reader_profile in ("middle", "ya") and not req.test_mode
    spreads = req.reader_profile in ("board", "picture") and not req.test_mode
    kind = "chapter" if novel else "sequence"
    title, subtitle, beats = "", "", []
    if not req.test_mode:
        yield {"progress": f"Planning {len(sizes)} {kind}s for your {req.num_pages}-page book…"}
        outline = await complete(
            brief + f"Write an outline ONLY with exactly {len(sizes)} beats, one per {kind}. "
            "Give each a distinct event, cause and consequence. Track clothing, props, locations and character goals. "
            "Resolve the main conflict in the final beat. Use one concise string per beat. "
            'Return {"title":"...","subtitle":"...","beats":["..."]}.',
            max(1400, 125 * len(sizes)), lambda data: validate_outline(data, len(sizes)),
            output_schema(beats=len(sizes)))
        title, subtitle, beats = outline["title"], outline.get("subtitle"), outline["beats"]

    frame = '{"text":"...", "scene_prompt":"...", "featured_characters":["..."]}'
    schema = '{"heading":"...", ' + frame[1:]
    pages, chapters = [], []
    for seq, size in enumerate(sizes):
        start = len(pages)
        if novel:
            chapters.append(start)
        # Short batches keep JSON within the local models' generation budgets.
        limit = 4 if panels else 6 if novel else 8
        for offset in range(0, size, limit):
            first = len(pages)
            length = min(limit, size - offset)
            counts = panels[first:first + length]
            yield {"progress": f"Writing story pages {first + 1}–{first + length} of {total}…"}
            if beats:
                context = (
                    f"Title: {title}. Complete outline: {json.dumps(beats, ensure_ascii=False)}. "
                    f"Now write {kind} {seq + 1} only: {beats[seq]}. "
                    f"Write its pages {offset + 1}–{offset + length} of {size}. "
                    f"Continue from these previous pages without repeating them: {json.dumps(pages[-2:], ensure_ascii=False)}. "
                )
            else:
                context = "Write a short test edition with a beginning, middle and ending. "
                if pages:
                    context += f"Title: {title}. Continue directly from {json.dumps(pages[-2:], ensure_ascii=False)}. "
            if spreads:
                context += "Each consecutive pair shares one illustration. Describe both sides in the first scene prompt of each pair. "
            if novel:
                context += "Use the chapter title as the heading. Write full novel pages, without recaps or repeated introductions. "
            if first + length == total:
                context += "Resolve the adventure here with a satisfying ending. "
            else:
                context += "Leave the next event for the next batch. Do not end the story yet. "
            if counts:
                task = (f"Write exactly {sum(counts)} panels in reading order as one flat array. "
                        f"The layout will group them into pages of {counts} panels. Give each panel one distinct action. ")
                output = '{"title":"...", "subtitle":"...", "panels":[' + frame + ']}'
            else:
                task = f"Write exactly {length} page objects, story pages {first+1}–{first+length} of {total}. "
                output = '{"title":"...", "subtitle":"...", "pages":[' + schema + ']}'
            prompt = (
                brief + context + task +
                f"Art direction: {art}. For each scene_prompt give a short camera view, action and appearance, "
                "including names, species and markings. List up to two featured cast names. No lettering in images. "
                f"Return {output} using the required counts."
            )
            data = await complete(prompt, max(2400, 350 * sum(counts) if panels else 650 * length),
                                  lambda result: validate_pages(result, length, counts),
                                  output_schema(length=length, panels=counts))
            title = title or data.get("title")
            subtitle = subtitle or data.get("subtitle")
            for raw in data["pages"]:
                heading = raw.get("heading")
                page = {"heading": heading.strip() if isinstance(heading, str) else ""}
                if panels:
                    page["panels"] = [clean_frame(panel) for panel in raw["panels"]]
                else:
                    page.update(clean_frame(raw))
                pages.append(page)
        if novel:
            heading = f"Chapter {seq + 1}"
            if pages[start]["heading"]:
                heading += " · " + pages[start]["heading"]
            for page in pages[start:]:
                page["heading"] = heading

    if not isinstance(title, str) or not title.strip():
        title = f"{req.main_heroes[0].name}’s {req.theme_name} Adventure"
    if not isinstance(subtitle, str) or not subtitle.strip():
        subtitle = "A KinTales Comic Book" if panels else "A KinTales Storybook"
    yield {"title": title, "subtitle": subtitle, "pages": pages, "chapters": chapters}


def paginate(req, book):
    """Add actual front and end matter. Covers are outside the interior count."""
    story = book["pages"]
    for page in story:
        page["kind"] = "story"
    if req.test_mode:
        pages = story
    else:
        names = ", ".join(c.name for c in req.main_heroes)
        cast = "\n".join(c.name for c in [*req.main_heroes, *(req.participants or [])])
        front = [{"kind": "title", "heading": book["title"], "text": f"{book['subtitle']}\n\nFor {names}"}]
        back = [{"kind": "credits", "heading": "The End", "text": f"Starring {names}\n\nCreated with KinTales"}]
        if req.reader_profile != "board":
            front.append({"kind": "cast", "heading": "Meet the cast", "text": cast})
            activity = ("Find the moment when everything changed. Can you tell that part using only the pictures?"
                        if req.book_format == "comic" else "Which moment would you like to revisit? Tell it in your own words.")
            back.insert(0, {"kind": "activity", "heading": "One more look", "text": activity})
        if req.reader_profile == "picture":
            # Begin on an even interior side so the illustrations span facing pages.
            back.insert(0, front.pop())
        if book["chapters"]:
            contents = [f"{story[i]['heading']}  ·  {i + 5}" for i in book["chapters"]]
            mid = ceil(len(contents) / 2)
            for entries in (contents[:mid], contents[mid:]):
                front.append({"kind": "contents", "heading": "Contents", "text": "\n".join(entries)})
            back[1:1] = [
                {"kind": "activity", "heading": "Another point of view",
                 "text": f"Choose a scene where {req.main_heroes[0].name} made a difficult choice. How would someone else tell it?"},
                {"kind": "activity", "heading": "Beyond the ending",
                 "text": f"If you returned to {req.theme_name}, which consequence of that choice would you explore?"},
            ]
        pages = front + story + back
        pages[0]["image_url"] = (story[0].get("panels") or story)[0].get("image_url")
    if len(pages) != req.num_pages:
        raise ValueError("Edition pagination mismatch")
    for i, page in enumerate(pages, 1):
        page["page_number"] = i
    return pages
