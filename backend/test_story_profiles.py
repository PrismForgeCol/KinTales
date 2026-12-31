"""Run in backend with .venv/bin/python -m unittest test_story_profiles."""
import json
from json import dumps
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from pydantic import ValidationError

import main
from book_forge import validate_pages
from story_profiles import EDITIONS, PROFILES, STYLES, TEST_LENGTHS, story_directions

ARGS = dict(main_heroes=[{"name": "Pip", "age": "8"}], theme_name="Forest")
# Interior pages, story pages, unique illustrations at the recommended size.
EXPECTED = {
    "board": (24, 22, 11), "picture": (32, 28, 14), "early": (48, 44, 44),
    "middle": (224, 216, 18), "ya": (320, 312, 26),
    "toon": (16, 12, 18), "juvenile": (24, 20, 60),
    "graphic": (28, 24, 96), "ya_comic": (32, 28, 112),
}


def sample(schema):
    if schema["type"] == "array":
        return [sample(schema["items"]) for _ in range(schema.get("minItems", 1))]
    if schema["type"] == "object":
        return {k: sample(v) for k, v in schema["properties"].items()}
    return "Pip"


async def fake_completion(url, *, json):
    schema = json["response_format"]["json_schema"]["schema"]
    return httpx.Response(200, json={"choices": [{"message": {"content": dumps(sample(schema))}}]})


class StoryProfilesTest(unittest.IsolatedAsyncioTestCase):
    def test_catalog_and_defaults(self):
        self.assertEqual(set(EDITIONS), set(PROFILES))
        self.assertEqual(set(EXPECTED), set(EDITIONS))
        for key, edition in EDITIONS.items():
            self.assertEqual(edition["recommended"], EXPECTED[key][0])
            self.assertTrue(set(edition["pages"]).isdisjoint(TEST_LENGTHS))
            self.assertEqual(edition["format"] == "comic", "panels" in edition)
        self.assertEqual(main.ForgeStoryRequest(**ARGS).num_pages, 32)
        comic = main.ForgeStoryRequest(**ARGS, book_format="comic")
        self.assertEqual((comic.reader_profile, comic.num_pages), ("juvenile", 24))
        self.assertEqual(main.ForgeStoryRequest(**ARGS, reader_profile="graphic").book_format, "comic")

    def test_panel_order_and_missing_panel(self):
        frames = [{"text": str(i), "scene_prompt": "Pip moves"} for i in range(6)]
        result = {"panels": frames}
        validate_pages(result, 4, [1, 2, 1, 2])
        self.assertEqual([[f["text"] for f in page["panels"]] for page in result["pages"]],
                         [["0"], ["1", "2"], ["3"], ["4", "5"]])
        with self.assertRaises(ValueError):
            validate_pages({"panels": frames[:-1]}, 4, [1, 2, 1, 2])

    def test_reject_wrong_format_length_or_test_flag(self):
        for extra in [
            {"book_format": "graphic novel"}, {"book_format": "comic", "reader_profile": "early"},
            {"book_format": "storybook", "reader_profile": "toon"},
            {"reader_profile": "unknown"}, {"art_style": "unknown"}, {"num_pages": 0},
            {"num_pages": 224}, {"num_pages": 800}, {"num_pages": "32"}, {"num_pages": True},
            {"test_mode": True}, {"test_mode": True, "num_pages": 32}, {"test_mode": "true"},
            *({"num_pages": n} for n in TEST_LENGTHS),
        ]:
            with self.subTest(extra=extra), self.assertRaises(ValidationError):
                main.ForgeStoryRequest(**ARGS, **extra)

    async def asyncSetUp(self):
        self.post = AsyncMock(side_effect=fake_completion)
        self.render = AsyncMock(return_value={"image_url": "simulated-url"})
        for mock in [patch.object(httpx.AsyncClient, "post", self.post),
                     patch.object(main, "_render_story_page_image", self.render)]:
            mock.start()
            self.addCleanup(mock.stop)

    async def test_real_edition_sizes_and_pagination(self):
        for profile, (total, story, illustrations) in EXPECTED.items():
            with self.subTest(profile=profile):
                self.render.reset_mock()
                self.post.reset_mock()
                req = main.ForgeStoryRequest(**ARGS, reader_profile=profile)
                result = await main.forge_story(req)
                pages = result["pages"]
                self.assertEqual([p["page_number"] for p in pages], list(range(1, total + 1)))
                self.assertEqual(sum(p["kind"] == "story" for p in pages), story)
                self.assertEqual(pages[0]["kind"], "title")
                self.assertEqual(pages[-1]["kind"], "credits")
                self.assertEqual(self.render.await_count, illustrations)
                self.assertEqual(len({c.args[4] for c in self.render.await_args_list}), illustrations)
                self.assertFalse(result["test_mode"])
                if req.book_format == "comic":
                    self.assertEqual(sum(len(p.get("panels", [])) for p in pages), illustrations)
                    self.assertTrue(pages[2]["panels"][0]["image_url"])
                    self.assertEqual(pages[-2]["kind"], "activity")
                self.assertTrue(pages[0]["image_url"])
                self.assertFalse(any(c.kwargs["json"]["max_tokens"] > 6000 for c in self.post.await_args_list))

    async def test_alternate_lengths(self):
        for profile, edition in EDITIONS.items():
            for n in edition["pages"]:
                if n == edition["recommended"]:
                    continue
                req = main.ForgeStoryRequest(**ARGS, reader_profile=profile, num_pages=n)
                result = await main.forge_story(req)
                self.assertEqual(len(result["pages"]), n)

    async def test_short_tests_and_style_controls(self):
        for profile in PROFILES:
            for i, style in enumerate(["auto", *STYLES]):
                n = TEST_LENGTHS[i % 3]
                req = main.ForgeStoryRequest(**ARGS, reader_profile=profile, art_style=style,
                                             num_pages=n, test_mode=True)
                result = await main.forge_story(req)
                messages = self.post.call_args.kwargs["json"]["messages"]
                writing, art = story_directions(profile, style)
                self.assertIn(writing, messages[0]["content"])
                self.assertIn(art, messages[1]["content"])
                self.assertIn(art, self.render.call_args.args[0])
                self.assertEqual(len(result["pages"]), n)
                self.assertTrue(result["test_mode"])
                self.assertTrue(all(p["kind"] == "story" for p in result["pages"]))

    async def test_invalid_page_or_panel_batch_skips_illustrations(self):
        for key in ("picture", "juvenile"):
            req = main.ForgeStoryRequest(**ARGS, reader_profile=key, test_mode=True, num_pages=4)
            self.post.side_effect = None
            pages = [{"text": "x", "scene_prompt": "x"}] * (4 if key == "juvenile" else 3)
            self.post.return_value = httpx.Response(200, json={"choices": [
                {"message": {"content": dumps({"pages": pages})}}]})
            with self.assertRaises(main.HTTPException) as error:
                await main.forge_story(req)
            self.assertEqual(error.exception.status_code, 503)
            self.render.assert_not_awaited()

    async def test_progress_and_rejected_regular_test_size(self):
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Use request directly so the outbound model stub only catches the nested calls.
            resp = await client.request("POST", "/api/forge-story", json={**ARGS, "num_pages": 4})
            self.assertEqual(resp.status_code, 422)
            self.post.assert_not_awaited()
            resp = await client.request("POST", "/api/forge-story", json={**ARGS, "book_format": "comic"},
                                        headers={"Accept": "application/x-ndjson"})
            events = [json.loads(line) for line in resp.text.splitlines() if line]
            self.assertIn("progress", events[0])
            self.assertEqual(len(events[-1]["pages"]), 24)
            self.assertEqual(events[-1]["book_format"], "comic")
