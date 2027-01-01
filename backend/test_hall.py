"""Profile matching tests. No accounts, model servers or saved rules required."""
import json
import unittest
from unittest.mock import AsyncMock, patch

from hall import Hall
import main


def profile(name, description="", avatar=None, **other):
    return main.StoryCharacterInput(name=name, visual_description=description, avatar=avatar, **other)


LEAD = profile("Maple", "Calico cat", "https://example.invalid/lead", quirk="River is my sister.")
GUEST = profile("River", "Dark tortoiseshell", "https://example.invalid/avatar", turnarounds=[
    {"key": "front", "url": "https://example.invalid/front"},
    {"key": "three_quarter", "url": "https://example.invalid/angle"},
])


class TestHall(unittest.TestCase):
    def test_boundaries_and_aliases(self):
        index = Hall([LEAD], [GUEST, profile("River Song"), profile("María")])
        self.assertEqual(index.find("Rivers, riverboat, River-Song"), [])
        self.assertEqual(index.find("RIVER’s hat, River Song and Mari\u0301a"), ["river", "river song", "maría"])

    def test_visible_profiles_unknown_guest_and_duplicate_tags(self):
        frame = {"text": "Look!", "scene_prompt": "River and Maple look at a firefly.",
                 "featured_characters": ["RIVER", "River", "Pico"]}
        directions, refs = Hall([LEAD], [GUEST]).resolve(frame)
        self.assertIn("Dark tortoiseshell", directions)
        self.assertEqual(frame["featured_characters"], ["River", "Maple", "Pico"])
        self.assertEqual(refs, ["https://example.invalid/angle", LEAD.avatar])
        self.assertNotIn("https", json.dumps(frame))

    def test_mentions_are_not_forced_into_art(self):
        frame = {"text": "Maple missed River.", "scene_prompt": "Maple sleeps."}
        directions, refs = Hall([LEAD], [GUEST]).resolve(frame)
        self.assertEqual(frame["hall_matches"], ["Maple", "River"])
        self.assertEqual(refs, [LEAD.avatar])
        self.assertNotIn("River", directions)

    def test_ambiguous_guest_never_gets_an_arbitrary_portrait(self):
        index = Hall([LEAD], [GUEST, profile("river", "Bunny"), profile("Maple", "Duck")])
        f = {"scene_prompt": "River joins Maple."}
        _, refs = index.resolve(f)
        self.assertEqual(f["hall_ambiguous"], ["river"])
        self.assertEqual(refs, [LEAD.avatar])

    def test_no_hero_reference_substitution(self):
        f = {"scene_prompt": "River sleeps."}
        directions, refs = Hall([LEAD], [profile("River", "Black cat")]).resolve(f)
        self.assertEqual(refs, [])
        self.assertIn("Black cat", directions)

    def test_image_correction_names(self):
        f = {"scene_prompt": "Maple watches.", "featured_characters": ["Maple"]}
        _, refs = Hall([LEAD], [GUEST]).resolve(f, correction="Remove Maple. Show River jumping.")
        self.assertEqual(f["featured_characters"], ["River"])
        self.assertEqual(refs, ["https://example.invalid/angle"])

    def test_duplicate_selected_record_is_one_lead(self):
        req = main.ForgeStoryRequest(main_heroes=[LEAD, LEAD], participants=[LEAD, GUEST, GUEST],
                                     test_mode=True, num_pages=4, theme_name="Trees")
        self.assertEqual(req.main_heroes, [LEAD])
        self.assertEqual(req.participants, [GUEST])

    def test_unused_profiles_not_in_writer_brief(self):
        h = Hall([LEAD], [GUEST, profile("Rain", "A purple owl")])
        prompt = h.guidance(LEAD.quirk)
        self.assertIn("Dark tortoiseshell", prompt)
        self.assertNotIn("purple owl", prompt)


class HallIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_guest_in_comic_art(self):
        async def fake_draft(req, brief, art, complete):
            self.assertIn("Dark tortoiseshell", brief)
            self.assertNotIn("River (MAIN HERO)", brief)
            yield {"title": "Map", "subtitle": "", "chapters": [],
                   "pages": [{"panels": [{"text": "River!", "scene_prompt": "River runs.",
                                          "featured_characters": []}]} for i in range(4)]}
        req = main.ForgeStoryRequest(main_heroes=[LEAD], hall_of_heroes=[GUEST], theme_name="Trees",
                                     reader_profile="toon", test_mode=True, num_pages=4)
        renderer = AsyncMock(return_value={"image_url": "local"})
        with patch.object(main, "draft", fake_draft), patch.object(main, "_render_story_page_image", renderer):
            b = await main.forge_story(req)
        self.assertEqual(renderer.await_count, 4)
        self.assertIn("Dark tortoiseshell", renderer.await_args.args[0])
        self.assertEqual(renderer.await_args.args[1], ["https://example.invalid/angle"])
        self.assertEqual(b["pages"][0]["panels"][0]["reference_characters"], ["River"])

    async def test_page_edit_replaces_stale_tags_and_uses_matching_portrait(self):
        req = main.StoryFeedbackRequest(feedback="[WRITING] Show River instead.\n[IMAGE] Draw River.",
                                        hall_of_heroes=[LEAD, GUEST], featured_characters=["Maple"],
                                        current_image_url="https://example.invalid/old",
                                        page_text="Maple watches.", scene_prompt="Maple in a tree.")
        editor = AsyncMock(return_value=json.dumps({"text": "River waves.", "scene_prompt": "River waves."}))
        renderer = AsyncMock(return_value={"image_url": "local"})
        with (patch.object(main, "_call_story_llm_simple", editor),
              patch.object(main, "_render_story_page_image", renderer),
              patch.object(main, "append_feedback_log") as logger,
              patch.object(main, "distill_and_update_skills", AsyncMock(return_value={}))):
            result = await main.submit_story_feedback(req)
        self.assertIn("Dark tortoiseshell", editor.await_args.args[1])
        self.assertEqual(result["updated_featured_characters"], ["River"])
        self.assertEqual(renderer.await_args.args[1], ["https://example.invalid/angle"])
        self.assertNotIn("https://", str(logger.call_args))
