"""Run from backend with .venv/bin/python -m unittest test_story_profiles."""
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from pydantic import ValidationError

import main
from story_profiles import PROFILES, STYLES, sections, story_directions


class StoryProfilesTest(unittest.IsolatedAsyncioTestCase):
    def test_profiles_cover_guide(self):
        self.assertEqual({p[0] for p in PROFILES.values()}, set(sections()))
        for profile, (title, direction, medium) in PROFILES.items():
            writing, art = story_directions(profile, "auto")
            self.assertIn(sections()[title][0], writing)
            self.assertIn(direction, writing)
            self.assertIn(medium, art)

    def test_defaults_and_invalid_options(self):
        args = dict(main_heroes=[{"name": "Pip"}], theme_name="Forest")
        request = main.ForgeStoryRequest(**args)
        self.assertEqual((request.reader_profile, request.art_style), ("picture", "auto"))
        for field in ("reader_profile", "art_style"):
            with self.assertRaises(ValidationError):
                main.ForgeStoryRequest(**args, **{field: "unknown"})

    async def test_forge(self):
        pages = [{"text": "Hop!", "scene_prompt": "Pip jumps."}] * 4
        reply = {"choices": [{"message": {"content": json.dumps({"pages": pages})}}]}
        with patch.object(httpx.AsyncClient, "post", return_value=httpx.Response(200, json=reply)) as post, \
             patch.object(main, "_render_story_page_image", new_callable=AsyncMock, return_value={}) as render:
            for profile in PROFILES:
                for style in ["auto", *STYLES]:
                    req = main.ForgeStoryRequest(main_heroes=[{"name": "Pip", "age": "8"}],
                        theme_name="Forest", reader_profile=profile, art_style=style)
                    result = await main.forge_story(req)
                    messages = post.call_args.kwargs["json"]["messages"]
                    writing, art = story_directions(profile, style)
                    self.assertIn(writing, messages[0]["content"])
                    self.assertIn(art, messages[1]["content"])
                    self.assertIn(art, render.call_args.args[0])
                    self.assertEqual(result["reader_profile"], profile)
                    self.assertEqual(result["art_style"], style)
                    self.assertEqual(len(result["pages"]), 4)

    async def test_incomplete_story_skips_illustrations(self):
        req = main.ForgeStoryRequest(main_heroes=[{"name": "Pip"}], theme_name="Forest", num_pages=8)
        reply = {"choices": [{"message": {"content": '{"pages":[{"text":"Hop!"}]}'}}]}
        with patch.object(httpx.AsyncClient, "post", return_value=httpx.Response(200, json=reply)), \
             patch.object(main, "_render_story_page_image", new_callable=AsyncMock) as render:
            with self.assertRaises(main.HTTPException) as error:
                await main.forge_story(req)
            self.assertEqual(error.exception.status_code, 502)
            render.assert_not_awaited()
