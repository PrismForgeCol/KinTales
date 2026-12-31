"""Exercise the feedback routes without contacting Supabase, writing rules or rendering art."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from supabase_auth.errors import AuthApiError

import kintales_frontend
import main


class FrontendFilesTests(unittest.IsolatedAsyncioTestCase):
    async def test_ui_only_serves_public_files(self):
        transport = httpx.ASGITransport(app=kintales_frontend.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with TemporaryDirectory() as tmp, patch.object(kintales_frontend, "ROOT", Path(tmp)):
                private = ["knowledge/feedback_log.jsonl", "knowledge/learned_skills/writing_skills.md", "backend/.env"]
                for name in [*kintales_frontend.PUBLIC_FILES, *private]:
                    path = Path(tmp) / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(name, encoding="utf-8")
                self.assertEqual((await client.get("/")).text, "index.html")
                self.assertEqual((await client.head("/")).status_code, 200)
                for name in kintales_frontend.PUBLIC_FILES:
                    self.assertEqual((await client.get("/" + name)).text, name)
                for name in private:
                    self.assertEqual((await client.get("/" + name)).status_code, 404)


def identity(email="info@prismforge.studio", confirmed=True, anonymous=False):
    return SimpleNamespace(user=SimpleNamespace(
        id="test-user", email=email, is_anonymous=anonymous,
        email_confirmed_at="2026-01-01" if confirmed else None,
        user_metadata={"role": "DEV"},
    ))


class FeedbackAccessTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)
        self.auth = self.enterContext(patch.object(main, "supabase")).auth
        self.auth.get_user.return_value = identity()
        self.writer = self.enterContext(patch.object(main, "_call_story_llm_simple",
            return_value='{"text":"Pip jumped."}'))
        self.renderer = self.enterContext(patch.object(main, "_render_story_page_image",
            return_value={"image_url": "test-image"}))
        self.distill = self.enterContext(patch.object(main, "distill_and_update_skills",
            return_value={"summary": "Test only", "skills": {}}))
        self.log = self.enterContext(patch.object(main, "append_feedback_log"))
        self.read = self.enterContext(patch.object(main, "load_all_skills", return_value={"other": []}))
        self.headers = {"Authorization": "Bearer synthetic-session"}
        self.body = {"feedback": "[WRITING] Shorten this. [IMAGE] Brighter sky.", "scope": "page"}

    async def assert_denied(self, expected_status, headers):
        # Client-supplied identity and role fields cannot grant permissions.
        body = {**self.body, "email": "info@prismforge.studio", "role": "DEV"}
        for response in (
            await self.client.post("/api/story-feedback", headers=headers, json=body),
            await self.client.get("/api/learned-skills", headers=headers),
        ):
            self.assertEqual(response.status_code, expected_status)
            if expected_status == 401:
                self.assertEqual(response.headers["www-authenticate"], "Bearer")
            self.assertNotIn("synthetic-session", response.text)
        for operation in (self.writer, self.renderer, self.distill, self.log, self.read):
            operation.assert_not_called()

    async def test_missing_or_malformed_credentials(self):
        for header in ({}, {"Authorization": "Basic bad"}, {"Authorization": "Bearer "}):
            await self.assert_denied(401, header)
        self.auth.get_user.assert_not_called()

    async def test_invalid_session(self):
        self.auth.get_user.return_value = None
        await self.assert_denied(401, self.headers)
        self.auth.get_user.side_effect = AuthApiError("invalid token", 401, None)
        await self.assert_denied(401, self.headers)

    async def test_non_dev_or_unconfirmed_account(self):
        for user in (identity("reader@example.test"), identity("admin@kintales.com"),
                     identity(confirmed=False), identity(anonymous=True)):
            self.auth.get_user.return_value = user
            await self.assert_denied(403, self.headers)

    async def test_auth_service_unavailable_fails_closed(self):
        with patch.object(main, "supabase", None):
            await self.assert_denied(503, self.headers)
        self.auth.get_user.side_effect = httpx.ReadTimeout("synthetic-session")
        await self.assert_denied(503, self.headers)

    async def test_verified_dev_can_revise_one_page(self):
        response = await self.client.post("/api/story-feedback", headers=self.headers, json=self.body)
        self.assertEqual(response.status_code, 200)
        self.auth.get_user.assert_called_once_with(jwt="synthetic-session")
        self.assertEqual(response.json()["updated_text"], "Pip jumped.")
        self.assertEqual(response.json()["updated_image_url"], "test-image")
        self.distill.assert_awaited_once()
        self.log.assert_called_once()
        self.assertNotIn("synthetic-session", str(self.log.call_args))

    async def test_verified_dev_can_submit_overall_feedback_and_read_rules(self):
        response = await self.client.post("/api/story-feedback", headers=self.headers,
                                          json={**self.body, "scope": "story"})
        self.assertEqual(response.status_code, 200)
        self.writer.assert_not_called()
        self.renderer.assert_not_called()
        self.distill.assert_awaited_once()
        self.log.assert_called_once()
        response = await self.client.get("/api/learned-skills", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.read.assert_called_once()
        self.assertEqual(self.auth.get_user.call_count, 2)
