#!/usr/bin/env python3
"""Unit tests for the web/deepseek plugin — stdlib `unittest`, no Hermes install.

Run from this directory:

    python -m unittest discover -s tests -v

The plugin imports only `httpx` plus two names from `agent.web_search_provider`,
so this suite installs a minimal stub for that module and exercises the plugin's
own logic: the base-URL guard, UTF-8 sanitising, request construction, response
mapping, hostile response shapes and every error path. A local mock HTTP server
stands in for the vendor, so the suite is offline, deterministic, unbilled and
needs no API key.

What this tier deliberately does NOT prove: that the plugin matches the *real*
Hermes provider interface, and how the dispatcher treats it (memo, disk cache,
rescue, provenance). Those need a Hermes install and live in the integration
tier, `dsweb-integration.py` at the repo root — it installs the plugin into a
throwaway HERMES_HOME through `hermes plugins install --ref <sha>`, points it at
a loopback mock and drives the real `web_search` / `web_extract` dispatcher.
"""
import base64
import gzip
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Repo default: the plugin sits at the repo root, one level up from this tests/ dir.
PLUGIN = Path(os.environ.get("DEEPSEEK_PLUGIN_PATH") or Path(__file__).resolve().parent.parent / "__init__.py")
DEFAULT_BASE = "https://api.deepseek.com"
DUMMY_KEY = "unit-test-key"
_URL = "/v1/tools/search"
_FETCH = "/v1/tools/fetch"
_RATE_LIMIT = {
    "error": {
        "message": "Rate limit reached",
        "type": "rate_limit_error",
        "param": None,
        "code": "rate_limit_error",
    }
}


def install_stub() -> None:
    """Minimal `agent.web_search_provider` so the plugin imports anywhere."""
    if "agent.web_search_provider" in sys.modules:
        return
    pkg = types.ModuleType("agent")
    pkg.__path__ = []  # type: ignore[attr-defined]
    mod = types.ModuleType("agent.web_search_provider")

    class WebSearchProvider:  # noqa: D401 - stub of the Hermes ABC
        name = "stub"

        def is_available(self) -> bool:
            return True

        def supports_search(self) -> bool:
            return True

        def supports_extract(self) -> bool:
            return True

    def get_provider_env(key: str, default: str = "") -> str:
        return os.environ.get(key, default)

    mod.WebSearchProvider = WebSearchProvider
    mod.get_provider_env = get_provider_env
    sys.modules["agent"] = pkg
    sys.modules["agent.web_search_provider"] = mod


def load_plugin(name: str, base_url=None, api_key: str = DUMMY_KEY):
    """Import the plugin fresh, so module-level env reads happen per test."""
    if base_url is None:
        os.environ.pop("DEEPSEEK_BASE_URL", None)
    else:
        os.environ["DEEPSEEK_BASE_URL"] = base_url
    os.environ["DEEPSEEK_API_KEY"] = api_key
    install_stub()
    spec = importlib.util.spec_from_file_location(name, PLUGIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def provider(name: str, base_url=None, api_key: str = DUMMY_KEY):
    return load_plugin(name, base_url, api_key).DeepSeekWebSearchProvider()


def fast_clock(mod, advance: float = 0.0):
    """Replace the retry clock so a backoff does not stall the suite.

    `advance` is added on every POST. A test uses it to pretend the server
    took that long, which is what the 40s budget keys off.
    """
    state = {"now": 0.0, "sleeps": []}
    real_request = mod._request

    def monotonic():
        return state["now"]

    def sleep(seconds):
        state["sleeps"].append(seconds)
        state["now"] += seconds

    def request(url, payload, headers, **kwargs):
        # Advance *after* the request: the production deadline check runs while
        # the body is being read, so pretending the delay happened before the
        # send would make every simulated-attempt test hit that deadline.
        try:
            return real_request(url, payload, headers, **kwargs)
        finally:
            state["now"] += advance

    mod._monotonic = monotonic
    mod._sleep = sleep
    mod._uniform = lambda a, b: 0.0
    mod._request = request
    return state


# ── mock vendor ───────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    requests: list = []
    search_body: bytes = json.dumps({"results": [
        {"title": "Mock Title", "url": "https://example.invalid/1",
         "summary": "Mock Summary", "snippet": "ignored"},
        {"title": "Second", "url": "https://example.invalid/2", "snippet": "Only Snippet"},
    ]}).encode()
    fetch_body: bytes = json.dumps({
        "title": "Mock Page",
        # Escaped exactly as /v1/tools/fetch returns it — every punctuation
        # character backslashed — so the unescaping is falsifiable here.
        "content": "\\# Mock content\n\nSee \\[the docs\\]\\(https\\:\\/\\/example\\.invalid\\/d\\) for more\\.",
    }).encode()

    def log_message(self, *a):  # silence
        pass

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        type(self).requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        prefix = self.path.split("/v1/")[0]
        if prefix.startswith("/html429"):
            seen = sum(1 for r in type(self).requests if "/html429" in r["path"])
            if seen == 1:
                return self._send(429, _RATE_LIMIT)
            return self._send_raw(200, b"<html>not json</html>")
        if prefix.startswith("/once429"):
            seen = sum(1 for r in type(self).requests if "/once429" in r["path"])
            if seen == 1:
                return self._send(429, _RATE_LIMIT)
            return self._send_raw(200, type(self).search_body)
        if prefix.startswith("/ra_short"):
            return self._send(429, _RATE_LIMIT, {"Retry-After": "0.5"})
        if prefix.startswith("/ra_long"):
            return self._send(429, _RATE_LIMIT, {"Retry-After": "9"})
        if prefix.startswith("/ra_date"):
            return self._send(429, _RATE_LIMIT, {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
        if prefix.startswith("/ra_zero"):
            return self._send(429, _RATE_LIMIT, {"Retry-After": "0"})
        if prefix.startswith("/ra_equal"):
            return self._send(429, _RATE_LIMIT, {"Retry-After": "1"})
        if prefix.startswith("/ra_huge"):
            return self._send(429, _RATE_LIMIT, {"Retry-After": "30"})
        if prefix.startswith("/long400"):
            return self._send(400, {"error": {"message": "m" * 400, "type": "invalid_request_error",
                                              "param": None, "code": "invalid_request_error"}})
        if prefix.startswith("/badmsg"):
            return self._send_raw(400, b'{"error": {"message": 1}}')
        if prefix.startswith("/s") and prefix[2:].isdigit():
            code = int(prefix[2:])
            return self._send(code, {"error": {"message": f"status {code}", "type": "error",
                                               "param": None, "code": "error"}})
        if prefix.startswith("/r429"):
            return self._send(429, {"error": {"message": "Rate limit reached", "type": "rate_limit_error"}})
        if prefix.startswith("/err"):
            return self._send(500, {"error": {"message": "boom"}})
        if prefix.startswith("/html"):
            return self._send_raw(200, b"<html>not json</html>")
        if prefix.startswith("/body_content"):
            return self._send(200, {"results": [
                {"title": "Doc", "url": "https://example.invalid/doc1",
                 "summary": "Doc one summary", "content": "# Doc one"},
                {"title": "Empty", "url": "https://example.invalid/doc2",
                 "summary": "Doc two summary", "content": ""},
            ]})
        if prefix.startswith("/body_meta"):
            return self._send(200, {"results": [
                {"title": "Ranked", "url": "https://example.invalid/r1", "summary": "S1",
                 "rerank_score": 2.4, "authority": 3, "date": "2026-06-01T00:00:00+00:00",
                 "site_name": "Example News", "site_icon": "https://example.invalid/favicon.ico"},
                {"title": "Thin", "url": "https://example.invalid/r2", "snippet": "S2"},
            ]})
        if prefix.startswith("/shape_nullbody"):
            return self._send_raw(200, b"null")
        if prefix.startswith("/shape_null"):
            return self._send(200, {"results": None})
        if prefix.startswith("/shape_str"):
            return self._send(200, {"results": "notalist"})
        if prefix.startswith("/shape_list"):
            return self._send(200, {"results": ["oops", 42, None]})
        if prefix.startswith("/shape_mixed"):
            return self._send(200, {"results": [
                {"title": "Good", "url": "https://example.invalid/good", "summary": "ok"},
                "oops",
            ]})
        if prefix.startswith("/shape_empty"):
            return self._send(200, {"results": [{}]})
        if prefix.startswith("/shape_toplist"):
            return self._send_raw(200, json.dumps([1, 2, 3]).encode())
        if prefix.startswith("/body_surrogate"):
            return self._send(200, {"results": [
                {"title": "a\ud800", "url": "https://example.invalid/s",
                 "summary": "b\ud800", "content": "c\ud800"},
            ]})
        if prefix.startswith("/body_escaped"):
            return self._send(200, {"results": [
                {"title": "Esc", "url": "https://example.invalid/e",
                 "summary": "escaped", "content": "\\d+ digits, C:\\path"},
            ]})
        if prefix.startswith("/fetch_surrogate"):
            return self._send(200, {"title": "a\ud800", "content": "b\ud800"})
        if prefix.startswith("/gzip"):
            payload = json.dumps({"results": [
                {"title": "Gzipped", "url": "https://example.invalid/gz", "summary": "gz"},
            ]}).encode()
            compressed = gzip.compress(payload)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(compressed)))
            self.end_headers()
            self.wfile.write(compressed)
            return
        if prefix.startswith("/img"):
            request_body = json.loads(body.decode("utf-8") or "{}")
            requested_type = request_body.get("type")
            if prefix.startswith("/img_risk"):
                return self._send(400, {"error": {
                    "message": "Content Exists Risk",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "invalid_request_error",
                }})
            if prefix.startswith("/img_nonlist"):
                return self._send(200, {"type": requested_type, "results": "notalist"})
            if prefix.startswith("/img_missing"):
                return self._send(200, {"type": requested_type})
            if prefix.startswith("/img_empty"):
                return self._send(200, {"type": requested_type, "results": []})
            if prefix.startswith("/img_mismatch"):
                return self._send(200, {"type": "text", "results": []})
            if prefix.startswith("/img_nullurl"):
                return self._send(200, {"type": requested_type, "results": [
                    {"title": "Null Image", "url": "https://example.invalid/page/null",
                     "snippet": "Only snippet",
                     "image": {"url": None, "thumbnail_url": None,
                               "originurl": "https://img.example.invalid/orig.png",
                               "image_alt": "Alt text"}},
                ]})
            if prefix.startswith("/img_malformed"):
                return self._send(200, {"type": requested_type, "results": [
                    "not-a-row",
                    {"title": "Good", "url": "https://example.invalid/page/good",
                     "summary": "Good summary",
                     "image": {"url": "https://example.invalid/image/good"}},
                    42,
                ]})
            return self._send(200, {"type": requested_type, "results": [
                {
                    "image": {
                        "originurl": "https://img.example.invalid/origin.png",
                        "image_alt": "Poster alt",
                        "url": "https://image.example.invalid/opaque-token",
                        "thumbnail_url": "https://image.example.invalid/thumb-token",
                    },
                    "rerank_score": 2.1,
                    "title": "Poster Result",
                    "url": "https://example.invalid/page/1",
                    "snippet": "Short snippet",
                    "summary": "Long summary",
                    "content": [
                        {"type": "text", "text": "Page text"},
                        {"type": "image", "img_url": "https://img.example.invalid/segment.png",
                         "img_alt": "Segment"},
                    ],
                    "site_name": "Example Site",
                    "site_icon": "https://example.invalid/favicon.ico",
                    "date": "2026-06-01T08:00:00+08:00",
                    "authority": 2,
                },
                {
                    "title": "Second Image",
                    "url": "https://example.invalid/page/2",
                    "snippet": "Snippet only",
                    "image": {
                        "url": "https://image.example.invalid/opaque-token-2",
                        "thumbnail_url": None,
                    },
                },
            ]})
        if prefix.startswith("/mixed"):
            if self.path.endswith(_FETCH):
                request_body = json.loads(body.decode("utf-8") or "{}")
                if "boom" in str(request_body.get("url", "")):
                    return self._send(500, {"error": {"message": "boom"}})
                return self._send_raw(200, type(self).fetch_body)
            return self._send_raw(200, type(self).search_body)
        if prefix.startswith("/trickle"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "1000")
            self.end_headers()
            for _ in range(100):
                try:
                    self.wfile.write(b"x")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                time.sleep(0.05)
            return
        if self.path.endswith(_FETCH):
            return self._send_raw(200, type(self).fetch_body)
        return self._send_raw(200, type(self).search_body)

    def _send(self, code, obj, headers=None):
        self._send_raw(code, json.dumps(obj).encode(), headers)

    def _send_raw(self, code, payload: bytes, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class MockVendor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        Handler.requests.clear()

    def last_body(self):
        return json.loads(Handler.requests[-1]["body"])


# ── unit: base-URL guard ──────────────────────────────────────────────────────
class TestBaseUrlGuard(unittest.TestCase):
    ACCEPTED = [
        (None, DEFAULT_BASE),
        ("", DEFAULT_BASE),
        ("https://api.deepseek.com", "https://api.deepseek.com"),
        ("https://api.deepseek.com/", "https://api.deepseek.com"),
        ("http://127.0.0.1:9/ok", "http://127.0.0.1:9/ok"),
        ("http://localhost:8888/mock", "http://localhost:8888/mock"),
        ("http://[::1]:9000", "http://[::1]:9000"),
    ]
    REFUSED = [
        "https://evil.example",
        "http://api.deepseek.com",
        "http://169.254.169.254",
        "https://api.deepseek.com@evil.example",
        "https://user:pass@api.deepseek.com",
        "https://api.deepseek.com.evil.example",
        "https://api.deepseek.com./",
        "ftp://api.deepseek.com",
    ]

    def test_accepted_overrides(self):
        for i, (value, expected) in enumerate(self.ACCEPTED):
            with self.subTest(env=value):
                mod = load_plugin(f"guard_ok_{i}", value)
                self.assertEqual(mod._BASE, expected)
                self.assertTrue(mod._SEARCH_URL.endswith(_URL))
                self.assertTrue(mod._FETCH_URL.endswith(_FETCH))

    def test_refused_overrides_fall_back(self):
        for i, value in enumerate(self.REFUSED):
            with self.subTest(env=value):
                mod = load_plugin(f"guard_no_{i}", value)
                self.assertEqual(mod._BASE, DEFAULT_BASE)


# ── unit: UTF-8 sanitising ────────────────────────────────────────────────────
class TestUtf8Safe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_plugin("utf8_mod", None)

    def test_unpaired_surrogates_replaced(self):
        self.assertEqual(self.mod._utf8_safe("a\ud800b"), "a\ufffdb")
        self.assertEqual(self.mod._utf8_safe("\udfff"), "\ufffd")

    def test_valid_text_untouched(self):
        for text in ["plain", "🚀 👨‍👩‍👧‍👦", "الذكاء الاصطناعي", "搜索与抓取", "a\x00b"]:
            self.assertEqual(self.mod._utf8_safe(text), text)

    def test_result_is_encodable(self):
        self.mod._utf8_safe("lone \ud800 surrogate").encode("utf-8")


# ── unit: fetch unescaping ────────────────────────────────────────────────────
class TestUnescape(unittest.TestCase):
    """The fetch endpoint escapes every punctuation character in page text.
    `__init__.py` reverses exactly that, and nothing else."""

    @classmethod
    def setUpClass(cls):
        cls.mod = load_plugin("unescape_mod", None)

    def test_punctuation_escapes_are_removed(self):
        u = self.mod._unescape_markdown
        self.assertEqual(u("\\# Heading"), "# Heading")
        self.assertEqual(u("a \\| b"), "a | b")
        self.assertEqual(u("\\- item"), "- item")
        self.assertEqual(u("100\\% done"), "100% done")

    def test_link_markdown_is_restored(self):
        u = self.mod._unescape_markdown
        self.assertEqual(
            u("\\[the docs\\]\\(https\\:\\/\\/example\\.invalid\\/d\\)"),
            "[the docs](https://example.invalid/d)",
        )

    def test_letter_escapes_survive(self):
        """Only punctuation is unescaped, so escapes and regexes in prose stay."""
        u = self.mod._unescape_markdown
        for text in ["a\\nb", "\\d+ digits", "\\u2014 dash", "C:\\path"]:
            with self.subTest(text=text):
                self.assertEqual(u(text), text)

    def test_text_without_escapes_is_untouched(self):
        u = self.mod._unescape_markdown
        for text in ["plain", "# already clean", "🚀 emoji", "搜索与抓取"]:
            with self.subTest(text=text):
                self.assertEqual(u(text), text)


# ── contract: search ──────────────────────────────────────────────────────────
class TestSearchContract(MockVendor):
    def test_limit_clamped_and_payload_shape(self):
        p = provider("s_clamp", f"{self.base}/ok")
        for given, expected in ((0, 1), (7, 7), (999, 50), (1, 1), (50, 50)):
            with self.subTest(limit=given):
                Handler.requests.clear()
                p.search("q", limit=given)
                self.assertEqual(self.last_body(), {"query": "q", "count": expected})

    def test_auth_and_content_type_headers(self):
        p = provider("s_hdr", f"{self.base}/ok")
        p.search("q")
        h = Handler.requests[-1]["headers"]
        self.assertEqual(h.get("Authorization"), f"Bearer {DUMMY_KEY}")
        self.assertIn("application/json", h.get("Content-Type", ""))

    def test_result_mapping_prefers_summary_then_snippet(self):
        p = provider("s_map", f"{self.base}/ok")
        out = p.search("q", limit=2)
        self.assertTrue(out["success"])
        self.assertEqual(out["data"]["web"][0], {
            "title": "Mock Title", "url": "https://example.invalid/1",
            "description": "Mock Summary", "position": 1,
            "rerank_score": None, "authority": None, "date": None,
            "site_name": None, "site_icon": None})
        self.assertEqual(out["data"]["web"][1]["description"], "Only Snippet")
        self.assertEqual(out["data"]["web"][1]["position"], 2)

    def test_quality_freshness_and_provenance_are_mapped(self):
        """A caller can filter and attribute a result set without fetching it."""
        out = provider("s_meta", f"{self.base}/body_meta").search("q", limit=2)
        first, second = out["data"]["web"]
        self.assertEqual(first["rerank_score"], 2.4)
        self.assertEqual(first["authority"], 3)
        self.assertEqual(first["date"], "2026-06-01T00:00:00+00:00")
        self.assertEqual(first["site_name"], "Example News")
        self.assertEqual(first["site_icon"], "https://example.invalid/favicon.ico")
        self.assertEqual(second["title"], "Thin")
        for field in ("rerank_score", "authority", "date", "site_name", "site_icon"):
            with self.subTest(field=field):
                self.assertIn(field, second)
                self.assertIsNone(second[field])

    def test_need_content_is_off_by_default(self):
        """The default stays metadata-only: no flag on the wire, no content key."""
        os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)
        p = provider("s_nc_default", f"{self.base}/body_content")
        out = p.search("q", limit=2)
        self.assertEqual(self.last_body(), {"query": "q", "count": 2})
        for hit in out["data"]["web"]:
            self.assertNotIn("content", hit)

    def test_need_content_opt_in_sends_the_flag_and_maps_content(self):
        os.environ["DEEPSEEK_SEARCH_NEED_CONTENT"] = "1"
        try:
            p = provider("s_nc_on", f"{self.base}/body_content")
            out = p.search("q", limit=2)
            self.assertEqual(self.last_body(),
                             {"query": "q", "count": 2, "need_content": True})
            self.assertEqual([h["content"] for h in out["data"]["web"]],
                             ["# Doc one", ""])
        finally:
            os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)

    def test_need_content_flag_spellings(self):
        mod = load_plugin("s_nc_flag", None)
        for value in ("1", "true", "TRUE", "Yes", "on", " on "):
            with self.subTest(value=value):
                os.environ["DEEPSEEK_SEARCH_NEED_CONTENT"] = value
                self.assertTrue(mod._need_content_enabled())
        for value in ("", "0", "no", "off", "false", "nope"):
            with self.subTest(value=value):
                os.environ["DEEPSEEK_SEARCH_NEED_CONTENT"] = value
                self.assertFalse(mod._need_content_enabled())
        os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)

    def test_need_content_setting_sends_the_flag(self):
        """A ticked setting is what puts need_content on the wire."""
        os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)
        mod = load_plugin("s_nc_setting_on", f"{self.base}/body_content")
        p = mod.DeepSeekWebSearchProvider(lambda key: True)
        p.search("q", limit=2)
        self.assertEqual(self.last_body(),
                         {"query": "q", "count": 2, "need_content": True})

    def test_need_content_setting_wins_over_the_env_var(self):
        """An ambient variable must not override a choice made in the UI."""
        os.environ["DEEPSEEK_SEARCH_NEED_CONTENT"] = "1"
        try:
            mod = load_plugin("s_nc_setting_off", f"{self.base}/body_content")
            p = mod.DeepSeekWebSearchProvider(lambda key: False)
            p.search("q", limit=2)
            self.assertEqual(self.last_body(), {"query": "q", "count": 2})
        finally:
            os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)

    def test_unset_setting_falls_back_to_the_env_var(self):
        """None means "not set", not "off": the environment still works."""
        os.environ["DEEPSEEK_SEARCH_NEED_CONTENT"] = "1"
        try:
            mod = load_plugin("s_nc_setting_unset", f"{self.base}/body_content")
            p = mod.DeepSeekWebSearchProvider(lambda key: None)
            p.search("q", limit=2)
            self.assertEqual(self.last_body(),
                             {"query": "q", "count": 2, "need_content": True})
        finally:
            os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)

    def test_a_non_boolean_setting_does_not_enable_content(self):
        """"true" in a hand-edited config is not consent; a bool or nothing."""
        os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)
        mod = load_plugin("s_nc_setting_str", f"{self.base}/body_content")
        p = mod.DeepSeekWebSearchProvider(
            lambda key: "true" if key == "need_content" else None)
        p.search("q", limit=2)
        self.assertEqual(self.last_body(), {"query": "q", "count": 2})

    def test_a_failing_settings_reader_does_not_break_search(self):
        """A settings read is a preference, never a capability gate."""
        os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)
        mod = load_plugin("s_nc_setting_raises", f"{self.base}/body_content")

        def boom(key):
            raise RuntimeError("config unavailable")

        out = mod.DeepSeekWebSearchProvider(boom).search("q", limit=2)
        self.assertTrue(out["success"])
        self.assertEqual(self.last_body(), {"query": "q", "count": 2})

    def test_localization_setting_is_sent(self):
        """A set IP reaches the wire, next to the query and count."""
        mod = load_plugin("s_loc_on", f"{self.base}/body_content")
        p = mod.DeepSeekWebSearchProvider(
            lambda key: "203.0.113.7" if key == "localization" else None)
        p.search("q", limit=2)
        self.assertEqual(self.last_body(),
                         {"query": "q", "count": 2, "localization": "203.0.113.7"})

    def test_localization_is_not_sent_when_unset(self):
        """Unset, empty and whitespace all mean "no localisation"."""
        for index, value in enumerate((None, "", "   ")):
            with self.subTest(value=value):
                mod = load_plugin(f"s_loc_off_{index}", f"{self.base}/body_content")
                p = mod.DeepSeekWebSearchProvider(lambda key, v=value: v)
                out = p.search("q", limit=2)
                self.assertTrue(out["success"])
                self.assertNotIn("localization", self.last_body())

    def test_a_junk_localization_is_not_sent(self):
        """The API takes an IP; anything else is refused here, not billed."""
        for index, value in enumerate(("not-an-ip", "1.2.3.4.5", "::zzz", 203, True)):
            with self.subTest(value=value):
                os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)
                mod = load_plugin(f"s_loc_bad_{index}", f"{self.base}/body_content")
                p = mod.DeepSeekWebSearchProvider(lambda key, v=value: v)
                out = p.search("q", limit=2)
                self.assertTrue(out["success"])
                self.assertNotIn("localization", self.last_body())

    def test_query_is_utf8_sanitised_before_send(self):
        p = provider("s_sur", f"{self.base}/ok")
        p.search("lone \ud800 query")
        self.assertEqual(self.last_body()["query"], "lone \ufffd query")

    def test_query_at_vendor_cap_is_sent_unchanged(self):
        """10,000 characters is the vendor's documented maximum, not over it."""
        query = "a " * 4999 + "ab"
        self.assertEqual(len(query), 10000)
        provider("s_q10000", f"{self.base}/ok").search(query)
        self.assertEqual(self.last_body()["query"], query)

    def test_query_over_cap_is_clamped_to_a_word_boundary(self):
        query = "word " * 2500
        self.assertEqual(len(query), 12500)
        provider("s_q12500", f"{self.base}/ok").search(query)
        sent = self.last_body()["query"]
        self.assertLessEqual(len(sent), 10000)
        self.assertGreaterEqual(len(sent), 7500)
        self.assertTrue(query.startswith(sent), sent)
        self.assertTrue(sent.endswith("word"), sent)
        self.assertNotEqual(sent, query[:10000],
                            "a boundary cut must be preferred over a hard cut")

    def test_query_clamp_logs_one_warning(self):
        query = "word " * 2500
        mod = load_plugin("s_qlog", f"{self.base}/ok")
        with self.assertLogs(mod.__name__, level="WARNING") as captured:
            mod.DeepSeekWebSearchProvider().search(query)
        self.assertEqual(len(captured.records), 1)
        message = captured.records[0].getMessage()
        self.assertIn("12500", message)
        self.assertIn("10000", message)

    def test_query_without_spaces_hard_cuts(self):
        query = "a" * 12000
        provider("s_qhard", f"{self.base}/ok").search(query)
        sent = self.last_body()["query"]
        self.assertEqual(len(sent), 10000)
        self.assertTrue(query.startswith(sent))

    def test_clamp_counts_characters_not_bytes(self):
        query = "\u00e9" * 12000  # 12,000 characters, 24,000 UTF-8 bytes
        provider("s_qbytes", f"{self.base}/ok").search(query)
        sent = self.last_body()["query"]
        self.assertEqual(len(sent), 10000)
        self.assertGreater(len(sent.encode("utf-8")), 10000)

    def test_query_clamp_only_accepts_a_late_word_boundary(self):
        """A space before 7,500 characters is ignored in favour of a hard cut."""
        early = "a" * 7000 + " " + "b" * 4000
        provider("s_qfloor_early", f"{self.base}/ok").search(early)
        self.assertEqual(self.last_body()["query"], early[:10000])
        Handler.requests.clear()
        late = "a" * 7500 + " " + "b" * 4000
        provider("s_qfloor_late", f"{self.base}/ok").search(late)
        self.assertEqual(self.last_body()["query"], late[:7500])

    def test_empty_results_is_success(self):
        p = provider("s_null", f"{self.base}/shape_null")
        out = p.search("q")
        self.assertTrue(out["success"])
        self.assertEqual(out["data"]["web"], [])

    def test_hostile_shapes_are_graceful(self):
        # A list of non-dict rows is skipped row by row, so the call is still a
        # success with no hits. A non-list `results` or non-dict top level is a
        # clear error, not an AttributeError.
        out = provider("s_list", f"{self.base}/shape_list").search("q")
        self.assertTrue(out["success"])
        self.assertEqual(out["data"]["web"], [])
        for name, prefix in (("str", "/shape_str"), ("toplist", "/shape_toplist")):
            with self.subTest(shape=name):
                out = provider(f"s_{name}", f"{self.base}{prefix}").search("q")
                self.assertFalse(out["success"])
                self.assertIn("DeepSeek search failed:", out["error"])

    def test_a_malformed_row_does_not_discard_good_hits(self):
        out = provider("s_mixed", f"{self.base}/shape_mixed").search("q")
        self.assertTrue(out["success"], out)
        self.assertEqual([hit["title"] for hit in out["data"]["web"]], ["Good"])
        self.assertEqual(out["data"]["web"][0]["position"], 1)


# ── contract: image search ────────────────────────────────────────────────────
class _ToolCtx:
    def __init__(self, settings=None):
        self.settings = dict(settings or {})
        self.provider = None
        self.tools = []

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def register_web_search_provider(self, provider):
        self.provider = provider

    def register_tool(self, **kwargs):
        self.tools.append(kwargs)


class TestImageSearchContract(MockVendor):
    def _tool(self, name, prefix="/img", settings=None, api_key=DUMMY_KEY):
        mod = load_plugin(name, f"{self.base}{prefix}", api_key)
        ctx = _ToolCtx(settings)
        mod.register(ctx)
        tools = [t for t in ctx.tools if t.get("name") == "deepseek_image_search"]
        self.assertEqual(len(tools), 1, "register() must register deepseek_image_search")
        return mod, ctx, tools[0]

    def _call(self, tool, params):
        raw = tool["handler"](params)
        self.assertIsInstance(raw, str)
        return json.loads(raw)

    def test_text_to_image_payload_and_mapping(self):
        _, _, tool = self._tool("img_t2i")
        out = self._call(tool, {"query": "red fox poster"})
        self.assertTrue(out["success"], out)
        self.assertEqual(self.last_body(),
                         {"type": "text_to_image", "query": "red fox poster", "count": 5})
        self.assertNotIn("image", self.last_body())
        self.assertTrue(Handler.requests[-1]["path"].endswith(_URL))
        self.assertEqual(out["data"]["type"], "text_to_image")
        results = out["data"]["results"]
        self.assertEqual(len(results), 2)
        first, second = results
        self.assertEqual(set(first), {
            "position", "title", "url", "description", "image_url",
            "thumbnail_url", "origin_url", "image_alt", "rerank_score",
            "authority", "date", "site_name", "site_icon",
        })
        self.assertEqual(first["position"], 1)
        self.assertEqual(first["title"], "Poster Result")
        self.assertEqual(first["url"], "https://example.invalid/page/1")
        self.assertEqual(first["description"], "Long summary")
        self.assertEqual(first["image_url"], "https://image.example.invalid/opaque-token")
        self.assertEqual(first["thumbnail_url"], "https://image.example.invalid/thumb-token")
        self.assertEqual(first["origin_url"], "https://img.example.invalid/origin.png")
        self.assertEqual(first["image_alt"], "Poster alt")
        self.assertEqual(first["rerank_score"], 2.1)
        self.assertEqual(first["authority"], 2)
        self.assertEqual(first["date"], "2026-06-01T08:00:00+08:00")
        self.assertEqual(first["site_name"], "Example Site")
        self.assertEqual(first["site_icon"], "https://example.invalid/favicon.ico")
        self.assertEqual(second["position"], 2)
        self.assertEqual(second["description"], "Snippet only")
        self.assertIsNone(second["thumbnail_url"])

    def test_image_to_image_with_image_url(self):
        _, _, tool = self._tool("img_url")
        out = self._call(tool, {
            "image_url": "https://img.example.invalid/query.png",
            "query": "same style poster",
        })
        self.assertTrue(out["success"], out)
        self.assertEqual(self.last_body(), {
            "type": "image_to_image",
            "query": "same style poster",
            "count": 5,
            "image": {"url": "https://img.example.invalid/query.png"},
        })
        self.assertEqual(out["data"]["type"], "image_to_image")

    def test_image_to_image_with_base64_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "query.png"
            data = b"\x89PNG\r\n\x1a\nfake-image-bytes"
            path.write_bytes(data)
            _, _, tool = self._tool("img_b64")
            out = self._call(tool, {"image_path": str(path)})
        self.assertTrue(out["success"], out)
        body = self.last_body()
        self.assertEqual(body["type"], "image_to_image")
        self.assertNotIn("query", body)
        self.assertEqual(set(body["image"]), {"base64"})
        encoded = body["image"]["base64"]
        self.assertFalse(encoded.startswith("data:"))
        self.assertEqual(base64.b64decode(encoded), data)
        self.assertEqual(out["data"]["type"], "image_to_image")

    def test_both_image_arguments_are_refused_before_request(self):
        _, _, tool = self._tool("img_both")
        out = self._call(tool, {
            "image_url": "https://img.example.invalid/query.png",
            "image_path": "/tmp/also-an-image.png",
        })
        self.assertFalse(out["success"])
        self.assertIn("mutually exclusive", out["error"])
        self.assertEqual(Handler.requests, [])

    def test_no_image_and_no_query_is_refused_before_request(self):
        _, _, tool = self._tool("img_noquery")
        for params in ({}, {"count": 3}, {"query": "   "}, {"query": ""}):
            with self.subTest(params=params):
                Handler.requests.clear()
                out = self._call(tool, params)
                self.assertFalse(out["success"])
                self.assertEqual(Handler.requests, [])

    def test_region_without_image_is_refused_before_request(self):
        _, _, tool = self._tool("img_region_noimg")
        out = self._call(tool, {
            "query": "cat",
            "region": {"x_min": 0.1, "y_min": 0.1, "x_max": 0.9, "y_max": 0.9},
        })
        self.assertFalse(out["success"])
        self.assertIn("region", out["error"])
        self.assertEqual(Handler.requests, [])

    def test_region_bounds_are_refused_before_request(self):
        bad_regions = [
            {"x_min": -0.1, "y_min": 0.1, "x_max": 0.9, "y_max": 0.9},
            {"x_min": 0.1, "y_min": 0.1, "x_max": 1.1, "y_max": 0.9},
            {"x_min": 0.5, "y_min": 0.1, "x_max": 0.5, "y_max": 0.9},
            {"x_min": 0.1, "y_min": 0.8, "x_max": 0.9, "y_max": 0.2},
            {"x_min": 0.1, "y_min": 0.1, "x_max": 0.9},
            {"x_min": 0.1, "y_min": 0.1, "x_max": "0.9", "y_max": 0.9},
            {"x_min": 0.1, "y_min": 0.1, "x_max": True, "y_max": 0.9},
            "not-an-object",
        ]
        _, _, tool = self._tool("img_region_bounds")
        for index, region in enumerate(bad_regions):
            with self.subTest(region=region):
                Handler.requests.clear()
                out = self._call(tool, {
                    "image_url": "https://img.example.invalid/query.png",
                    "region": region,
                })
                self.assertFalse(out["success"], index)
                self.assertEqual(Handler.requests, [])

    def test_missing_and_oversized_files_are_refused_before_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.png"
            oversized = Path(tmp) / "oversized.bin"
            with open(oversized, "wb") as fh:
                fh.truncate(32 * 1024 * 1024 + 1)
            _, _, tool = self._tool("img_files")
            for path in (missing, oversized):
                with self.subTest(path=str(path)):
                    Handler.requests.clear()
                    out = self._call(tool, {"image_path": str(path)})
                    self.assertFalse(out["success"])
                    self.assertEqual(Handler.requests, [])

    def test_count_is_clamped_1_to_50(self):
        _, _, tool = self._tool("img_count")
        cases = [
            ({}, 5),
            ({"count": 0}, 1),
            ({"count": -5}, 1),
            ({"count": 1}, 1),
            ({"count": 7}, 7),
            ({"count": 50}, 50),
            ({"count": 51}, 50),
            ({"count": 999}, 50),
        ]
        for extra, expected in cases:
            with self.subTest(extra=extra):
                Handler.requests.clear()
                out = self._call(tool, {"query": "q", **extra})
                self.assertTrue(out["success"], out)
                self.assertEqual(self.last_body()["count"], expected)

    def test_query_is_clamped_at_10000(self):
        _, _, tool = self._tool("img_qclamp")
        exact = "x" * 10000
        out = self._call(tool, {"query": exact})
        self.assertTrue(out["success"], out)
        self.assertEqual(self.last_body()["query"], exact)
        long_query = "word " * 2500
        Handler.requests.clear()
        out = self._call(tool, {"query": long_query})
        self.assertTrue(out["success"], out)
        sent = self.last_body()["query"]
        self.assertLessEqual(len(sent), 10000)
        self.assertGreaterEqual(len(sent), 7500)
        self.assertTrue(long_query.startswith(sent))
        Handler.requests.clear()
        out = self._call(tool, {
            "image_url": "https://img.example.invalid/query.png",
            "query": long_query,
        })
        self.assertTrue(out["success"], out)
        self.assertLessEqual(len(self.last_body()["query"]), 10000)

    def test_need_content_and_localization_settings_are_reused(self):
        _, _, tool = self._tool("img_settings",
                                settings={"need_content": True, "localization": "203.0.113.7"})
        out = self._call(tool, {"query": "q"})
        self.assertTrue(out["success"], out)
        body = self.last_body()
        self.assertIs(body.get("need_content"), True)
        self.assertEqual(body.get("localization"), "203.0.113.7")
        self.assertEqual(out["data"]["results"][0]["content"], [
            {"type": "text", "text": "Page text"},
            {"type": "image", "img_url": "https://img.example.invalid/segment.png",
             "img_alt": "Segment"},
        ])
        Handler.requests.clear()
        _, _, plain = self._tool("img_plain_settings")
        out = self._call(plain, {"query": "q"})
        self.assertTrue(out["success"], out)
        self.assertNotIn("need_content", self.last_body())
        self.assertNotIn("localization", self.last_body())
        self.assertNotIn("content", out["data"]["results"][0])

    def test_need_content_env_fallback_is_reused(self):
        os.environ["DEEPSEEK_SEARCH_NEED_CONTENT"] = "1"
        try:
            _, _, tool = self._tool("img_nc_env")
            out = self._call(tool, {"query": "q"})
        finally:
            os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)
        self.assertTrue(out["success"], out)
        self.assertIs(self.last_body().get("need_content"), True)
        self.assertIn("content", out["data"]["results"][0])

    def test_null_image_url_maps_to_none(self):
        _, _, tool = self._tool("img_nullurl", prefix="/img_nullurl")
        out = self._call(tool, {"query": "q"})
        self.assertTrue(out["success"], out)
        hit = out["data"]["results"][0]
        self.assertIsNone(hit["image_url"])
        self.assertIsNone(hit["thumbnail_url"])
        self.assertEqual(hit["origin_url"], "https://img.example.invalid/orig.png")
        self.assertEqual(hit["image_alt"], "Alt text")
        self.assertEqual(hit["description"], "Only snippet")
        self.assertEqual(hit["position"], 1)

    def test_malformed_row_is_skipped(self):
        _, _, tool = self._tool("img_malformed", prefix="/img_malformed")
        out = self._call(tool, {"query": "q"})
        self.assertTrue(out["success"], out)
        results = out["data"]["results"]
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["title"], "Good")
        self.assertEqual(results[0]["position"], 1)

    def test_non_list_and_missing_results_are_errors(self):
        for index, prefix in enumerate(("/img_nonlist", "/img_missing")):
            with self.subTest(prefix=prefix):
                # clear the handler registry for each freshly loaded module
                mod, _, tool = self._tool(f"img_shape_{index}", prefix=prefix)
                out = self._call(tool, {"query": "q"})
                self.assertFalse(out["success"])
                self.assertIn("DeepSeek image search failed:", out["error"])
                self.assertEqual(len(Handler.requests), 1)
                Handler.requests.clear()

    def test_empty_results_is_success(self):
        _, _, tool = self._tool("img_empty", prefix="/img_empty")
        out = self._call(tool, {"query": "q"})
        self.assertEqual(out, {
            "success": True,
            "data": {"type": "text_to_image", "results": []},
        })

    def test_upstream_400_content_risk_becomes_error_envelope(self):
        _, _, tool = self._tool("img_risk", prefix="/img_risk")
        out = self._call(tool, {"query": "q"})
        self.assertFalse(out["success"])
        self.assertIn("HTTP 400", out["error"])
        self.assertIn("Content Exists Risk", out["error"])
        self.assertEqual(len(Handler.requests), 1)

    def test_echoed_type_mismatch_is_error(self):
        _, _, tool = self._tool("img_mismatch", prefix="/img_mismatch")
        out = self._call(tool, {"query": "q"})
        self.assertFalse(out["success"])
        self.assertIn("type", out["error"].lower())
        self.assertEqual(len(Handler.requests), 1)

    def test_handler_never_raises(self):
        _, _, tool = self._tool("img_safe")
        for bad in (None, 42, "not a dict", {"query": 123}, {"count": "abc"},
                    {"image_url": "ftp://example.invalid/a.png"},
                    {"query": "q", "region": "nope"}):
            with self.subTest(bad=bad):
                raw = tool["handler"](bad)
                self.assertIsInstance(raw, str)
                parsed = json.loads(raw)
                self.assertIsInstance(parsed, dict)
                self.assertFalse(parsed["success"])
                self.assertTrue(parsed["error"])
        Handler.requests.clear()
        out = self._call_kwargs(tool, {"query": "q"}, session_id="sess")
        self.assertTrue(out["success"], out)

    def _call_kwargs(self, tool, params, **kwargs):
        raw = tool["handler"](params, **kwargs)
        self.assertIsInstance(raw, str)
        return json.loads(raw)

    def test_missing_key_returns_an_error_string(self):
        _, _, tool = self._tool("img_nokey", api_key="")
        self.assertFalse(tool["check_fn"]())
        raw = tool["handler"]({"query": "cat"})
        self.assertIsInstance(raw, str)
        out = json.loads(raw)
        self.assertFalse(out["success"])
        self.assertIn("DEEPSEEK_API_KEY", out["error"])
        self.assertEqual(Handler.requests, [])

    def test_register_registers_both_provider_and_tool(self):
        mod, ctx, tool = self._tool("img_register")
        self.assertIsNotNone(ctx.provider)
        self.assertEqual(ctx.provider.name, "deepseek")
        self.assertEqual(tool["name"], "deepseek_image_search")
        self.assertEqual(tool["toolset"], "deepseek_search")
        self.assertEqual(tool["requires_env"], ["DEEPSEEK_API_KEY"])
        self.assertEqual(tool["emoji"], "🖼️")
        self.assertTrue(tool["description"])
        schema = tool["schema"]
        self.assertIsInstance(schema, dict)
        self.assertEqual(schema["name"], "deepseek_image_search")
        self.assertTrue(schema["description"])
        params = schema["parameters"]
        self.assertEqual(params["type"], "object")
        self.assertEqual(set(params["properties"]),
                         {"query", "image_url", "image_path", "region", "count"})
        self.assertEqual(params["properties"]["count"]["default"], 5)
        self.assertTrue(callable(tool["handler"]))
        self.assertTrue(callable(tool["check_fn"]))
        self.assertIs(tool["check_fn"](), True)


# ── contract: extract ─────────────────────────────────────────────────────────
class TestExtractContract(MockVendor):
    def test_success_mapping(self):
        p = provider("e_ok", f"{self.base}/ok")
        out = p.extract(["https://example.invalid/x"])
        self.assertEqual(len(out), 1)
        self.assertNotIn("error", out[0])
        self.assertEqual(out[0]["title"], "Mock Page")
        self.assertEqual(out[0]["content"], "# Mock content\n\nSee [the docs](https://example.invalid/d) for more.")
        self.assertEqual(out[0]["raw_content"], out[0]["content"])
        self.assertEqual(out[0]["metadata"]["sourceURL"], "https://example.invalid/x")
        self.assertTrue(Handler.requests[-1]["path"].endswith(_FETCH))

    def test_fetched_markdown_is_unescaped_in_both_fields(self):
        """Hermes reads `raw_content` first — it derives the model-visible content
        and the disk cache from it — so leaving the vendor's escaping there would
        reintroduce it in every cached and budgeted result."""
        out = provider("e_unesc", f"{self.base}/ok").extract(["https://example.invalid/x"])
        for field in ("content", "raw_content"):
            text = out[0][field]
            with self.subTest(field=field):
                self.assertNotIn("\\#", text)
                self.assertNotIn("\\[", text)
                self.assertRegex(text, r"^# Mock content")
                self.assertIn("[the docs](https://example.invalid/d)", text)

    def test_empty_url_list(self):
        self.assertEqual(provider("e_empty", f"{self.base}/ok").extract([]), [])

    def test_per_url_errors_do_not_abort_the_batch(self):
        p = provider("e_mixed", f"{self.base}/ok")
        out = p.extract(["https://example.invalid/1", "https://example.invalid/2"])
        self.assertEqual(len(out), 2)
        self.assertEqual([e["url"] for e in out],
                         ["https://example.invalid/1", "https://example.invalid/2"])

    def test_failure_shape_is_per_entry(self):
        mod = load_plugin("e_err", f"{self.base}/err")
        fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().extract(["https://example.invalid/x"])
        self.assertIn("error", out[0])
        self.assertIn("HTTP 500", out[0]["error"])

    def test_urls_are_utf8_sanitised(self):
        p = provider("e_sur", f"{self.base}/ok")
        out = p.extract(["https://example.invalid/\ud800p"])
        self.assertEqual(out[0]["url"], "https://example.invalid/\ufffdp")


# ── errors ────────────────────────────────────────────────────────────────────
class TestErrorPaths(MockVendor):
    def test_missing_key_is_graceful_for_both_capabilities(self):
        p = provider("err_nokey", f"{self.base}/ok", api_key="")
        self.assertFalse(p.is_available())
        s = p.search("q")
        self.assertFalse(s["success"])
        self.assertIn("DEEPSEEK_API_KEY", s["error"])
        e = p.extract(["https://example.invalid/x"])
        self.assertIn("DEEPSEEK_API_KEY", e[0]["error"])

    def test_rate_limit_is_retried_then_reported(self):
        mod = load_plugin("err_429", f"{self.base}/r429")
        clock = fast_clock(mod)
        with self.assertLogs(mod.__name__, level="WARNING") as captured:
            out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(
            out["error"],
            "DeepSeek search failed: HTTP 429: Rate limit reached (after 2 retries)",
        )
        self.assertEqual(len(Handler.requests), 3)
        self.assertEqual(clock["sleeps"], [1.0, 2.0])
        retry_lines = [line for line in captured.output if "retry " in line]
        self.assertEqual(retry_lines, [
            f"WARNING:{mod.__name__}:DeepSeek HTTP 429, retry 1/2",
            f"WARNING:{mod.__name__}:DeepSeek HTTP 429, retry 2/2",
        ])
        self.assertNotIn(DUMMY_KEY, "\n".join(captured.output))

    def test_retry_then_success_keeps_the_result_shape(self):
        mod = load_plugin("retry_ok", f"{self.base}/once429")
        clock = fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().search("q", limit=2)
        self.assertTrue(out["success"], out)
        self.assertEqual(set(out), {"success", "data"})
        self.assertEqual(set(out["data"]), {"web"})
        self.assertEqual(len(Handler.requests), 2)
        self.assertEqual(clock["sleeps"], [1.0])
        self.assertNotIn("retry", json.dumps(out))

    def test_extract_rate_limit_stays_a_per_entry_error(self):
        mod = load_plugin("retry_ext", f"{self.base}/r429")
        fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().extract(["https://example.invalid/x"])
        self.assertEqual(
            out[0]["error"],
            "DeepSeek fetch failed: HTTP 429: Rate limit reached (after 2 retries)",
        )
        self.assertNotIn("blocked_by_policy", out[0])

    def test_terminal_statuses_are_single_shot(self):
        for code in (400, 403, 404):
            with self.subTest(code=code):
                Handler.requests.clear()
                mod = load_plugin(f"term_{code}", f"{self.base}/s{code}")
                clock = fast_clock(mod)
                out = mod.DeepSeekWebSearchProvider().search("q")
                self.assertEqual(
                    out["error"],
                    f"DeepSeek search failed: HTTP {code}: status {code}",
                )
                self.assertEqual(len(Handler.requests), 1)
                self.assertEqual(clock["sleeps"], [])

    def test_payment_required_says_to_top_up(self):
        mod = load_plugin("err_402", f"{self.base}/s402")
        clock = fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(
            out["error"],
            "DeepSeek search failed: HTTP 402: status 402. "
            "Top up the DeepSeek account before retrying.",
        )
        self.assertEqual(len(Handler.requests), 1)
        self.assertEqual(clock["sleeps"], [])

    def test_empty_402_says_insufficient_balance(self):
        mod = load_plugin("err_402empty", f"{self.base}/ok")

        def request(*_a, **_k):
            return mod.httpx.Response(402, content=b"", extensions={"reason_phrase": b""})

        mod._request = request
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(
            out["error"],
            "DeepSeek search failed: HTTP 402: Insufficient balance. "
            "Top up the DeepSeek account before retrying.",
        )

    def test_vendor_message_is_capped_at_300_characters(self):
        mod = load_plugin("err_long", f"{self.base}/long400")
        fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(out["error"], "DeepSeek search failed: HTTP 400: " + ("m" * 300))

    def test_non_string_error_message_falls_back_to_the_body(self):
        mod = load_plugin("err_badmsg", f"{self.base}/badmsg")
        fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(
            out["error"],
            'DeepSeek search failed: HTTP 400: {"error": {"message": 1}}',
        )
        self.assertEqual(len(Handler.requests), 1)

    def test_transient_statuses_are_retried(self):
        for code in (408, 500, 503):
            with self.subTest(code=code):
                Handler.requests.clear()
                mod = load_plugin(f"transient_{code}", f"{self.base}/s{code}")
                clock = fast_clock(mod)
                out = mod.DeepSeekWebSearchProvider().search("q")
                self.assertEqual(
                    out["error"],
                    f"DeepSeek search failed: HTTP {code}: status {code} (after 2 retries)",
                )
                self.assertEqual(len(Handler.requests), 3)
                self.assertEqual(clock["sleeps"], [1.0, 2.0])

    def test_non_200_carries_status_and_detail(self):
        mod = load_plugin("err_500", f"{self.base}/err")
        fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(out["error"], "DeepSeek search failed: HTTP 500: boom (after 2 retries)")
        self.assertEqual(len(Handler.requests), 3)

    def test_transport_error_is_not_retried(self):
        mod = load_plugin("err_conn", f"{self.base}/ok")
        sleeps = []
        mod._sleep = lambda seconds: sleeps.append(seconds)

        def request(*_a, **_k):
            raise mod.httpx.ConnectError("connection refused")

        mod._request = request
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertFalse(out["success"])
        self.assertIn("connection refused", out["error"])
        self.assertNotIn("(after ", out["error"])
        self.assertEqual(sleeps, [])

    def test_transport_error_after_a_retry_keeps_the_count(self):
        mod = load_plugin("err_conn_retry", f"{self.base}/ok")
        clock = fast_clock(mod)
        calls = {"n": 0}

        def request(*_a, **_k):
            calls["n"] += 1
            if calls["n"] == 1:
                return mod.httpx.Response(429, json=_RATE_LIMIT)
            raise mod.httpx.ConnectError("connection refused")

        mod._request = request
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertIn("connection refused", out["error"])
        self.assertIn("(after 1 retry)", out["error"])
        self.assertEqual(clock["sleeps"], [1.0])
        self.assertEqual(calls["n"], 2)

    def test_retry_after_replaces_a_shorter_wait(self):
        mod = load_plugin("ra_short", f"{self.base}/ra_short")
        clock = fast_clock(mod)
        mod._uniform = lambda _a, _b: 0.25
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertIn("(after 2 retries)", out["error"])
        self.assertEqual(clock["sleeps"], [0.5, 0.5])

    def test_retry_after_is_ignored_unless_it_is_a_short_delay(self):
        for name in ("ra_date", "ra_zero"):
            with self.subTest(name=name):
                Handler.requests.clear()
                mod = load_plugin(name, f"{self.base}/{name}")
                clock = fast_clock(mod)
                mod._uniform = lambda _a, _b: 0.25
                mod.DeepSeekWebSearchProvider().search("q")
                self.assertEqual(clock["sleeps"], [1.25, 2.25])

    def test_retry_after_equal_to_the_backoff_is_honoured(self):
        """An exact match must not fall through to backoff-plus-jitter."""
        mod = load_plugin("ra_equal", f"{self.base}/ra_equal")
        clock = fast_clock(mod)
        mod._uniform = lambda _a, _b: 0.25
        mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(clock["sleeps"], [1.0, 1.0])

    def test_retry_after_is_honoured_when_the_call_can_afford_it(self):
        """9s is longer than the backoff but still fits the 40s call budget."""
        Handler.requests.clear()
        mod = load_plugin("ra_afford", f"{self.base}/ra_long")
        clock = fast_clock(mod)
        mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(clock["sleeps"], [9.0])
        self.assertEqual(len(Handler.requests), 2)

    def test_an_unaffordable_retry_after_stops_the_retries(self):
        """Waiting less than the server asked would just earn another 429."""
        mod = load_plugin("ra_huge", f"{self.base}/ra_huge")
        clock = fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(clock["sleeps"], [])
        self.assertEqual(len(Handler.requests), 1)
        self.assertIn("HTTP 429", out["error"])
        self.assertNotIn("retry", out["error"])

    def test_retry_stops_when_the_budget_is_spent(self):
        """A 30s attempt leaves no room for another: the budget bounds the call."""
        mod = load_plugin("budget_slow", f"{self.base}/err")
        clock = fast_clock(mod, advance=30.0)
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(len(Handler.requests), 1)
        self.assertEqual(clock["sleeps"], [])
        self.assertIn("HTTP 500", out["error"])
        self.assertNotIn("retry", out["error"])

    def test_the_budget_covers_the_attempt_not_only_the_wait(self):
        """18s + 1s wait + a 30s attempt would be 49s, past the 40s budget."""
        mod = load_plugin("budget_mid", f"{self.base}/err")
        clock = fast_clock(mod, advance=18.0)
        mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(len(Handler.requests), 1)
        self.assertEqual(clock["sleeps"], [])

    def test_extract_batch_stops_at_the_shared_deadline(self):
        mod = load_plugin("batch_deadline", f"{self.base}/err")
        # The deadline is pinned so the skip is caused by it, not by the 40s
        # budget: two 30s attempts land inside 40s, a third would start past it.
        mod.__dict__.update(_EXTRACT_DEADLINE_S=40.0)  # dynamic module; untyped on purpose
        clock = fast_clock(mod, advance=30.0)
        urls = [
            "https://example.invalid/1",
            "https://example.invalid/2",
            "https://example.invalid/3",
        ]
        out = mod.DeepSeekWebSearchProvider().extract(urls)
        self.assertEqual([entry["url"] for entry in out], urls)
        self.assertEqual(out[0]["error"], "DeepSeek fetch failed: HTTP 500: boom")
        self.assertEqual(out[1]["error"], "DeepSeek fetch failed: HTTP 500: boom")
        self.assertEqual(
            out[2]["error"],
            "DeepSeek fetch failed: batch deadline reached",
        )
        self.assertNotIn("raw_content", out[2])
        self.assertEqual(len(Handler.requests), 2)
        self.assertEqual(clock["sleeps"], [])

    def test_pages_fetched_before_the_deadline_are_kept(self):
        mod = load_plugin("batch_keep", f"{self.base}/ok")
        # Two separate claims, so neither can hide the other:
        # 1. the shipped deadline is sane — inside Hermes' default 120s extract
        #    cap, and positive (a huge value silently disables the guard, while a
        #    negative one skips every URL);
        self.assertLess(mod._EXTRACT_DEADLINE_S, 120)
        self.assertGreater(mod._EXTRACT_DEADLINE_S, 0)
        # 2. once the deadline is reached the remaining URLs are skipped and the
        #    pages already fetched stay in the list. The deadline is pinned here
        #    and stepped with a fixed 30s, so tuning the constant cannot move the
        #    goalposts while a removed deadline still fails the request count.
        mod.__dict__.update(_EXTRACT_DEADLINE_S=85.0)  # dynamic module; untyped on purpose
        fast_clock(mod, advance=30.0)
        urls = [f"https://example.invalid/{i}" for i in range(4)]
        out = mod.DeepSeekWebSearchProvider().extract(urls)
        self.assertEqual([entry["url"] for entry in out], urls)
        for entry in out[:3]:
            self.assertNotIn("error", entry)
            self.assertRegex(entry["content"], r"^# Mock content")
            self.assertEqual(entry["raw_content"], entry["content"])
        self.assertEqual(out[3].get("error"), "DeepSeek fetch failed: batch deadline reached")
        self.assertEqual(len(Handler.requests), 3)

    def test_the_deadline_and_its_floor_fit_inside_hermes_cap(self):
        """deadline + the shortest attempt must stay under Hermes' 120s cap."""
        mod = load_plugin("deadline_cap", None)
        for deadline in (mod._EXTRACT_DEADLINE_S, mod._EXTRACT_DEADLINE_MAX_S):
            with self.subTest(deadline=deadline):
                self.assertLessEqual(deadline + mod._REQUEST_FLOOR_S, 120)

    def test_request_timeout_shrinks_towards_the_deadline(self):
        """An attempt gets only the batch time left, down to the 5s minimum."""
        mod = load_plugin("deadline_shrink", f"{self.base}/ok")
        mod.__dict__.update(_EXTRACT_DEADLINE_S=5.0)  # dynamic module; untyped on purpose
        mod._hermes_extract_timeout = lambda: None
        clock = fast_clock(mod)
        seen = []

        def request(url, payload, headers, timeout=None, deadline=None):
            seen.append(timeout)
            clock["now"] += 3.0
            return mod.httpx.Response(200, json={"title": "t", "content": "body"})

        mod._request = request
        urls = [f"https://example.invalid/{index}" for index in range(3)]
        out = mod.DeepSeekWebSearchProvider().extract(urls)
        self.assertEqual(seen, [5.0, 2.0])
        self.assertNotIn("error", out[0])
        self.assertNotIn("error", out[1])
        self.assertIn("batch deadline", out[2]["error"])

    def test_extract_deadline_setting_is_clamped(self):
        mod = load_plugin("deadline_setting", None)
        self.assertEqual(mod._extract_deadline(lambda _k: 500), mod._EXTRACT_DEADLINE_MAX_S)
        self.assertEqual(mod._extract_deadline(lambda _k: -5), mod._EXTRACT_DEADLINE_MIN_S)
        self.assertEqual(mod._extract_deadline(lambda _k: 42), 42.0)
        self.assertEqual(mod._extract_deadline(lambda _k: "soon"), mod._EXTRACT_DEADLINE_S)
        self.assertEqual(mod._extract_deadline(lambda _k: True), mod._EXTRACT_DEADLINE_S)
        self.assertEqual(mod._extract_deadline(None), mod._EXTRACT_DEADLINE_S)

    def test_fast_rate_limits_still_retry_inside_a_batch(self):
        mod = load_plugin("batch_429", f"{self.base}/r429")
        clock = fast_clock(mod)
        urls = [
            "https://example.invalid/1",
            "https://example.invalid/2",
            "https://example.invalid/3",
        ]
        out = mod.DeepSeekWebSearchProvider().extract(urls)
        self.assertEqual(len(out), 3)
        for entry in out:
            self.assertIn("(after 2 retries)", entry["error"])
            self.assertNotIn("batch deadline", entry["error"])
        self.assertEqual(len(Handler.requests), 9)
        self.assertEqual(clock["sleeps"], [1.0, 2.0, 1.0, 2.0, 1.0, 2.0])

    def test_retry_stops_before_a_sleep_would_cross_the_budget(self):
        mod = load_plugin("budget_edge", f"{self.base}/err")
        clock = fast_clock(mod, advance=39.5)
        with self.assertLogs(mod.__name__, level="WARNING") as captured:
            out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(out["error"], "DeepSeek search failed: HTTP 500: boom")
        self.assertEqual(len(Handler.requests), 1)
        self.assertEqual(clock["sleeps"], [])
        self.assertFalse(any("retry " in line for line in captured.output))

    def test_non_json_200_is_labelled(self):
        p = provider("err_html", f"{self.base}/html")
        out = p.search("q")
        self.assertFalse(out["success"])
        self.assertIn("non-JSON response", out["error"])
        self.assertNotIn("(after ", out["error"])

    def test_non_json_200_after_a_retry_keeps_the_count(self):
        mod = load_plugin("err_html_retry", f"{self.base}/html429")
        fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertFalse(out["success"])
        self.assertIn("non-JSON response", out["error"])
        self.assertTrue(out["error"].endswith("(after 1 retry)"))
        self.assertEqual(len(Handler.requests), 2)

    def test_none_limit_is_graceful(self):
        p = provider("err_none", f"{self.base}/ok")
        out = p.search("q", limit=None)
        self.assertFalse(out["success"])
        self.assertTrue(out["error"])


# ── upstream contract (docs: developer-guide/web-search-provider-plugin) ──────
class TestProviderContract(MockVendor):
    """Rules the Hermes docs state for every web-search provider plugin."""

    def test_is_available_makes_no_network_calls(self):
        """Docs: the availability gate "MUST NOT make network calls (runs on every
        `hermes tools` paint)". Proven by making any HTTP use blow up."""
        class Exploding:
            def post(self, *a, **k):
                raise AssertionError("is_available() must not touch the network")

            def get(self, *a, **k):
                raise AssertionError("is_available() must not touch the network")

        mod = load_plugin("contract_avail", f"{self.base}/ok")
        mod.httpx = Exploding()
        p = mod.DeepSeekWebSearchProvider()
        self.assertIs(p.is_available(), True)          # key present
        os.environ["DEEPSEEK_API_KEY"] = ""
        try:
            self.assertIs(p.is_available(), False)     # key absent, still no calls
        finally:
            os.environ["DEEPSEEK_API_KEY"] = DUMMY_KEY

    def test_search_envelope_matches_the_documented_shape(self):
        out = provider("contract_env", f"{self.base}/ok").search("q", limit=2)
        self.assertEqual(set(out), {"success", "data"})
        self.assertEqual(set(out["data"]), {"web"})
        expected = {"title", "url", "description", "position",
                    "rerank_score", "authority", "date", "site_name", "site_icon"}
        for hit in out["data"]["web"]:
            self.assertEqual(set(hit), expected)

    def test_extract_returns_a_bare_list_not_an_envelope(self):
        """Deliberate divergence, pinned so a future change is a conscious one: the
        docs show extract success as {"success": True, "data": [...]}, but the
        bundled providers (exa, firecrawl) return a bare list — and the dispatcher
        consumes ours that way end-to-end (verified live). Bundled parity wins."""
        out = provider("contract_ext", f"{self.base}/ok").extract(["https://example.invalid/x"])
        self.assertIsInstance(out, list)
        self.assertTrue(all(isinstance(e, dict) for e in out))
        self.assertTrue({"url", "title", "content", "raw_content"} <= set(out[0]))


# ── hardening: base URL, deadlines, key resolution, inputs, response text ─────
class TestBaseUrlGuardHardening(unittest.TestCase):
    ACCEPTED = [
        ("https://api.deepseek.com:443", DEFAULT_BASE),
        ("https://API.DEEPSEEK.COM", DEFAULT_BASE),
    ]
    REFUSED = [
        "https://api.deepseek.com/evil",
        "https://api.deepseek.com/v1",
        "https://api.deepseek.com:8443",
        "https://api.deepseek.com?x=1",
        "https://api.deepseek.com#frag",
        "https://api.deepseek.com:abc",
        "http://[",
        "http://[::1",
        "https://evilapi.deepseek.com",
        "https://user@api.deepseek.com",
        "http://127.0.0.1.evil.example",
        "http://0.0.0.0",
    ]

    def test_exact_origin_is_accepted_and_normalised(self):
        for i, (value, expected) in enumerate(self.ACCEPTED):
            with self.subTest(env=value):
                self.assertEqual(load_plugin(f"guard_h_ok_{i}", value)._BASE, expected)

    def test_path_port_query_fragment_and_malformed_are_refused(self):
        for i, value in enumerate(self.REFUSED):
            with self.subTest(env=value):
                self.assertEqual(load_plugin(f"guard_h_no_{i}", value)._BASE, DEFAULT_BASE)

    def test_malformed_override_warns_and_does_not_log_the_raw_value(self):
        with self.assertLogs("guard_h_log", level="WARNING") as captured:
            mod = load_plugin("guard_h_log", "https://user:secret@evil.example")
        self.assertEqual(mod._BASE, DEFAULT_BASE)
        output = "\n".join(captured.output)
        self.assertIn("ignoring DEEPSEEK_BASE_URL", output)
        self.assertNotIn("secret", output)
        self.assertNotIn("user:", output)

    def test_accepted_override_does_not_warn(self):
        with self.assertNoLogs("guard_h_clean", level="WARNING"):
            load_plugin("guard_h_clean", "https://api.deepseek.com")


class TestDeadlineHardening(unittest.TestCase):
    def _mod(self, name):
        mod = load_plugin(name, None)
        mod._hermes_extract_timeout = lambda: None
        return mod

    def test_nan_infinity_and_overflow_are_safe(self):
        mod = self._mod("deadline_safe")
        self.assertEqual(mod._extract_deadline(lambda _k: float("nan")), mod._EXTRACT_DEADLINE_S)
        self.assertEqual(mod._extract_deadline(lambda _k: float("inf")), mod._EXTRACT_DEADLINE_MAX_S)
        self.assertEqual(mod._extract_deadline(lambda _k: float("-inf")), mod._EXTRACT_DEADLINE_MIN_S)
        self.assertEqual(mod._extract_deadline(lambda _k: 10**400), mod._EXTRACT_DEADLINE_MAX_S)
        self.assertEqual(mod._extract_deadline(lambda _k: 42), 42.0)
        self.assertEqual(mod._extract_deadline(lambda _k: True), mod._EXTRACT_DEADLINE_S)

    def test_hermes_web_timeout_clamps_the_effective_deadline(self):
        mod = self._mod("deadline_web")
        mod._hermes_extract_timeout = lambda: 30.0
        self.assertEqual(mod._extract_deadline(lambda _k: 90), 28.5)
        self.assertEqual(mod._extract_deadline(None), 28.5)
        mod._hermes_extract_timeout = lambda: 120.0
        self.assertEqual(mod._extract_deadline(None), 110.0)
        # Hermes' cap wins even below the setting's 5s floor: Hermes abandons
        # the batch at its own timeout, so 3s must not become a 5s deadline.
        mod._hermes_extract_timeout = lambda: 3.0
        self.assertEqual(mod._extract_deadline(None), 1.5)

    def test_extract_deadline_accepts_a_numeric_string_setting(self):
        mod = self._mod("deadline_setting_str")
        self.assertEqual(mod._extract_deadline(lambda _k: "90"), 90.0)
        self.assertEqual(mod._extract_deadline(lambda _k: " 42 "), 42.0)
        self.assertEqual(mod._extract_deadline(lambda _k: "3"), mod._EXTRACT_DEADLINE_MIN_S)
        self.assertEqual(mod._extract_deadline(lambda _k: "soon"), mod._EXTRACT_DEADLINE_S)

    def test_hermes_web_timeout_coercion_matches_hermes(self):
        """Hermes uses float(value); mirror numeric strings, bools, 0/negative."""
        mod = load_plugin("deadline_web_coerce", None)
        saved = {name: sys.modules.get(name) for name in ("hermes_cli", "hermes_cli.config")}
        pkg = types.ModuleType("hermes_cli")
        pkg.__path__ = []  # type: ignore[attr-defined]
        config_mod = types.ModuleType("hermes_cli.config")
        holder = {"value": 120}
        config_mod.load_config_readonly = lambda: {"web": {"extract_timeout": holder["value"]}}
        sys.modules["hermes_cli"] = pkg
        sys.modules["hermes_cli.config"] = config_mod
        try:
            cases = [
                ("30", 30.0, 28.5),   # quoted/env-expanded config value
                (3, 3.0, 1.5),        # below the setting's 5s floor
                (0, None, 110.0),     # 0 disables Hermes' cap
                (-1, None, 110.0),
                (True, 1.0, 0.1),
                (None, 120.0, 110.0),
                ("abc", 120.0, 110.0),
                (10**400, 120.0, 110.0),
            ]
            for value, expected_timeout, expected_deadline in cases:
                with self.subTest(value=value):
                    holder["value"] = value
                    self.assertEqual(mod._hermes_extract_timeout(), expected_timeout)
                    self.assertEqual(mod._extract_deadline(None), expected_deadline)
        finally:
            for name, previous in saved.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous

    def test_a_nan_setting_still_uses_the_full_timeout(self):
        mod = self._mod("deadline_nan_timeout")
        p = mod.DeepSeekWebSearchProvider(lambda _k: float("nan"))
        seen = []

        def request(url, payload, headers, timeout=None, deadline=None):
            seen.append(timeout)
            return mod.httpx.Response(200, json={"title": "t", "content": "c"})

        mod._request = request
        out = p.extract(["https://example.invalid/x"])
        self.assertEqual(seen, [30.0])
        self.assertNotIn("error", out[0])


class TestKeyHardening(MockVendor):
    def test_a_raising_env_helper_is_graceful(self):
        mod = load_plugin("key_raise", f"{self.base}/ok")

        def boom(*_a, **_k):
            raise RuntimeError("no active profile scope")

        mod.get_provider_env = boom
        p = mod.DeepSeekWebSearchProvider()
        self.assertFalse(p.is_available())
        out = p.search("q")
        self.assertFalse(out["success"])
        self.assertIn("DEEPSEEK_API_KEY", out["error"])
        entries = p.extract(["https://example.invalid/x"])
        self.assertEqual(len(entries), 1)
        self.assertIn("DEEPSEEK_API_KEY", entries[0]["error"])

    def test_helper_values_win_over_the_environment(self):
        os.environ["DEEPSEEK_API_KEY"] = "env-key"
        os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)
        mod = load_plugin("key_helper", f"{self.base}/body_content")

        def helper(name, default=""):
            if name == "DEEPSEEK_API_KEY":
                return "helper-key"
            if name == "DEEPSEEK_SEARCH_NEED_CONTENT":
                return "on"
            return default

        mod.get_provider_env = helper
        out = mod.DeepSeekWebSearchProvider().search("q", limit=2)
        self.assertTrue(out["success"], out)
        self.assertEqual(Handler.requests[-1]["headers"].get("Authorization"), "Bearer helper-key")
        self.assertEqual(self.last_body(), {"query": "q", "count": 2, "need_content": True})

    def test_a_whitespace_padded_key_is_stripped(self):
        p = provider("key_ws", f"{self.base}/body_content", api_key=f"  {DUMMY_KEY}  ")
        p.search("q")
        self.assertEqual(Handler.requests[-1]["headers"].get("Authorization"), f"Bearer {DUMMY_KEY}")


class TestExtractInputHardening(MockVendor):
    def test_a_bare_string_is_one_url(self):
        p = provider("ex_str", f"{self.base}/ok")
        out = p.extract("https://example.invalid/x")
        self.assertEqual([entry["url"] for entry in out], ["https://example.invalid/x"])
        self.assertEqual(self.last_body(), {"url": "https://example.invalid/x"})

    def test_none_is_one_entry_not_a_raise(self):
        p = provider("ex_none", f"{self.base}/ok")
        out = p.extract(None)
        self.assertEqual(len(out), 1)
        self.assertIsNone(out[0]["url"])

    def test_a_scalar_is_one_entry(self):
        p = provider("ex_scalar", f"{self.base}/ok")
        out = p.extract(42)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["url"], 42)

    def test_a_tuple_and_unknown_kwargs_are_accepted(self):
        p = provider("ex_tuple", f"{self.base}/ok")
        urls = ("https://example.invalid/1", "https://example.invalid/2")
        out = p.extract(urls, format="markdown", include_raw=True)
        self.assertEqual([entry["url"] for entry in out], list(urls))

    def test_fetch_posts_the_exact_requested_url(self):
        p = provider("ex_exact", f"{self.base}/ok")
        url = "https://example.invalid/p?q=1#frag"
        out = p.extract([url])
        self.assertEqual(self.last_body(), {"url": url})
        self.assertEqual(out[0]["metadata"]["sourceURL"], url)

    def test_an_error_first_does_not_abort_later_urls(self):
        p = provider("ex_first", f"{self.base}/mixed")
        out = p.extract(["https://example.invalid/boom", "https://example.invalid/ok"])
        self.assertEqual(len(out), 2)
        self.assertIn("error", out[0])
        self.assertNotIn("error", out[1])
        self.assertTrue(out[1]["content"])
        self.assertEqual(out[1]["raw_content"], out[1]["content"])


class TestResponseHardening(MockVendor):
    def test_search_response_text_is_utf8_clean(self):
        out = provider("resp_sur", f"{self.base}/body_surrogate").search("q")
        self.assertTrue(out["success"], out)
        hit = out["data"]["web"][0]
        self.assertIn("\ufffd", hit["title"])
        self.assertIn("\ufffd", hit["description"])
        self.assertNotIn("\ud800", hit["title"])
        json.dumps(out, ensure_ascii=False).encode("utf-8")

    def test_extract_response_text_is_utf8_clean(self):
        out = provider("resp_ex_sur", f"{self.base}/fetch_surrogate").extract(
            ["https://example.invalid/x"])
        self.assertIn("\ufffd", out[0]["title"])
        self.assertIn("\ufffd", out[0]["raw_content"])
        self.assertNotIn("\ud800", out[0]["raw_content"])
        json.dumps(out, ensure_ascii=False).encode("utf-8")

    def test_a_gzip_encoded_response_is_decoded_exactly_once(self):
        """The live API sends Content-Encoding: gzip. The streaming path decodes
        the chunks, so the reconstructed response must not advertise the
        encoding again or httpx raises a zlib "incorrect header check"."""
        out = provider("resp_gzip", f"{self.base}/gzip").search("q")
        self.assertTrue(out["success"], out)
        self.assertEqual(out["data"]["web"][0]["title"], "Gzipped")

    def test_search_content_is_not_unescaped(self):
        os.environ["DEEPSEEK_SEARCH_NEED_CONTENT"] = "1"
        try:
            out = provider("resp_esc", f"{self.base}/body_escaped").search("q")
        finally:
            os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)
        self.assertEqual(out["data"]["web"][0]["content"], "\\d+ digits, C:\\path")

    def test_missing_fields_map_to_empty_strings(self):
        out = provider("resp_empty", f"{self.base}/shape_empty").search("q")
        hit = out["data"]["web"][0]
        self.assertEqual((hit["title"], hit["url"], hit["description"]), ("", "", ""))
        for key in ("rerank_score", "authority", "date", "site_name", "site_icon"):
            self.assertIsNone(hit[key])
        self.assertEqual(hit["position"], 1)

    def test_a_json_null_body_is_a_clear_error(self):
        out = provider("resp_null", f"{self.base}/shape_nullbody").search("q")
        self.assertFalse(out["success"])
        self.assertIn("unexpected response shape", out["error"])


class TestRegisterWiring(MockVendor):
    class Ctx:
        def __init__(self):
            self.settings = {"need_content": False}
            self.reads = []
            self.provider = None

        def get_config(self, key, default=None):
            self.reads.append((key, default))
            return self.settings.get(key, default)

        def register_web_search_provider(self, provider):
            self.provider = provider

    def test_register_hands_the_provider_a_per_call_reader(self):
        mod = load_plugin("reg_ok", f"{self.base}/body_content")
        ctx = self.Ctx()
        mod.register(ctx)
        self.assertEqual(ctx.provider.name, "deepseek")
        ctx.provider.search("first", limit=2)
        self.assertNotIn("need_content", self.last_body())
        ctx.settings["need_content"] = True
        ctx.provider.search("second", limit=2)
        self.assertEqual(self.last_body(), {"query": "second", "count": 2, "need_content": True})
        self.assertTrue(any(key == "need_content" and default is None for key, default in ctx.reads))

    def test_register_without_get_config_falls_back_to_the_environment(self):
        os.environ["DEEPSEEK_SEARCH_NEED_CONTENT"] = "1"
        try:
            mod = load_plugin("reg_none", f"{self.base}/body_content")

            class Ctx:
                def __init__(self):
                    self.provider = None

                def register_web_search_provider(self, provider):
                    self.provider = provider

            ctx = Ctx()
            mod.register(ctx)
            ctx.provider.search("q")
            self.assertEqual(self.last_body(), {"query": "q", "count": 5, "need_content": True})
        finally:
            os.environ.pop("DEEPSEEK_SEARCH_NEED_CONTENT", None)

    def test_register_ignores_a_non_callable_get_config(self):
        mod = load_plugin("reg_bad", f"{self.base}/body_content")

        class Ctx:
            get_config = "not callable"

            def __init__(self):
                self.provider = None

            def register_web_search_provider(self, provider):
                self.provider = provider

        ctx = Ctx()
        mod.register(ctx)
        self.assertIsNotNone(ctx.provider)

    def test_identity_and_setup_schema(self):
        p = provider("reg_schema", f"{self.base}/ok")
        schema = p.get_setup_schema()
        self.assertEqual(set(schema), {"name", "badge", "tag", "env_vars"})
        self.assertEqual(schema["name"], "DeepSeek")
        self.assertEqual(schema["env_vars"][0]["key"], "DEEPSEEK_API_KEY")
        self.assertEqual(p.name, "deepseek")
        self.assertEqual(p.display_name, "DeepSeek")
        self.assertTrue(p.supports_search())
        self.assertTrue(p.supports_extract())


class TestRetryAndLimits(unittest.TestCase):
    def test_retry_after_parsing_table(self):
        mod = load_plugin("lim_ra", None)
        cases = {
            None: None,
            "": None,
            "0": None,
            "-5": None,
            "nan": None,
            "inf": None,
            "1e309": None,
            "Wed, 21 Oct 2015 07:28:00 GMT": None,
            " 9 ": 9.0,
            "0.5": 0.5,
            "1e308": 1e308,
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(mod._retry_after_seconds(raw), expected)

    def test_retryable_status_table(self):
        mod = load_plugin("lim_status", None)
        for code in (408, 429, 500, 501, 502, 503, 504, 599):
            with self.subTest(code=code):
                self.assertTrue(mod._is_retryable(code))
        for code in (400, 401, 402, 403, 404, 409, 418, 600):
            with self.subTest(code=code):
                self.assertFalse(mod._is_retryable(code))

    def test_documented_constants_are_pinned(self):
        mod = load_plugin("lim_const", None)
        self.assertEqual(mod._TIMEOUT, 30.0)
        self.assertEqual(mod._RETRY_BUDGET_S, 40.0)
        self.assertEqual(mod._EXTRACT_DEADLINE_S, 110.0)
        self.assertEqual(mod._EXTRACT_DEADLINE_MIN_S, 5.0)
        self.assertEqual(mod._EXTRACT_DEADLINE_MAX_S, 115.0)
        self.assertEqual(mod._REQUEST_FLOOR_S, 0.5)
        self.assertEqual(mod._RETRY_BACKOFF_S, (1.0, 2.0))
        self.assertEqual(mod._RETRY_JITTER_S, 0.25)

    def test_search_uses_the_full_timeout(self):
        mod = load_plugin("lim_search_timeout", "http://127.0.0.1:9")
        seen = []

        def request(url, payload, headers, timeout=None, deadline=None):
            seen.append((timeout, deadline))
            return mod.httpx.Response(200, json={"results": []})

        mod._request = request
        mod.DeepSeekWebSearchProvider().search("q")
        self.assertEqual(seen[0][0], 30.0)
        self.assertIsNotNone(seen[0][1])

    def test_extract_timeout_is_capped_at_30_and_floored_at_0_5(self):
        mod = load_plugin("lim_extract_timeout", "http://127.0.0.1:9")
        mod._hermes_extract_timeout = lambda: None
        mod.__dict__.update(_EXTRACT_DEADLINE_S=5.0)  # dynamic module; untyped on purpose
        clock = fast_clock(mod)
        seen = []

        def request(url, payload, headers, timeout=None, deadline=None):
            seen.append(timeout)
            clock["now"] += 4.8
            return mod.httpx.Response(200, json={"title": "t", "content": "c"})

        mod._request = request
        mod.DeepSeekWebSearchProvider().extract(
            ["https://example.invalid/1", "https://example.invalid/2", "https://example.invalid/3"])
        self.assertEqual(seen, [5.0, 0.5])


class TestExtractDetails(MockVendor):
    def test_success_entry_has_exactly_the_documented_keys(self):
        out = provider("det_ok", f"{self.base}/ok").extract(["https://example.invalid/x"])
        self.assertEqual(set(out[0]), {"url", "title", "content", "raw_content", "metadata"})
        self.assertEqual(out[0]["metadata"],
                         {"sourceURL": "https://example.invalid/x", "title": "Mock Page"})
        self.assertEqual(out[0]["raw_content"], out[0]["content"])

    def test_error_entry_has_exactly_the_documented_keys(self):
        mod = load_plugin("det_err", f"{self.base}/err")
        fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().extract(["https://example.invalid/x"])
        self.assertEqual(set(out[0]), {"url", "title", "content", "error"})
        self.assertEqual(out[0]["error"],
                         "DeepSeek fetch failed: HTTP 500: boom (after 2 retries)")

    def test_extract_deadline_is_reread_per_call(self):
        mod = load_plugin("det_reread", f"{self.base}/ok")
        reads = []

        def reader(key):
            reads.append(key)
            return None

        for _ in range(2):
            mod.DeepSeekWebSearchProvider(reader).extract(["https://example.invalid/x"])
        self.assertEqual(reads.count("extract_deadline"), 2)

    def test_extract_survives_a_raising_settings_reader(self):
        mod = load_plugin("det_raise", f"{self.base}/ok")

        def boom(_key):
            raise RuntimeError("config unavailable")

        out = mod.DeepSeekWebSearchProvider(boom).extract(["https://example.invalid/x"])
        self.assertNotIn("error", out[0])
        self.assertTrue(out[0]["content"])

    def test_extract_failure_log_does_not_leak_the_key(self):
        mod = load_plugin("det_log", f"{self.base}/err")
        fast_clock(mod)
        with self.assertLogs(mod.__name__, level="WARNING") as captured:
            mod.DeepSeekWebSearchProvider().extract(["https://example.invalid/x"])
        self.assertNotIn(DUMMY_KEY, "\n".join(captured.output))

    def test_extract_stops_before_a_retry_crosses_the_deadline(self):
        mod = load_plugin("det_deadline", f"{self.base}/r429")
        mod._hermes_extract_timeout = lambda: None
        mod.__dict__.update(_EXTRACT_DEADLINE_S=3.0, _EXTRACT_DEADLINE_MIN_S=3.0)
        clock = fast_clock(mod)
        out = mod.DeepSeekWebSearchProvider().extract(["https://example.invalid/x"])
        self.assertIn("HTTP 429", out[0]["error"])
        self.assertIn("(after 1 retry)", out[0]["error"])
        self.assertNotIn("batch deadline", out[0]["error"])
        self.assertEqual(clock["sleeps"], [1.0])


class TestLocalizationHardening(MockVendor):
    def test_ipv6_is_sent(self):
        mod = load_plugin("loc6", f"{self.base}/body_content")
        p = mod.DeepSeekWebSearchProvider(
            lambda key: "2001:db8::1" if key == "localization" else None)
        p.search("q", limit=2)
        self.assertEqual(self.last_body()["localization"], "2001:db8::1")

    def test_padding_is_stripped(self):
        mod = load_plugin("locpad", f"{self.base}/body_content")
        p = mod.DeepSeekWebSearchProvider(
            lambda key: " 203.0.113.7 " if key == "localization" else None)
        p.search("q", limit=2)
        self.assertEqual(self.last_body()["localization"], "203.0.113.7")

    def test_junk_warns_and_is_not_sent(self):
        mod = load_plugin("locwarn", f"{self.base}/body_content")
        with self.assertLogs(mod.__name__, level="WARNING") as captured:
            p = mod.DeepSeekWebSearchProvider(
                lambda key: "not-an-ip" if key == "localization" else None)
            p.search("q", limit=2)
        self.assertIn("not an IP", "\n".join(captured.output))
        self.assertNotIn("localization", self.last_body())


class TestWallClock(MockVendor):
    """The deadline must be wall-clock, not just httpx's per-read timer."""

    def test_request_aborts_a_trickling_body(self):
        mod = load_plugin("wc_request", f"{self.base}/trickle")
        started = time.monotonic()
        with self.assertRaises(mod.httpx.ReadTimeout):
            mod._request(f"{self.base}/trickle", {}, {}, timeout=0.25,
                         deadline=mod._monotonic() + 0.25)
        self.assertLess(time.monotonic() - started, 2.0)

    def test_search_aborts_a_trickling_body(self):
        mod = load_plugin("wc_search", f"{self.base}/trickle")
        mod.__dict__.update(_TIMEOUT=0.25)  # dynamic module; untyped on purpose
        started = time.monotonic()
        out = mod.DeepSeekWebSearchProvider().search("q")
        self.assertFalse(out["success"], out)
        self.assertIn("deadline", out["error"])
        self.assertLess(time.monotonic() - started, 2.0)

    def test_extract_aborts_a_trickling_body(self):
        mod = load_plugin("wc_extract", f"{self.base}/trickle")
        mod._hermes_extract_timeout = lambda: None
        mod.__dict__.update(_EXTRACT_DEADLINE_S=0.25, _EXTRACT_DEADLINE_MIN_S=0.25)
        started = time.monotonic()
        out = mod.DeepSeekWebSearchProvider().extract(["https://example.invalid/x"])
        self.assertIn("error", out[0])
        self.assertLess(time.monotonic() - started, 2.5)


class TestManifestDeclarations(unittest.TestCase):
    def test_plugin_yaml_declares_requires_hermes(self):
        manifest = Path(PLUGIN).with_name("plugin.yaml")
        if not manifest.is_file():
            self.skipTest("plugin.yaml is not next to this plugin copy")
        text = manifest.read_text(encoding="utf-8")
        self.assertIn('requires_hermes: ">=0.22.0"', text)

    def test_plugin_yaml_declares_web_extract_timeout(self):
        """The plugin reads web.extract_timeout; config_keys is what makes Hermes'
        config get/set recognize that core key while the plugin is active."""
        manifest = Path(PLUGIN).with_name("plugin.yaml")
        if not manifest.is_file():
            self.skipTest("plugin.yaml is not next to this plugin copy")
        text = manifest.read_text(encoding="utf-8")
        self.assertIn("config_keys:", text)
        self.assertIn("- web.extract_timeout", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
