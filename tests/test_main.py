# Copyright (c) 2026 phine-apps
# This software is released under the MIT License.
# http://opensource.org/licenses/mit-license.php

"""Unit tests for main.py.

Covers pure/testable functions:
  - extract_previous_items()
  - RSSGenerationError
  - create_http_session()
  - URL replacement logic (via _restore_urls helper extracted inline)
"""

import json
import re
import xml.etree.ElementTree as ET
import xml.sax.saxutils
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import pytest
import requests
from google.genai.errors import APIError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from main import (
    RSSGenerationError,
    _compute_title_similarity,
    _sanitize_xml_ampersands,
    _search_one_query,
    annotate_text_with_supports,
    build_dedup_sets,
    create_http_session,
    ensure_xml_namespaces,
    execute_with_retry,
    extract_cves,
    extract_english_word,
    extract_github_repo,
    extract_og_image,
    extract_previous_items,
    fetch_extra_rss_feeds,
    fetch_jma_weather_forecast,
    filter_duplicate_rss_items,
    generate_rss_content,
    get_previous_feed_state,
    get_previous_rss_content,
    inject_channel_metadata,
    inspect_source_url,
    is_generic_hub_url,
    is_mutable_feed_like_url,
    is_safe_url,
    main,
    merge_rss_items,
    normalize_url,
    parse_history_json,
    plan_search_queries,
    prune_history,
    resolve_grounding_redirect_url,
    sanitize_rss_pubdates,
    update_gist,
    update_history_from_rss,
    validate_rss_item_links,
)

# ---------------------------------------------------------------------------
# Shared fixtures / sample data
# ---------------------------------------------------------------------------

RSS_WITH_ITEMS = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <item>
      <title>[AI] Some AI news</title>
      <link>https://example.com/ai-news</link>
    </item>
    <item>
      <title>[Tech] Python update</title>
      <link>https://example.com/python</link>
    </item>
  </channel>
</rss>
"""

RSS_NO_ITEMS = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Empty Feed</title>
  </channel>
</rss>
"""

MALFORMED_XML = "<<this is not valid XML>>"


# ---------------------------------------------------------------------------
# extract_previous_items()
# ---------------------------------------------------------------------------


class TestExtractPreviousItems:
    def test_returns_items_from_valid_rss(self):
        items = extract_previous_items(RSS_WITH_ITEMS)
        assert len(items) == 2
        assert items[0] == {
            "title": "[AI] Some AI news",
            "link": "https://example.com/ai-news",
        }
        assert items[1] == {
            "title": "[Tech] Python update",
            "link": "https://example.com/python",
        }

    def test_returns_empty_list_for_rss_without_items(self):
        assert extract_previous_items(RSS_NO_ITEMS) == []

    def test_returns_empty_list_for_empty_string(self):
        assert extract_previous_items("") == []

    def test_returns_empty_list_for_malformed_xml(self):
        # Should not raise; logs a warning and returns []
        assert extract_previous_items(MALFORMED_XML) == []

    def test_item_without_link_is_skipped(self):
        rss = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <item><title>No link</title></item>
    <item><title>Has link</title><link>https://example.com</link></item>
  </channel>
</rss>
"""
        items = extract_previous_items(rss)
        assert len(items) == 1
        assert items[0]["title"] == "Has link"

    def test_item_without_title_is_skipped(self):
        rss = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <item><link>https://example.com/no-title</link></item>
    <item><title>Has title</title><link>https://example.com/with-title</link></item>
  </channel>
</rss>
"""
        items = extract_previous_items(rss)
        assert len(items) == 1
        assert items[0]["link"] == "https://example.com/with-title"

    def test_empty_title_element_defaults_to_empty_string(self):
        rss = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <item>
      <title/>
      <link>https://example.com</link>
    </item>
  </channel>
</rss>
"""
        items = extract_previous_items(rss)
        assert items == [{"title": "", "link": "https://example.com"}]

    def test_nested_items_all_found(self):
        # Items inside deeply nested channels should still be found via .//item
        rss = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <channel>
      <item><title>Nested</title><link>https://example.com/nested</link></item>
    </channel>
  </channel>
</rss>
"""
        items = extract_previous_items(rss)
        assert len(items) == 1
        assert items[0]["title"] == "Nested"


# ---------------------------------------------------------------------------
# RSSGenerationError
# ---------------------------------------------------------------------------


class TestRSSGenerationError:
    def test_is_exception_subclass(self):
        assert issubclass(RSSGenerationError, Exception)

    def test_can_be_raised_and_caught_as_exception(self):
        with pytest.raises(Exception):
            raise RSSGenerationError("any message")

    def test_can_be_caught_by_specific_type(self):
        with pytest.raises(RSSGenerationError, match="test error"):
            raise RSSGenerationError("test error")

    def test_message_is_preserved(self):
        err = RSSGenerationError("something went wrong")
        assert str(err) == "something went wrong"

    def test_does_not_catch_unrelated_exceptions(self):
        # RSSGenerationError should NOT catch generic ValueError
        with pytest.raises(ValueError):
            try:
                raise ValueError("not an RSS error")
            except RSSGenerationError:
                pass  # should not reach here


# ---------------------------------------------------------------------------
# create_http_session()
# ---------------------------------------------------------------------------


class TestCreateHttpSession:
    def test_returns_session_instance(self):
        session = create_http_session()
        assert isinstance(session, requests.Session)

    def test_https_adapter_is_mounted(self):
        session = create_http_session()
        # The session should have an adapter for https://
        adapter = session.get_adapter("https://example.com")
        assert isinstance(adapter, HTTPAdapter)

    def test_retry_is_configured_on_adapter(self):
        session = create_http_session()
        adapter = session.get_adapter("https://example.com")
        assert isinstance(adapter, HTTPAdapter)
        assert isinstance(adapter.max_retries, Retry)
        assert adapter.max_retries.total == 3

    def test_http_adapter_is_mounted_with_retry(self):
        session = create_http_session()
        adapter = session.get_adapter("http://example.com")
        assert isinstance(adapter, HTTPAdapter)
        assert isinstance(adapter.max_retries, Retry)
        assert adapter.max_retries.total == 3

    def test_caps_retry_after_max_by_default(self):
        session = create_http_session()
        adapter = session.get_adapter("https://example.com")
        assert isinstance(adapter, HTTPAdapter)
        assert isinstance(adapter.max_retries, Retry)
        assert adapter.max_retries.retry_after_max == 10

    def test_can_disable_retry_after_and_customize_retries(self):
        session = create_http_session(total_retries=1, respect_retry_after_header=False)
        adapter = session.get_adapter("https://example.com")
        assert isinstance(adapter, HTTPAdapter)
        assert isinstance(adapter.max_retries, Retry)
        assert adapter.max_retries.total == 1
        assert adapter.max_retries.respect_retry_after_header is False


# ---------------------------------------------------------------------------
# resolve_grounding_redirect_url()
# ---------------------------------------------------------------------------


class TestResolveGroundingRedirectUrl:
    def test_returns_non_redirect_url_unchanged(self, monkeypatch):
        def fail_session(*args, **kwargs):
            raise AssertionError("Should not create HTTP session for non-redirect URL")

        monkeypatch.setattr("main.create_http_session", fail_session)
        url = "https://example.com/article"
        assert resolve_grounding_redirect_url(url) == url

    def test_resolves_head_redirect_without_following_target_site(self, monkeypatch):
        calls: list[tuple[str, str, bool]] = []
        closed_flags: list[str] = []

        class MockResp:
            status_code = 302
            headers = {"Location": "https://www.reuters.com/world/story"}

            def close(self):
                closed_flags.append("resp")

        class MockSession:
            def head(self, url, allow_redirects=False, timeout=5):
                calls.append(("HEAD", url, allow_redirects))
                return MockResp()

            def get(self, *args, **kwargs):
                raise AssertionError("GET fallback should not run when HEAD redirects")

            def close(self):
                closed_flags.append("session")

        monkeypatch.setattr("main.create_http_session", lambda **kwargs: MockSession())

        src = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/ABC"
        resolved = resolve_grounding_redirect_url(src)
        assert resolved == "https://www.reuters.com/world/story"
        assert calls == [("HEAD", src, False)]
        assert closed_flags == ["resp", "session"]

    def test_falls_back_to_get_when_head_does_not_redirect(self, monkeypatch):
        calls: list[tuple[str, str, bool]] = []

        class HeadResp:
            status_code = 405
            headers: dict[str, str] = {}

            def close(self):
                pass

        class GetResp:
            status_code = 302
            headers = {"Location": "https://example.com/final-article"}

            def close(self):
                pass

        class MockSession:
            def head(self, url, allow_redirects=False, timeout=5):
                calls.append(("HEAD", url, allow_redirects))
                return HeadResp()

            def get(self, url, allow_redirects=False, timeout=5, stream=True):
                calls.append(("GET", url, allow_redirects))
                return GetResp()

            def close(self):
                pass

        monkeypatch.setattr("main.create_http_session", lambda **kwargs: MockSession())

        src = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/XYZ"
        assert (
            resolve_grounding_redirect_url(src) == "https://example.com/final-article"
        )
        assert calls == [("HEAD", src, False), ("GET", src, False)]

    def test_follows_chained_grounding_redirects_and_stops_at_external(
        self, monkeypatch
    ):
        hop1 = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/HOP1"
        hop2 = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/HOP2"
        final = "https://example.org/news/1"
        visited: list[str] = []

        class MockResp:
            def __init__(self, location: str):
                self.status_code = 302
                self.headers = {"Location": location}

            def close(self):
                pass

        class MockSession:
            def head(self, url, allow_redirects=False, timeout=5):
                visited.append(url)
                if url == hop1:
                    return MockResp(hop2)
                if url == hop2:
                    return MockResp(final)
                raise AssertionError(f"Unexpected request to external target: {url}")

            def close(self):
                pass

        monkeypatch.setattr("main.create_http_session", lambda **kwargs: MockSession())

        assert resolve_grounding_redirect_url(hop1) == final
        assert visited == [hop1, hop2]

    def test_rejects_unsafe_redirect_target(self, monkeypatch):
        class MockResp:
            status_code = 302
            headers = {"Location": "http://127.0.0.1:8080/internal"}

            def close(self):
                pass

        class MockSession:
            def head(self, url, allow_redirects=False, timeout=5):
                return MockResp()

            def close(self):
                pass

        monkeypatch.setattr("main.create_http_session", lambda **kwargs: MockSession())

        src = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/SSRF"
        assert resolve_grounding_redirect_url(src) == src

    def test_returns_original_url_on_request_exception(self, monkeypatch):
        closed_flags: list[str] = []

        class MockSession:
            def head(self, url, allow_redirects=False, timeout=5):
                raise requests.exceptions.Timeout("timed out")

            def close(self):
                closed_flags.append("session")

        monkeypatch.setattr("main.create_http_session", lambda **kwargs: MockSession())

        src = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/ERR"
        assert resolve_grounding_redirect_url(src) == src
        assert closed_flags == ["session"]


# ---------------------------------------------------------------------------
# URL replacement logic (inline, mirrors what generate_rss_content does)
# ---------------------------------------------------------------------------


class TestUrlRestoration:
    """Tests for the ID→URL replacement logic used in generate_rss_content."""

    @staticmethod
    def _restore(content: str, url_map: dict[str, str]) -> str:
        """Mirrors the restoration logic in generate_rss_content."""
        for source_id in sorted(url_map.keys(), key=len, reverse=True):
            escaped_url = xml.sax.saxutils.escape(
                url_map[source_id], entities={'"': "&quot;"}
            )
            content = content.replace(source_id, escaped_url)
        content = re.sub(
            r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)",
            "&amp;",
            content,
        )
        return content

    def test_single_id_replaced(self):
        content = "<link>REF_ID_1</link>"
        url_map = {"REF_ID_1": "https://example.com/a"}
        result = self._restore(content, url_map)
        assert result == "<link>https://example.com/a</link>"

    def test_longer_id_replaced_before_shorter_to_avoid_partial_match(self):
        # REF_ID_10 must not be partially matched by REF_ID_1
        content = "<link>REF_ID_10</link><guid>REF_ID_1</guid>"
        url_map = {
            "REF_ID_1": "https://example.com/one",
            "REF_ID_10": "https://example.com/ten",
        }
        result = self._restore(content, url_map)
        assert "https://example.com/ten" in result
        assert "https://example.com/one" in result
        # REF_ID_10 must NOT become "https://example.com/one0"
        assert "https://example.com/one0" not in result

    def test_multiple_ids_all_replaced(self):
        content = "REF_ID_1 REF_ID_2 REF_ID_3"
        url_map = {
            "REF_ID_1": "https://a.com",
            "REF_ID_2": "https://b.com",
            "REF_ID_3": "https://c.com",
        }
        result = self._restore(content, url_map)
        assert result == "https://a.com https://b.com https://c.com"

    def test_unknown_ids_left_unchanged(self):
        content = "<link>REF_ID_99</link>"
        url_map = {"REF_ID_1": "https://example.com"}
        result = self._restore(content, url_map)
        assert "REF_ID_99" in result

    def test_url_with_ampersand_is_escaped_and_parses_valid_xml(self):
        content = '<rss version="2.0"><channel><item><link>REF_ID_1</link></item></channel></rss>'
        url_map = {"REF_ID_1": "https://example.com/search?q=test&page=2"}
        result = self._restore(content, url_map)
        assert "https://example.com/search?q=test&amp;page=2" in result
        root = ET.fromstring(result)
        link = root.find(".//item/link")
        assert link is not None
        assert link.text == "https://example.com/search?q=test&page=2"

    def test_stray_ampersand_in_title_is_sanitized(self):
        content = '<rss version="2.0"><channel><item><title>Tom & Jerry</title><link>REF_ID_1</link></item></channel></rss>'
        url_map = {"REF_ID_1": "https://example.com"}
        result = self._restore(content, url_map)
        root = ET.fromstring(result)
        title = root.find(".//item/title")
        assert title is not None
        assert title.text == "Tom & Jerry"


# ---------------------------------------------------------------------------
# execute_with_retry()
# ---------------------------------------------------------------------------


class TestExecuteWithRetry:
    def test_succeeds_immediately(self):
        call_count = 0

        def dummy_func(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        res = execute_with_retry(dummy_func, 5)
        assert res == 10
        assert call_count == 1

    def test_retries_on_429_api_error_and_succeeds(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr("time.sleep", sleeps.append)

        call_count = 0

        def dummy_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                err = APIError(429, {"error": "RESOURCE_EXHAUSTED"})
                raise err
            return "success"

        res = execute_with_retry(
            dummy_func, max_retries=3, initial_backoff=0.01, backoff_factor=1.0
        )
        assert res == "success"
        assert call_count == 3
        assert len(sleeps) == 2

    def test_retries_on_string_matching_rate_limit_and_succeeds(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr("time.sleep", sleeps.append)

        call_count = 0

        def dummy_func():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("API returned 429 Resource Exhausted")
            return "success"

        res = execute_with_retry(
            dummy_func, max_retries=2, initial_backoff=0.01, backoff_factor=1.0
        )
        assert res == "success"
        assert call_count == 2
        assert len(sleeps) == 1

    def test_raises_unrelated_errors_immediately(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr("time.sleep", sleeps.append)

        call_count = 0

        def dummy_func():
            nonlocal call_count
            call_count += 1
            raise ValueError("Something else went wrong")

        with pytest.raises(ValueError, match="Something else went wrong"):
            execute_with_retry(
                dummy_func, max_retries=3, initial_backoff=0.01, backoff_factor=1.0
            )
        assert call_count == 1
        assert len(sleeps) == 0

    def test_raises_after_max_retries(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr("time.sleep", sleeps.append)

        call_count = 0

        def dummy_func():
            nonlocal call_count
            call_count += 1
            raise ValueError("429 resource exhausted error")

        with pytest.raises(ValueError, match="429 resource exhausted error"):
            execute_with_retry(
                dummy_func, max_retries=3, initial_backoff=0.01, backoff_factor=1.0
            )
        assert call_count == 3
        assert len(sleeps) == 2

    def test_retries_on_503_api_error_and_succeeds(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr("time.sleep", sleeps.append)

        call_count = 0

        def dummy_func():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                err = APIError(
                    503,
                    {
                        "error": {
                            "code": 503,
                            "message": "This model is currently experiencing high demand. Spikes in demand are usually temporary. Please try again later.",
                            "status": "UNAVAILABLE",
                        }
                    },
                )
                raise err
            return "success"

        res = execute_with_retry(
            dummy_func, max_retries=3, initial_backoff=0.01, backoff_factor=1.0
        )
        assert res == "success"
        assert call_count == 3
        assert len(sleeps) == 2

    def test_retries_on_string_matching_503_unavailable_and_succeeds(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr("time.sleep", sleeps.append)

        call_count = 0

        def dummy_func():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError(
                    "503 UNAVAILABLE - model currently experiencing high demand"
                )
            return "success"

        res = execute_with_retry(
            dummy_func, max_retries=2, initial_backoff=0.01, backoff_factor=1.0
        )
        assert res == "success"
        assert call_count == 2
        assert len(sleeps) == 1


# ---------------------------------------------------------------------------
# plan_search_queries()
# ---------------------------------------------------------------------------


class TestPlanSearchQueries:
    def test_plan_search_queries_success(self):
        class MockResponse:
            def __init__(self, text):
                self.text = text

        class MockModels:
            def generate_content(self, model, contents, config=None):
                return MockResponse('["query1", "query2"]')

        class MockClient:
            models = MockModels()

        client: Any = MockClient()
        queries = plan_search_queries(client, "test instruction", "gemini-model")
        assert queries == ["query1", "query2"]

    def test_plan_search_queries_handles_conversational_preamble(self):
        class MockResponse:
            def __init__(self, text):
                self.text = text

        class MockModels:
            def generate_content(self, model, contents, config=None):
                return MockResponse(
                    'Here are the queries:\n["query1", "query2"]\nHope this helps!'
                )

        class MockClient:
            models = MockModels()

        client: Any = MockClient()
        queries = plan_search_queries(client, "test instruction", "gemini-model")
        assert queries == ["query1", "query2"]

    def test_plan_search_queries_failure_returns_empty(self):
        class MockModels:
            def generate_content(self, model, contents, config=None):
                raise ValueError("API error")

        class MockClient:
            models = MockModels()

        client: Any = MockClient()
        queries = plan_search_queries(client, "test instruction", "gemini-model")
        assert queries == []


# ---------------------------------------------------------------------------
# _search_one_query()
# ---------------------------------------------------------------------------


class TestAnnotateTextWithSupports:
    def test_empty_or_none_inputs_return_original_text(self):
        assert annotate_text_with_supports("", None, 0) == ""
        assert annotate_text_with_supports("hello", None, 1) == "hello"
        assert annotate_text_with_supports("hello", [], 1) == "hello"
        assert annotate_text_with_supports("hello", [Any], 0) == "hello"

    def test_valid_supports_annotated_in_order(self):
        class MockSeg:
            def __init__(self, s, e, t):
                self.start_index = s
                self.end_index = e
                self.text = t

        class MockSup:
            def __init__(self, seg, idxs):
                self.segment = seg
                self.grounding_chunk_indices = idxs

        text = "Story A happened. Story B happened."
        supports = [
            MockSup(MockSeg(0, 17, "Story A happened."), [0]),
            MockSup(MockSeg(18, 35, "Story B happened."), [1]),
        ]
        result = annotate_text_with_supports(text, supports, 2)
        assert result == "Story A happened. [CHUNK_0] Story B happened. [CHUNK_1]"

    def test_japanese_unicode_offsets(self):
        class MockSeg:
            def __init__(self, s, e, t):
                self.start_index = s
                self.end_index = e
                self.text = t

        class MockSup:
            def __init__(self, seg, idxs):
                self.segment = seg
                self.grounding_chunk_indices = idxs

        text = "OpenAIが発表。Googleが公開。"
        supports = [
            MockSup(MockSeg(0, 8, "OpenAIが発表。"), [0]),
            MockSup(MockSeg(8, 18, "Googleが公開。"), [1]),
        ]
        result = annotate_text_with_supports(text, supports, 2)
        assert result == "OpenAIが発表。 [CHUNK_0]Googleが公開。 [CHUNK_1]"

    def test_repeated_japanese_phrases_annotated_separately(self):
        class MockSeg:
            def __init__(self, s, e, t):
                self.start_index = s
                self.end_index = e
                self.text = t

        class MockSup:
            def __init__(self, seg, idxs):
                self.segment = seg
                self.grounding_chunk_indices = idxs

        text = "AIが進化。さらにAIが進化。"
        # Even with approximate offsets, repeated segments should match sequentially
        supports = [
            MockSup(MockSeg(0, 1, "AIが進化。"), [0]),
            MockSup(MockSeg(2, 3, "AIが進化。"), [1]),
        ]
        result = annotate_text_with_supports(text, supports, 2)
        assert result == "AIが進化。 [CHUNK_0]さらにAIが進化。 [CHUNK_1]"

    def test_japanese_utf8_byte_offsets_without_seg_text(self):
        class MockSeg:
            def __init__(self, s, e, t):
                self.start_index = s
                self.end_index = e
                self.text = t

        class MockSup:
            def __init__(self, seg, idxs):
                self.segment = seg
                self.grounding_chunk_indices = idxs

        # "あいうえお" is 5 characters (15 UTF-8 bytes); "あい" is 6 UTF-8 bytes
        text = "あいうえお"
        supports = [
            MockSup(MockSeg(0, 6, None), [0]),
            # Invalid mid-character byte offset (4) when seg_text is None should be ignored
            MockSup(MockSeg(0, 4, None), [1]),
        ]
        result = annotate_text_with_supports(text, supports, 2)
        assert result == "あい [CHUNK_0]うえお"

    def test_out_of_range_chunk_indices_ignored(self):
        class MockSeg:
            def __init__(self, s, e, t):
                self.start_index = s
                self.end_index = e
                self.text = t

        class MockSup:
            def __init__(self, seg, idxs):
                self.segment = seg
                self.grounding_chunk_indices = idxs

        text = "Valid story."
        supports = [MockSup(MockSeg(0, 12, "Valid story."), [5, -1])]
        result = annotate_text_with_supports(text, supports, 2)
        assert result == "Valid story."


class TestSearchOneQuery:
    def test_search_one_query_success(self):
        class MockWeb:
            def __init__(self, uri, title):
                self.uri = uri
                self.title = title

        class MockChunk:
            def __init__(self, uri, title):
                self.web = MockWeb(uri, title)

        class MockMetadata:
            def __init__(self, chunks):
                self.grounding_chunks = chunks

        class MockCandidate:
            def __init__(self, chunks):
                self.grounding_metadata = MockMetadata(chunks)

        class MockResponse:
            def __init__(self, text, chunks):
                self.text = text
                self.candidates = [MockCandidate(chunks)]

        class MockModels:
            def generate_content(self, model, contents, config=None):
                return MockResponse(
                    "Summary text", [MockChunk("https://example.com/1", "Title 1")]
                )

        class MockClient:
            models = MockModels()

        client: Any = MockClient()
        results, summary = _search_one_query(
            client, "test query", "model", "2026-07-19"
        )
        assert results == [("https://example.com/1", "Title 1")]
        assert summary == "Summary text"

    def test_search_one_query_with_grounding_supports(self):
        class MockWeb:
            def __init__(self, uri, title):
                self.uri = uri
                self.title = title

        class MockChunk:
            def __init__(self, uri, title):
                self.web = MockWeb(uri, title)

        class MockSeg:
            def __init__(self, s, e, t):
                self.start_index = s
                self.end_index = e
                self.text = t

        class MockSup:
            def __init__(self, seg, idxs):
                self.segment = seg
                self.grounding_chunk_indices = idxs

        class MockMetadata:
            def __init__(self, chunks, supports):
                self.grounding_chunks = chunks
                self.grounding_supports = supports

        class MockCandidate:
            def __init__(self, chunks, supports):
                self.grounding_metadata = MockMetadata(chunks, supports)

        class MockResponse:
            def __init__(self, text, chunks, supports):
                self.text = text
                self.candidates = [MockCandidate(chunks, supports)]

        class MockModels:
            def generate_content(self, model, contents, config=None):
                chunks = [MockChunk("https://example.com/item", "Item Title")]
                supports = [MockSup(MockSeg(0, 12, "Summary text"), [0])]
                return MockResponse("Summary text", chunks, supports)

        class MockClient:
            models = MockModels()

        client: Any = MockClient()
        results, summary = _search_one_query(
            client, "test query", "model", "2026-07-19"
        )
        assert results == [("https://example.com/item", "Item Title")]
        assert summary == "Summary text [CHUNK_0]"

    def test_search_one_query_remaps_indices_when_empty_chunk_skipped(self):
        class MockWeb:
            def __init__(self, uri, title):
                self.uri = uri
                self.title = title

        class MockChunk:
            def __init__(self, uri, title):
                self.web = MockWeb(uri, title) if uri is not None else None

        class MockSeg:
            def __init__(self, s, e, t):
                self.start_index = s
                self.end_index = e
                self.text = t

        class MockSup:
            def __init__(self, seg, idxs):
                self.segment = seg
                self.grounding_chunk_indices = idxs

        class MockMetadata:
            def __init__(self, chunks, supports):
                self.grounding_chunks = chunks
                self.grounding_supports = supports

        class MockCandidate:
            def __init__(self, chunks, supports):
                self.grounding_metadata = MockMetadata(chunks, supports)

        class MockResponse:
            def __init__(self, text, chunks, supports):
                self.text = text
                self.candidates = [MockCandidate(chunks, supports)]

        class MockModels:
            def generate_content(self, model, contents, config=None):
                chunks = [
                    MockChunk(None, "Empty Chunk"),
                    MockChunk("https://example.com/valid", "Valid Title"),
                ]
                # Original chunk index 1 corresponds to filtered results index 0
                supports = [MockSup(MockSeg(0, 12, "Summary text"), [0, 1])]
                return MockResponse("Summary text", chunks, supports)

        class MockClient:
            models = MockModels()

        client: Any = MockClient()
        results, summary = _search_one_query(
            client, "test query", "model", "2026-07-19"
        )
        assert results == [("https://example.com/valid", "Valid Title")]
        assert summary == "Summary text [CHUNK_0]"


# ---------------------------------------------------------------------------
# get_previous_rss_content()
# ---------------------------------------------------------------------------


class TestGetPreviousRssContent:
    def test_get_from_local_file_exists(self, tmp_path):
        f = tmp_path / "old.xml"
        f.write_text("old content", encoding="utf-8")
        content = get_previous_rss_content(gist_id=None, filepath=str(f))
        assert content == "old content"

    def test_get_from_local_file_not_exists(self, tmp_path):
        f = tmp_path / "doesnotexist.xml"
        content = get_previous_rss_content(gist_id=None, filepath=str(f))
        assert content is None

    def test_get_from_gist_success(self, monkeypatch):
        monkeypatch.setenv("GH_TOKEN", "mock_token")

        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"files": {"my_rss.xml": {"content": "gist content"}}}

        class MockSession:
            def get(self, url, headers=None, timeout=None):
                return MockResponse()

        monkeypatch.setattr("main.create_http_session", MockSession)

        content = get_previous_rss_content(gist_id="12345", filepath=None)
        assert content == "gist content"

    def test_get_from_gist_no_token(self, monkeypatch):
        monkeypatch.delenv("GH_TOKEN", raising=False)
        content = get_previous_rss_content(gist_id="12345", filepath=None)
        assert content is None


# ---------------------------------------------------------------------------
# is_safe_url()
# ---------------------------------------------------------------------------


class TestIsSafeUrl:
    def test_public_http_and_https_are_safe(self):
        assert is_safe_url("https://example.com/news") is True
        assert is_safe_url("http://example.org/test") is True

    def test_localhost_and_loopback_are_rejected(self):
        assert is_safe_url("http://localhost:8080") is False
        assert is_safe_url("http://127.0.0.1:8000") is False
        assert is_safe_url("http://127.0.0.2") is False

    def test_cloud_metadata_and_internal_domains_are_rejected(self):
        assert is_safe_url("http://169.254.169.254/latest/meta-data") is False
        assert is_safe_url("http://metadata.google.internal/computeMetadata") is False
        assert is_safe_url("http://service.internal") is False
        assert is_safe_url("http://host.local") is False

    def test_non_http_schemes_are_rejected(self):
        assert is_safe_url("ftp://example.com") is False
        assert is_safe_url("file:///etc/passwd") is False
        assert is_safe_url("javascript:alert(1)") is False
        assert is_safe_url("") is False


# ---------------------------------------------------------------------------
# generate_rss_content()
# ---------------------------------------------------------------------------


class TestGenerateRssContent:
    def test_malformed_xml_logs_snippet_and_raises(self, monkeypatch, caplog):
        malformed = (
            '<rss version="2.0"><channel>\n'
            "<title>Feed</title>\n"
            "<item><title>Item 1</title><link>REF_ID_1</link><description>bad <tag></description></item>\n"
            "</channel></rss>"
        )

        class MockResponse:
            def __init__(self, text):
                self.text = text

        class MockModels:
            def generate_content(self, model, contents, config=None):
                return MockResponse(malformed)

        class MockClient:
            def __init__(self, api_key):
                self.models = MockModels()

        monkeypatch.setattr("main.Client", MockClient)
        monkeypatch.setattr("main.plan_search_queries", lambda *args, **kwargs: ["q1"])
        monkeypatch.setattr(
            "main._search_one_query",
            lambda *args, **kwargs: ([("https://example.com", "Title")], "Summary"),
        )

        import logging

        with caplog.at_level(logging.ERROR):
            with pytest.raises(RSSGenerationError, match="Generated XML is malformed"):
                generate_rss_content(
                    api_key="mock_key",
                    instruction="mock prompt",
                )

        assert "Malformed XML snippet around line" in caplog.text
        assert "bad <tag>" in caplog.text

    def test_bracketed_ids_in_links_and_citations_in_descriptions_cleaned(
        self, monkeypatch
    ):
        xml_template = (
            '<rss version="2.0"><channel>\n'
            "<title>Feed</title>\n"
            "<item>\n"
            "  <title>Item 1</title>\n"
            "  <link>[REF_ID_1]</link>\n"
            '  <guid isPermaLink="true">[REF_ID_1]</guid>\n'
            "  <description>Story summary with [REF_ID_1] citation and [cite: 1].</description>\n"
            "</item>\n"
            "</channel></rss>"
        )

        class MockResponse:
            def __init__(self, text):
                self.text = text

        captured_prompt = {}

        class MockModels:
            def generate_content(self, model, contents, config=None):
                captured_prompt["contents"] = contents
                return MockResponse(xml_template)

        class MockClient:
            def __init__(self, api_key):
                self.models = MockModels()

        monkeypatch.setattr("main.Client", MockClient)
        monkeypatch.setattr(
            "main.plan_search_queries", lambda *args, **kwargs: ["q_topic1"]
        )
        monkeypatch.setattr(
            "main._search_one_query",
            lambda *args, **kwargs: (
                [("https://example.com/target", "Target Article")],
                "Target summary text [CHUNK_0]",
            ),
        )

        result = generate_rss_content(
            api_key="mock_key",
            instruction="mock prompt",
        )

        root = ET.fromstring(result)
        item = root.find(".//item")
        assert item is not None
        link = item.findtext("link")
        guid = item.findtext("guid")
        desc = item.findtext("description")

        assert link == "https://example.com/target"
        assert guid == "https://example.com/target"
        assert desc is not None
        assert "[REF_ID_1]" not in desc
        assert "[cite:" not in desc
        assert "Story summary with citation and ." in desc or "citation" in desc

        prompt_str = captured_prompt.get("contents", "")
        assert "### Search Topic: q_topic1" in prompt_str
        assert "ID: REF_ID_1 | Title: Target Article" in prompt_str
        assert "Target summary text [REF_ID_1]" in prompt_str


# ---------------------------------------------------------------------------
# Feeder compatibility extensions
# ---------------------------------------------------------------------------


class TestEnsureXmlNamespaces:
    def test_adds_missing_namespaces_when_prefixes_used(self):
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<rss version="2.0"><channel><item>'
            "<content:encoded><![CDATA[<p>Hello</p>]]></content:encoded>"
            "<dc:creator>Example</dc:creator>"
            "</item></channel></rss>"
        )
        result = ensure_xml_namespaces(xml)
        assert 'xmlns:content="http://purl.org/rss/1.0/modules/content/"' in result
        assert 'xmlns:dc="http://purl.org/dc/elements/1.1/"' in result
        root = ET.fromstring(result)
        assert root.tag == "rss"

    def test_does_not_duplicate_existing_namespace(self):
        xml = (
            '<rss xmlns:content="http://purl.org/rss/1.0/modules/content/" '
            'version="2.0"><channel><item>'
            "<content:encoded>Hi</content:encoded>"
            "</item></channel></rss>"
        )
        result = ensure_xml_namespaces(xml)
        assert result.count("xmlns:content=") == 1


class TestSanitizeXmlAmpersands:
    def test_escapes_outside_cdata_and_preserves_inside_cdata(self):
        xml = (
            "<item><title>A & B</title>"
            "<content:encoded><![CDATA[<p>A & B <a href='https://x.com?a=1&b=2'>link</a></p>]]></content:encoded>"
            "</item>"
        )
        result = _sanitize_xml_ampersands(xml)
        assert "<title>A &amp; B</title>" in result
        assert (
            "<![CDATA[<p>A & B <a href='https://x.com?a=1&b=2'>link</a></p>]]>"
            in result
        )


class TestInjectChannelMetadata:
    def test_injects_image_and_atom_self_link(self):
        result = inject_channel_metadata(
            RSS_WITH_ITEMS,
            feed_image_url="https://example.com/icon.png",
            feed_self_url="https://example.com/feed.xml",
        )
        root = ET.fromstring(result)
        channel = root.find("channel")
        assert channel is not None
        image = channel.find("image")
        assert image is not None
        assert image.findtext("url") == "https://example.com/icon.png"
        assert image.findtext("title") == "Test Feed"
        atom_links = channel.findall("{http://www.w3.org/2005/Atom}link")
        assert len(atom_links) == 1
        assert atom_links[0].get("rel") == "self"
        assert atom_links[0].get("href") == "https://example.com/feed.xml"

    def test_ignores_unsafe_urls(self):
        result = inject_channel_metadata(
            RSS_WITH_ITEMS,
            feed_image_url="http://127.0.0.1/icon.png",
            feed_self_url="file:///etc/passwd",
        )
        root = ET.fromstring(result)
        assert root.find(".//image") is None
        assert root.find(".//{http://www.w3.org/2005/Atom}link") is None


class TestMergeRssItems:
    def test_merges_non_duplicate_items_respecting_max_items(self):
        new_xml = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <item>
      <title>[AI] New story</title>
      <link>https://example.com/new</link>
      <guid isPermaLink="true">https://example.com/new</guid>
    </item>
    <item>
      <title>[AI] Some AI news</title>
      <link>https://example.com/ai-news</link>
      <guid isPermaLink="true">https://example.com/ai-news</guid>
    </item>
  </channel>
</rss>
"""
        merged = merge_rss_items(new_xml, RSS_WITH_ITEMS, max_items=3)
        root = ET.fromstring(merged)
        items = root.findall(".//item")
        assert len(items) == 3
        links = [it.findtext("link") for it in items]
        assert links == [
            "https://example.com/new",
            "https://example.com/ai-news",
            "https://example.com/python",
        ]

    def test_returns_new_xml_when_previous_malformed(self):
        assert (
            merge_rss_items(RSS_WITH_ITEMS, MALFORMED_XML, max_items=10)
            == RSS_WITH_ITEMS
        )


class TestExtractOgImageFallback:
    def test_falls_back_to_twitter_image(self):
        closed = []

        class MockResp:
            encoding = "utf-8"
            url = "https://example.com/post"
            history = []

            def raise_for_status(self):
                return None

            def iter_content(self, chunk_size=16384):
                yield b'<html><head><meta name="twitter:image" content="https://example.com/tw.jpg"></head></html>'

            def close(self):
                closed.append(True)

        class MockSession:
            def get(self, *args, **kwargs):
                return MockResp()

        url = extract_og_image("https://example.com/post", MockSession())  # type: ignore[arg-type]
        assert url == "https://example.com/tw.jpg"
        assert closed == [True]

    def test_rejects_unsafe_redirect_target_and_closes_response(self):
        closed = []

        class MockResp:
            encoding = "utf-8"
            url = "http://127.0.0.1:8080/internal"
            history = []

            def raise_for_status(self):
                return None

            def iter_content(self, chunk_size=16384):
                yield b'<html><head><meta property="og:image" content="https://example.com/og.jpg"></head></html>'

            def close(self):
                closed.append(True)

        class MockSession:
            def get(self, *args, **kwargs):
                return MockResp()

        url = extract_og_image("https://example.com/redirect-to-local", MockSession())  # type: ignore[arg-type]
        assert url is None
        assert closed == [True]


class TestMainGistIdEnvFallback:
    def test_uses_gist_id_from_env_when_cli_flag_omitted(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "mock_key")
        monkeypatch.setenv("RSS_CONFIG_PROMPT", "mock prompt")
        monkeypatch.setenv("GIST_ID", "env_gist_123")
        monkeypatch.setattr("sys.argv", ["main.py"])

        fetched_gist_ids: list[str | None] = []
        updated_gists: list[tuple[str, str, dict[str, str] | None]] = []

        def mock_get_state(gist_id, filepath):
            fetched_gist_ids.append(gist_id)
            return None, None

        def mock_update_gist(gist_id, content, extra_files=None):
            updated_gists.append((gist_id, content, extra_files))

        monkeypatch.setattr("main.get_previous_feed_state", mock_get_state)
        monkeypatch.setattr(
            "main.generate_rss_content", lambda *args, **kwargs: RSS_WITH_ITEMS
        )
        monkeypatch.setattr("main.update_gist", mock_update_gist)

        main()

        assert fetched_gist_ids == ["env_gist_123"]
        assert len(updated_gists) == 1
        gist_id_arg, content_arg, extra_arg = updated_gists[0]
        assert gist_id_arg == "env_gist_123"
        assert content_arg == RSS_WITH_ITEMS
        assert extra_arg is not None
        assert "history.json" in extra_arg
        parsed_hist = json.loads(extra_arg["history.json"])
        assert len(parsed_hist["items"]) == 2

    def test_no_dedup_skips_history_loading_and_updating(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "mock_key")
        monkeypatch.setenv("RSS_CONFIG_PROMPT", "mock prompt")
        monkeypatch.setenv("GIST_ID", "env_gist_123")
        monkeypatch.setattr("sys.argv", ["main.py", "--no-dedup"])

        updated_gists: list[tuple[str, str, dict[str, str] | None]] = []

        def fail_get_state(*args, **kwargs):
            raise AssertionError("Should not fetch state when --no-dedup without merge")

        def mock_update_gist(gist_id, content, extra_files=None):
            updated_gists.append((gist_id, content, extra_files))

        monkeypatch.setattr("main.get_previous_feed_state", fail_get_state)
        monkeypatch.setattr(
            "main.generate_rss_content", lambda *args, **kwargs: RSS_WITH_ITEMS
        )
        monkeypatch.setattr("main.update_gist", mock_update_gist)

        main()

        assert updated_gists == [("env_gist_123", RSS_WITH_ITEMS, None)]


# ---------------------------------------------------------------------------
# Deduplication history & filtering (Plan 1 + Plan 2)
# ---------------------------------------------------------------------------


class TestNormalizationAndExtractors:
    def test_normalize_url_strips_tracking_params_fragment_and_trailing_slash(self):
        url = "HTTPS://Example.COM/article/123/?utm_source=x&locale=en&id=42#section"
        assert normalize_url(url) == "https://example.com/article/123?id=42"

    def test_normalize_url_preserves_youtube_watch_and_weather_query(self):
        yt = "https://www.youtube.com/watch?v=abc123&utm_medium=share"
        assert normalize_url(yt) == "https://www.youtube.com/watch?v=abc123"
        weather = "https://www.google.com/search?q=weather+in+tokyo"
        assert normalize_url(weather) == weather

    def test_is_mutable_feed_like_url(self):
        assert is_mutable_feed_like_url(
            "https://www.google.com/search?q=weather+in+tokyo"
        )
        assert is_mutable_feed_like_url(
            "https://github.com/google-gemini/gemini-cli/releases"
        )
        assert is_mutable_feed_like_url("https://releasebot.io/updates/anthropic")
        assert not is_mutable_feed_like_url(
            "https://github.com/google-gemini/gemini-cli/releases/tag/v0.70.0"
        )
        assert not is_mutable_feed_like_url("https://github.com/nilbuild/diffity")

    def test_extract_cves_dedups_and_uppercases(self):
        text = "Patch cve-2026-119618 and CVE-2026-114938 (see CVE-2026-119618)"
        assert extract_cves(text) == ["CVE-2026-119618", "CVE-2026-114938"]

    def test_extract_english_word_from_title_or_cambridge_link(self):
        assert (
            extract_english_word("[English] Consolidate: 統合する", "") == "consolidate"
        )
        assert (
            extract_english_word(
                "Vocabulary",
                "https://dictionary.cambridge.org/dictionary/english/contingency",
            )
            == "contingency"
        )
        assert extract_english_word("[AI] Release", "https://example.com/ai") is None

    def test_extract_github_repo(self):
        assert (
            extract_github_repo("https://github.com/nilbuild/diffity/releases")
            == "nilbuild/diffity"
        )
        assert extract_github_repo("https://github.com/topics/ai-agents") is None


class TestHistoryManagement:
    def test_parse_history_json_handles_malformed_input(self):
        parsed = parse_history_json("{not valid json")
        assert parsed["items"] == []
        assert parsed["cves"] == {}
        assert parsed["english_words"] == {}

    def test_prune_history_respects_per_type_ttls(self):
        history = {
            "version": 1,
            "updated_at": "2026-11-30T09:00:00+09:00",
            "items": [
                {
                    "date": "2026-11-10",
                    "title": "[AI] Old item",
                    "url": "https://example.com/old",
                    "normalized_url": "https://example.com/old",
                    "category": "ai",
                },
                {
                    "date": "2026-11-25",
                    "title": "[AI] Recent item",
                    "url": "https://example.com/recent",
                    "normalized_url": "https://example.com/recent",
                    "category": "ai",
                },
            ],
            "cves": {
                "CVE-2026-00001": "2026-10-20",
                "CVE-2026-119618": "2026-11-20",
            },
            "english_words": {
                "obsolete": "2026-08-01",
                "consolidate": "2026-10-15",
            },
            "repos": {
                "old/repo": "2026-11-01",
                "nilbuild/diffity": "2026-11-25",
            },
        }
        pruned = prune_history(history, reference_date=date(2026, 11, 30))
        assert [i["title"] for i in pruned["items"]] == ["[AI] Recent item"]
        assert list(pruned["cves"].keys()) == ["CVE-2026-119618"]
        assert list(pruned["english_words"].keys()) == ["consolidate"]
        assert list(pruned["repos"].keys()) == ["nilbuild/diffity"]

    def test_update_history_from_rss_skips_weather_and_records_entities(self):
        rss = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[Weather] 東京の天気</title>
    <link>https://www.google.com/search?q=weather+in+tokyo</link>
    <description>Sunny</description>
  </item>
  <item>
    <title>[Security] Apache mod_http2 flaw (CVE-2026-119618)</title>
    <link>https://access.redhat.com/security/cve/cve-2026-119618?utm_source=rss</link>
    <description>Critical RCE</description>
  </item>
  <item>
    <title>[English] consolidate: 統合する</title>
    <link>https://dictionary.cambridge.org/dictionary/english/consolidate</link>
    <description>Business verb</description>
  </item>
  <item>
    <title>[AI] diffity tool</title>
    <link>https://github.com/nilbuild/diffity</link>
    <description>Diff viewer</description>
  </item>
</channel></rss>
"""
        updated = update_history_from_rss(None, rss, current_date_str="2026-11-30")
        titles = [it["title"] for it in updated["items"]]
        assert "[Weather] 東京の天気" not in titles
        assert len(titles) == 3
        assert updated["cves"] == {"CVE-2026-119618": "2026-11-30"}
        assert updated["english_words"] == {"consolidate": "2026-11-30"}
        assert updated["repos"] == {"nilbuild/diffity": "2026-11-30"}


class TestDedupFiltering:
    def test_filter_duplicate_rss_items_blocks_cve_across_sources_and_english_words(
        self,
    ):
        history = {
            "version": 1,
            "items": [
                {
                    "date": "2026-11-28",
                    "title": "[Tech] Zenn article",
                    "url": "https://zenn.dev/author/articles/abc",
                    "normalized_url": "https://zenn.dev/author/articles/abc",
                    "category": "tech",
                }
            ],
            "cves": {"CVE-2026-119618": "2026-11-28"},
            "english_words": {"consolidate": "2026-11-22"},
            "repos": {},
        }
        dedup_sets = build_dedup_sets([], history)

        candidate_xml = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[Weather] 東京の天気</title>
    <link>https://www.google.com/search?q=weather+in+tokyo</link>
    <description>Weather</description>
  </item>
  <item>
    <title>[Security] Apache mod_http2 issue (CVE-2026-119618)</title>
    <link>https://socprime.com/blog/other-article</link>
    <description>Different source, same CVE</description>
  </item>
  <item>
    <title>[English] consolidate: 統合する</title>
    <link>https://dictionary.cambridge.org/dictionary/english/consolidate</link>
    <description>Repeated word</description>
  </item>
  <item>
    <title>[Tech] Zenn article with locale param</title>
    <link>https://zenn.dev/author/articles/abc?locale=en</link>
    <description>Same URL after normalization</description>
  </item>
  <item>
    <title>[AI] Antigravity CLI v1.5.21</title>
    <link>https://github.com/google-antigravity/antigravity-cli/releases</link>
    <description>Mutable releases URL stays allowed</description>
  </item>
  <item>
    <title>[English] corroborate: 裏付ける</title>
    <link>https://dictionary.cambridge.org/dictionary/english/corroborate</link>
    <description>Fresh word</description>
  </item>
</channel></rss>
"""
        filtered = filter_duplicate_rss_items(candidate_xml, dedup_sets)
        root = ET.fromstring(filtered)
        titles = [it.findtext("title") for it in root.findall(".//item")]
        assert titles == [
            "[Weather] 東京の天気",
            "[AI] Antigravity CLI v1.5.21",
            "[English] corroborate: 裏付ける",
        ]

    def test_generate_rss_content_excludes_blocked_sources_in_step1_and_items_in_step3(
        self, monkeypatch
    ):
        history = {
            "version": 1,
            "items": [
                {
                    "date": "2026-11-29",
                    "title": "[AI] diffity",
                    "url": "https://github.com/nilbuild/diffity",
                    "normalized_url": "https://github.com/nilbuild/diffity",
                    "category": "ai",
                }
            ],
            "cves": {"CVE-2026-119618": "2026-11-28"},
            "english_words": {"contingency": "2026-11-28"},
            "repos": {"nilbuild/diffity": "2026-11-29"},
        }

        captured_prompt: dict[str, str] = {}

        class MockResponse:
            def __init__(self, text):
                self.text = text

        # Model tries to reference REF_ID_1 (fresh) AND still outputs blocked English word
        llm_xml = (
            '<rss version="2.0"><channel><title>Feed</title>'
            "<item><title>[AI] Fresh Tool</title><link>REF_ID_1</link>"
            '<guid isPermaLink="true">REF_ID_1</guid>'
            "<description>Fresh summary</description></item>"
            "<item><title>[English] contingency: 不測の事態</title>"
            "<link>https://dictionary.cambridge.org/dictionary/english/contingency</link>"
            "<description>Should be filtered by Step 3</description></item>"
            "</channel></rss>"
        )

        class MockModels:
            def generate_content(self, model, contents, config=None):
                captured_prompt["contents"] = contents
                return MockResponse(llm_xml)

        class MockClient:
            def __init__(self, api_key):
                self.models = MockModels()

        monkeypatch.setattr("main.Client", MockClient)
        monkeypatch.setattr("main.plan_search_queries", lambda *a, **kw: ["q_mix"])
        monkeypatch.setattr(
            "main._search_one_query",
            lambda *a, **kw: (
                [
                    ("https://github.com/nilbuild/diffity", "diffity"),
                    (
                        "https://access.redhat.com/security/cve/cve-2026-119618",
                        "Apache mod_http2 CVE-2026-119618",
                    ),
                    ("https://example.com/fresh-tool", "Fresh Tool"),
                ],
                "Old tool [CHUNK_0], Apache flaw [CHUNK_1], New tool [CHUNK_2].",
            ),
        )

        result = generate_rss_content(
            api_key="mock_key",
            instruction="mock prompt",
            dedup_history=history,
        )

        prompt_str = captured_prompt["contents"]
        assert "Blocked CVEs" in prompt_str
        assert "CVE-2026-119618" in prompt_str
        assert "Blocked English Words" in prompt_str
        assert "contingency" in prompt_str
        assert "nilbuild/diffity" in prompt_str
        assert "[ALREADY_COVERED_SKIP]" in prompt_str
        assert "ID: REF_ID_1 | Title: Fresh Tool" in prompt_str

        root = ET.fromstring(result)
        items = root.findall(".//item")
        assert len(items) == 1
        assert items[0].findtext("title") == "[AI] Fresh Tool"
        assert items[0].findtext("link") == "https://example.com/fresh-tool"


class TestGistStateAndExtraFiles:
    def test_get_previous_feed_state_reads_rss_and_history_from_gist(self, monkeypatch):
        monkeypatch.setenv("GH_TOKEN", "mock_token")
        hist_payload = json.dumps(
            {
                "version": 1,
                "items": [],
                "cves": {"CVE-2026-119618": "2026-11-29"},
                "english_words": {"consolidate": "2026-11-22"},
                "repos": {},
            }
        )

        class MockResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "files": {
                        "my_rss.xml": {"content": "<rss/>"},
                        "history.json": {"content": hist_payload},
                    }
                }

        class MockSession:
            def get(self, url, headers=None, timeout=None):
                return MockResponse()

        monkeypatch.setattr("main.create_http_session", MockSession)
        rss, hist = get_previous_feed_state(gist_id="gist1", filepath=None)
        assert rss == "<rss/>"
        assert hist is not None
        assert hist["cves"] == {"CVE-2026-119618": "2026-11-29"}
        assert hist["english_words"] == {"consolidate": "2026-11-22"}

    def test_update_gist_includes_extra_files(self, monkeypatch):
        monkeypatch.setenv("GH_TOKEN", "mock_token")
        sent_payloads: list[Any] = []

        class MockResponse:
            def raise_for_status(self):
                pass

        class MockSession:
            def patch(self, url, headers=None, json=None, timeout=None):
                sent_payloads.append(json)
                return MockResponse()

        monkeypatch.setattr("main.create_http_session", MockSession)
        update_gist("gist1", "<rss/>", extra_files={"history.json": '{"version": 1}'})
        assert sent_payloads == [
            {
                "files": {
                    "my_rss.xml": {"content": "<rss/>"},
                    "history.json": {"content": '{"version": 1}'},
                }
            }
        ]


class TestPubDateSanitizationAndPromptInjection:
    def test_sanitize_rss_pubdates_fixes_stale_future_invalid_and_missing(self):
        jst = timezone(timedelta(hours=9))
        ref_now = datetime(2026, 12, 1, 7, 30, 0, tzinfo=jst)
        rss = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <title>Feed</title>
  <pubDate>Wed, 11 Mar 2026 09:00:00 +0900</pubDate>
  <lastBuildDate>Wed, 11 Mar 2026 09:00:00 +0900</lastBuildDate>
  <item>
    <title>Stale example date</title>
    <link>https://example.com/1</link>
    <pubDate>Wed, 11 Mar 2026 06:30:00 +0900</pubDate>
  </item>
  <item>
    <title>Future date</title>
    <link>https://example.com/2</link>
    <pubDate>Wed, 02 Dec 2026 09:00:00 +0900</pubDate>
  </item>
  <item>
    <title>Valid UTC date normalized to JST</title>
    <link>https://example.com/3</link>
    <pubDate>Mon, 30 Nov 2026 20:00:00 +0000</pubDate>
  </item>
  <item>
    <title>Invalid or missing date</title>
    <link>https://example.com/4</link>
    <pubDate>not-a-date</pubDate>
  </item>
</channel></rss>"""

        sanitized = sanitize_rss_pubdates(rss, reference_now=ref_now)
        root = ET.fromstring(sanitized)
        ch = root.find("channel")
        assert ch is not None

        ch_pub = parsedate_to_datetime(ch.findtext("pubDate", ""))
        ch_build = parsedate_to_datetime(ch.findtext("lastBuildDate", ""))
        assert ch_pub == ref_now
        assert ch_build == ref_now
        assert "+0900" in ch.findtext("pubDate", "")

        items = ch.findall("item")
        assert len(items) == 4

        dt0 = parsedate_to_datetime(items[0].findtext("pubDate", ""))
        dt1 = parsedate_to_datetime(items[1].findtext("pubDate", ""))
        dt2 = parsedate_to_datetime(items[2].findtext("pubDate", ""))
        dt3 = parsedate_to_datetime(items[3].findtext("pubDate", ""))

        # Stale, future, and invalid items are replaced with staggered timestamps <= ref_now
        assert dt0 == ref_now - timedelta(minutes=15)
        assert dt1 == ref_now - timedelta(minutes=30)
        assert dt3 == ref_now - timedelta(minutes=60)
        # Valid recent UTC date is preserved and converted to +0900 (2026-12-01 05:00 JST)
        assert dt2 == datetime(2026, 12, 1, 5, 0, 0, tzinfo=jst)
        assert "+0900" in items[2].findtext("pubDate", "")

    def test_generate_rss_content_injects_current_datetime_and_sanitizes_pubdates(
        self, monkeypatch
    ):
        captured: dict[str, Any] = {}

        class MockResponse:
            def __init__(self, text):
                self.text = text

        stale_llm_xml = (
            '<rss version="2.0"><channel><title>Feed</title>'
            "<pubDate>Wed, 11 Mar 2026 09:00:00 +0900</pubDate>"
            "<item><title>[AI] Test</title><link>REF_ID_1</link>"
            '<guid isPermaLink="true">REF_ID_1</guid>'
            "<pubDate>Wed, 11 Mar 2026 08:15:00 +0900</pubDate>"
            "<description>Summary</description></item>"
            "</channel></rss>"
        )

        class MockModels:
            def generate_content(self, model, contents, config=None):
                captured["gen_prompt"] = contents
                return MockResponse(stale_llm_xml)

        class MockClient:
            def __init__(self, api_key):
                self.models = MockModels()

        def mock_plan(client, instruction, model, current_date=None):
            captured["plan_current_date"] = current_date
            return ["q1"]

        monkeypatch.setattr("main.Client", MockClient)
        monkeypatch.setattr("main.plan_search_queries", mock_plan)
        monkeypatch.setattr(
            "main._search_one_query",
            lambda *a, **kw: (
                [("https://example.com/news", "News")],
                "Summary [CHUNK_0]",
            ),
        )

        result = generate_rss_content(
            api_key="mock_key",
            instruction="例: Wed, 11 Mar 2026 09:00:00 +0900",
        )

        assert captured["plan_current_date"] is not None
        assert "Current Date and Time:" in captured["gen_prompt"]
        assert "RFC 822:" in captured["gen_prompt"]

        root = ET.fromstring(result)
        ch_pub = root.findtext("./channel/pubDate") or ""
        item_pub = root.findtext("./channel/item/pubDate") or ""
        assert "11 Mar 2026" not in ch_pub
        assert "11 Mar 2026" not in item_pub
        today_year = str(datetime.now().astimezone().year)
        assert today_year in ch_pub
        assert today_year in item_pub

    def test_update_history_from_rss_uses_item_pubdate_when_seeding(self, monkeypatch):
        import os
        import time

        prev_rss = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[AI] Yesterday item</title>
    <link>https://example.com/yesterday</link>
    <pubDate>Mon, 30 Nov 2026 08:15:00 +0900</pubDate>
    <description>Desc</description>
  </item>
  <item>
    <title>[AI] Corrupted stale date item</title>
    <link>https://example.com/stale</link>
    <pubDate>Wed, 11 Mar 2026 08:15:00 +0900</pubDate>
    <description>Desc</description>
  </item>
</channel></rss>"""

        orig_tz = os.environ.get("TZ") if "TZ" in os.environ else None
        monkeypatch.setenv("TZ", "UTC")
        if hasattr(time, "tzset"):
            time.tzset()
        try:
            seeded = update_history_from_rss(
                None,
                prev_rss,
                current_date_str="2026-12-01",
                use_item_pubdate=True,
            )
        finally:
            if orig_tz is None:
                monkeypatch.delenv("TZ", raising=False)
            else:
                monkeypatch.setenv("TZ", orig_tz)
            if hasattr(time, "tzset"):
                time.tzset()

        dates_by_title = {it["title"]: it["date"] for it in seeded["items"]}
        assert dates_by_title["[AI] Yesterday item"] == "2026-11-30"
        assert dates_by_title["[AI] Corrupted stale date item"] == "2026-12-01"


# ---------------------------------------------------------------------------
# JMA Weather, URL Verification, Link Integrity, Title Similarity & Extra RSS
# ---------------------------------------------------------------------------


def _mk_url(host: str, path: str = "/", query: str = "") -> str:
    from urllib.parse import urlunparse

    return urlunparse(("https", host, path, "", query, ""))


class TestJmaWeatherForecast:
    def test_parses_official_jma_json_correctly(self, monkeypatch):
        sample_jma = [
            {
                "publishingOffice": "気象庁",
                "reportDatetime": "2026-12-19T05:00:00+09:00",
                "timeSeries": [
                    {
                        "timeDefines": [
                            "2026-12-19T05:00:00+09:00",
                            "2026-12-20T00:00:00+09:00",
                        ],
                        "areas": [
                            {
                                "area": {"name": "東京地方", "code": "130010"},
                                "weathers": ["晴れ　時々　くもり", "くもり　時々　雨"],
                                "winds": ["北の風", "北の風　やや強く"],
                            }
                        ],
                    },
                    {
                        "timeDefines": [
                            "2026-12-19T06:00:00+09:00",
                            "2026-12-19T12:00:00+09:00",
                            "2026-12-19T18:00:00+09:00",
                        ],
                        "areas": [
                            {
                                "area": {"name": "東京地方", "code": "130010"},
                                "pops": ["10", "20", "0"],
                            }
                        ],
                    },
                    {
                        "timeDefines": [
                            "2026-12-19T09:00:00+09:00",
                            "2026-12-19T00:00:00+09:00",
                            "2026-12-20T00:00:00+09:00",
                            "2026-12-20T09:00:00+09:00",
                        ],
                        "areas": [
                            {
                                "area": {"name": "東京", "code": "44132"},
                                "temps": ["14", "14", "6", "13"],
                            }
                        ],
                    },
                ],
            }
        ]

        class MockResp:
            def raise_for_status(self):
                pass

            def json(self):
                return sample_jma

        class MockSession:
            def get(self, url, timeout=10):
                return MockResp()

            def close(self):
                pass

        monkeypatch.setattr("main.create_http_session", lambda **kw: MockSession())
        jst = timezone(timedelta(hours=9))
        ref_now = datetime(2026, 12, 19, 6, 30, 0, tzinfo=jst)

        block = fetch_jma_weather_forecast(
            "130000", region_name="東京地方", city_name="東京", reference_now=ref_now
        )
        assert block is not None
        assert "気象庁" in block
        assert "晴れ 時々 くもり" in block
        assert "06:00〜 10%" in block
        assert "本日予想最高気温: 14℃" in block
        assert "参考(明日)最低/最高: 6℃ / 13℃" in block

    def test_rejects_invalid_area_code(self):
        assert fetch_jma_weather_forecast("invalid") is None
        assert fetch_jma_weather_forecast("12345") is None


class TestUrlVerificationAndLinkIntegrity:
    def test_is_generic_hub_url_flags_listing_pages(self):
        assert is_generic_hub_url(_mk_url("github.com", "/trending")) is True
        assert is_generic_hub_url(_mk_url("github.com", "/topics/ai-agents")) is True
        assert is_generic_hub_url(_mk_url("github.com", "/nilbuild/diffity")) is False
        assert (
            is_generic_hub_url(
                _mk_url("github.com", "/google-gemini/gemini-cli/releases")
            )
            is False
        )

    def test_inspect_source_url_drops_404_keeps_403_and_extracts_title(self):
        article_url = _mk_url("example.com", "/article")
        icon_url = _mk_url("example.com", "/icon.png")

        class MockResp:
            def __init__(self, status_code: int, body: bytes = b""):
                self.status_code = status_code
                self.encoding = "utf-8"
                self.url = article_url
                self.history: list[Any] = []
                self._body = body

            def iter_content(self, chunk_size=16384):
                yield self._body

            def close(self):
                pass

        class MockSession:
            def __init__(self, resp: MockResp):
                self._resp = resp

            def get(self, *args, **kwargs):
                return self._resp

        res_404 = inspect_source_url(
            _mk_url("example.com", "/1"),
            MockSession(MockResp(404)),  # type: ignore[arg-type]
        )
        assert res_404["alive"] is False

        res_403 = inspect_source_url(
            _mk_url("example.com", "/2"),
            MockSession(MockResp(403)),  # type: ignore[arg-type]
        )
        assert res_403["alive"] is True

        html_bytes = (
            f"<html><head><title>Real Article Title</title>"
            f'<meta property="og:image" content="{icon_url}">'
            f"</head></html>"
        ).encode("utf-8")
        res_200 = inspect_source_url(
            article_url,
            MockSession(MockResp(200, html_bytes)),  # type: ignore[arg-type]
        )
        assert res_200["alive"] is True
        assert res_200["title"] == "Real Article Title"
        assert res_200["og_image"] == icon_url

    def test_validate_rss_item_links_drops_hallucinated_and_unknown_refs(self):
        weather_url = _mk_url("www.google.com", "/search", "q=weather+in+tokyo")
        dict_url = _mk_url(
            "dictionary.cambridge.org", "/dictionary/english/consolidate"
        )
        fake_url = _mk_url("example.com", "/invented")
        xml_in = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[Weather] 東京の天気</title>
    <link>{weather_url}</link>
  </item>
  <item>
    <title>[English] consolidate: 統合する</title>
    <link>{dict_url}</link>
  </item>
  <item>
    <title>[AI] Verified Tool</title>
    <link>REF_ID_1</link>
    <guid isPermaLink="true">REF_ID_1</guid>
  </item>
  <item>
    <title>[News] Hallucinated URL Story</title>
    <link>{fake_url}</link>
  </item>
  <item>
    <title>[Tech] Unknown REF ID</title>
    <link>REF_ID_999</link>
  </item>
</channel></rss>
"""
        validated = validate_rss_item_links(xml_in, {"REF_ID_1"})
        root = ET.fromstring(validated)
        titles = [it.findtext("title") for it in root.findall(".//item")]
        assert titles == [
            "[Weather] 東京の天気",
            "[English] consolidate: 統合する",
            "[AI] Verified Tool",
        ]


class TestEnhancedDedupAndExtraRss:
    def test_title_similarity_catches_cross_outlet_japanese_duplicate(self):
        t1 = "[News] 政府、新たな「安保3文書」を閣議決定: 5年で防衛費66.3兆円"
        t2 = "[News] 政府、防衛費5年で66兆円超の「安保3文書」改定を決定"
        t3 = "[News] 日本銀行、政策金利を1.5%へ引き上げ"
        assert _compute_title_similarity(t1, t2) >= 0.45
        assert _compute_title_similarity(t1, t3) < 0.2

    def test_filter_duplicate_rss_items_blocks_similar_titles_and_repos(self):
        url1 = _mk_url("example.com", "/1")
        url2 = _mk_url("example.com", "/2")
        url3 = _mk_url("example.com", "/3")
        repo_url = _mk_url("github.com", "/nilbuild/diffity/releases")
        history = {
            "version": 1,
            "items": [
                {
                    "date": "2026-12-18",
                    "title": "[News] 政府、新たな「安保3文書」を閣議決定: 5年で防衛費66.3兆円",
                    "url": url1,
                    "normalized_url": url1,
                    "category": "news",
                }
            ],
            "cves": {},
            "english_words": {},
            "repos": {"nilbuild/diffity": "2026-12-18"},
        }
        dedup_sets = build_dedup_sets([], history)
        xml_in = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[News] 政府、防衛費5年で66兆円超の「安保3文書」改定を決定</title>
    <link>{url2}</link>
    <description>Duplicate story from another outlet</description>
  </item>
  <item>
    <title>[AI] diffity tool revisit</title>
    <link>{repo_url}</link>
    <description>Same repo without version release</description>
  </item>
  <item>
    <title>[News] 日本銀行、政策金利を1.5%へ引き上げ</title>
    <link>{url3}</link>
    <description>Fresh story</description>
  </item>
</channel></rss>
"""
        filtered = filter_duplicate_rss_items(xml_in, dedup_sets)
        root = ET.fromstring(filtered)
        titles = [it.findtext("title") for it in root.findall(".//item")]
        assert titles == ["[News] 日本銀行、政策金利を1.5%へ引き上げ"]

    def test_fetch_extra_rss_feeds_parses_rss_and_filters_stale_items(
        self, monkeypatch
    ):
        feed_url = _mk_url("example.com", "/feed.xml")
        new_url = _mk_url("example.com", "/new")
        old_url = _mk_url("example.com", "/old")
        rss_bytes = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <title>Security Tools Feed</title>
  <item>
    <title>New AI Red Team Tool</title>
    <link>{new_url}</link>
    <description>&lt;p&gt;Offensive AI testing framework&lt;/p&gt;</description>
    <pubDate>Sat, 19 Dec 2026 05:00:00 +0900</pubDate>
  </item>
  <item>
    <title>Old Tool From Last Month</title>
    <link>{old_url}</link>
    <description>Stale item</description>
    <pubDate>Mon, 01 Nov 2026 05:00:00 +0900</pubDate>
  </item>
</channel></rss>
""".encode("utf-8")

        class MockResp:
            content = rss_bytes
            url = feed_url
            history: list[Any] = []

            def raise_for_status(self):
                pass

            def close(self):
                pass

        class MockSession:
            def get(self, *args, **kwargs):
                return MockResp()

            def close(self):
                pass

        monkeypatch.setattr("main.create_http_session", lambda **kw: MockSession())
        jst = timezone(timedelta(hours=9))
        ref_now = datetime(2026, 12, 19, 7, 0, 0, tzinfo=jst)

        feeds = fetch_extra_rss_feeds([feed_url], reference_now=ref_now)
        assert len(feeds) == 1
        assert feeds[0]["feed_title"] == "Security Tools Feed"
        assert len(feeds[0]["items"]) == 1
        assert feeds[0]["items"][0]["title"] == "New AI Red Team Tool"
        assert feeds[0]["items"][0]["summary"] == "Offensive AI testing framework"
