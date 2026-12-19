"""Adversarial QA reproduction suite (Shogo Makishima — Red-Team QA).

Probes boundary conditions, encoding edge cases, timezone mismatches, regex
backtracking (ReDoS), SSRF redirect handling, domain-allowlist bypasses, and
deduplication logic contradictions introduced on this branch.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlunparse

import pytest
import requests
from requests.adapters import HTTPAdapter
from urllib3.response import HTTPResponse

from main import (
    _MEDIA_NS,
    add_media_thumbnails,
    build_dedup_sets,
    fetch_extra_rss_feeds,
    fetch_jma_weather_forecast,
    filter_duplicate_rss_items,
    generate_rss_content,
    inspect_source_url,
    is_generic_hub_url,
    validate_rss_item_links,
)


def _mk_url(host: str, path: str = "/", query: str = "", scheme: str = "https") -> str:
    return urlunparse((scheme, host, path, "", query, ""))


def _sample_jma_payload(
    *,
    today_temps: list[Any] | None = None,
    tomorrow_temps: list[Any] | None = None,
) -> list[dict[str, Any]]:
    t_today = today_temps if today_temps is not None else ["12", "12"]
    t_tomorrow = tomorrow_temps if tomorrow_temps is not None else ["4", "14"]
    return [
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
                            "weathers": ["晴れ", "くもり"],
                            "winds": ["北の風", "南の風"],
                        }
                    ],
                },
                {
                    "timeDefines": [
                        "2026-12-19T06:00:00+09:00",
                        "2026-12-19T12:00:00+09:00",
                    ],
                    "areas": [
                        {
                            "area": {"name": "東京地方", "code": "130010"},
                            "pops": ["10", "20"],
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
                            "temps": [*t_today, *t_tomorrow],
                        }
                    ],
                },
            ],
        }
    ]


def _mock_jma_session(payload: Any) -> Any:
    class MockResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> Any:
            return payload

    class MockSession:
        def get(self, *args: Any, **kwargs: Any) -> MockResp:
            return MockResp()

        def close(self) -> None:
            pass

    return MockSession()


# ---------------------------------------------------------------------------
# 1. JMA Weather Forecast Adversarial Probes
# ---------------------------------------------------------------------------


class TestAdversarialJmaWeather:
    def test_utc_reference_now_maps_to_jst_calendar_day(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """2026-12-18 22:00 UTC is 2026-12-19 07:00 JST; JMA dates are JST."""
        monkeypatch.setattr(
            "main.create_http_session",
            lambda **kw: _mock_jma_session(_sample_jma_payload()),
        )
        utc_now = datetime(2026, 12, 18, 22, 0, 0, tzinfo=timezone.utc)
        result = fetch_jma_weather_forecast(
            "130000", region_name="東京地方", city_name="東京", reference_now=utc_now
        )
        assert result is not None
        assert "対象日: 2026-12-19" in result
        assert "本日: 晴れ" in result
        assert "本日の降水確率: 06:00〜 10%, 12:00〜 20%" in result
        assert "本日予想最高気温: 12℃" in result

    def test_malformed_double_minus_temp_does_not_crash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A placeholder like '--5' passes lstrip('-').isdigit() and crashes int()."""
        monkeypatch.setattr(
            "main.create_http_session",
            lambda **kw: _mock_jma_session(
                _sample_jma_payload(today_temps=["--5", "10"])
            ),
        )
        jst = timezone(timedelta(hours=9))
        result = fetch_jma_weather_forecast(
            "130000",
            reference_now=datetime(2026, 12, 19, 7, 0, 0, tzinfo=jst),
        )
        assert result is not None
        assert "--5" not in result

    def test_null_temperatures_are_not_rendered_as_none_celsius(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "main.create_http_session",
            lambda **kw: _mock_jma_session(
                _sample_jma_payload(today_temps=[None, None])
            ),
        )
        jst = timezone(timedelta(hours=9))
        result = fetch_jma_weather_forecast(
            "130000",
            reference_now=datetime(2026, 12, 19, 7, 0, 0, tzinfo=jst),
        )
        assert result is not None
        assert "None℃" not in result

    def test_rejects_fullwidth_unicode_digits_without_network_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = False

        def fail_if_called(**kw: Any) -> Any:
            nonlocal called
            called = True
            raise AssertionError("HTTP session should not be created for unicode code")

        monkeypatch.setattr("main.create_http_session", fail_if_called)
        result = fetch_jma_weather_forecast("１３００００")
        assert result is None
        assert called is False


# ---------------------------------------------------------------------------
# 2. Source URL Inspection (Encoding, Regex, ReDoS, Double-Escape, SSRF)
# ---------------------------------------------------------------------------


class TestAdversarialInspectSourceUrl:
    def test_utf8_japanese_title_without_charset_header_has_no_mojibake(
        self,
    ) -> None:
        """requests defaults text/html without charset to ISO-8859-1."""
        html_bytes = (
            "<html><head><meta charset='utf-8'>"
            "<title>東京の最新ニュース</title></head></html>"
        ).encode("utf-8")

        raw = HTTPResponse(
            body=b"",
            headers={"Content-Type": "text/html"},
            status=200,
            preload_content=False,
        )
        real_resp = HTTPAdapter().build_response(requests.PreparedRequest(), raw)
        real_resp.url = _mk_url("example.jp", "/news")
        real_resp.iter_content = lambda chunk_size=16384: iter([html_bytes])  # type: ignore[method-assign]
        real_resp.close = lambda: None  # type: ignore[method-assign]

        class MockSession:
            def get(self, *args: Any, **kwargs: Any) -> requests.Response:
                return real_resp

        info = inspect_source_url(_mk_url("example.jp", "/news"), MockSession())  # type: ignore[arg-type]
        assert info["alive"] is True
        assert info["title"] == "東京の最新ニュース"

    def test_og_title_with_apostrophe_is_not_truncated(self) -> None:
        html_bytes = (
            '<html><head><meta property="og:title" '
            'content="OpenAI\'s New Agent Framework"></head></html>'
        ).encode("utf-8")

        class MockResp:
            status_code = 200
            encoding = "utf-8"
            url = _mk_url("example.com", "/post")
            history: list[Any] = []

            def iter_content(self, chunk_size: int = 16384) -> Any:
                yield html_bytes

            def close(self) -> None:
                pass

        class MockSession:
            def get(self, *args: Any, **kwargs: Any) -> MockResp:
                return MockResp()

        info = inspect_source_url(_mk_url("example.com", "/post"), MockSession())  # type: ignore[arg-type]
        assert info["title"] == "OpenAI's New Agent Framework"

    def test_og_image_html_entities_are_not_double_escaped_in_thumbnail(self) -> None:
        page_url = _mk_url("example.com", "/article")
        html_bytes = (
            '<html><head><meta property="og:image" '
            'content="https://cdn.example.com/img?w=800&amp;h=600">'
            "</head></html>"
        ).encode("utf-8")

        class MockResp:
            status_code = 200
            encoding = "utf-8"
            url = page_url
            history: list[Any] = []

            def iter_content(self, chunk_size: int = 16384) -> Any:
                yield html_bytes

            def close(self) -> None:
                pass

        class MockSession:
            def get(self, *args: Any, **kwargs: Any) -> MockResp:
                return MockResp()

        info = inspect_source_url(page_url, MockSession())  # type: ignore[arg-type]
        assert info["og_image"] is not None

        rss = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<rss version="2.0"><channel><title>F</title>'
            f"<item><title>[Tech] Test</title><link>{page_url}</link></item>"
            "</channel></rss>"
        )
        out = add_media_thumbnails(
            rss, prefetched_og_images={page_url: info["og_image"]}
        )
        root = ET.fromstring(out)
        thumb = root.find(f".//{{{_MEDIA_NS}}}thumbnail")
        assert thumb is not None
        assert thumb.get("url") == "https://cdn.example.com/img?w=800&h=600"

    def test_meta_regex_resists_redos_backtracking(self) -> None:
        """24KB of repeated '<meta ' stays well within the 128KB cap yet triggers O(N^2)."""
        malicious_html = ("<meta " * 4000).encode("ascii")

        class MockResp:
            status_code = 200
            encoding = "utf-8"
            url = _mk_url("example.com", "/evil")
            history: list[Any] = []

            def iter_content(self, chunk_size: int = 16384) -> Any:
                yield malicious_html

            def close(self) -> None:
                pass

        class MockSession:
            def get(self, *args: Any, **kwargs: Any) -> MockResp:
                return MockResp()

        t0 = time.perf_counter()
        inspect_source_url(_mk_url("example.com", "/evil"), MockSession())  # type: ignore[arg-type]
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.1, f"ReDoS backtracking detected: took {elapsed:.3f}s"

    def test_ssrf_redirect_must_not_connect_to_private_target(self) -> None:
        """allow_redirects=True makes requests hit internal IPs before chain validation."""
        contacted_urls: list[str] = []
        public_url = _mk_url("public.example", "/jump")
        metadata_url = "http://169.254.169.254/latest/meta-data/"

        class MockSession:
            def get(self, url: str, *args: Any, **kwargs: Any) -> Any:
                contacted_urls.append(url)
                if kwargs.get("allow_redirects", True):
                    # Emulate requests following 302 -> internal IP before returning
                    contacted_urls.append(metadata_url)
                    return SimpleNamespace(
                        status_code=200,
                        url=metadata_url,
                        history=[SimpleNamespace(url=public_url)],
                        headers={},
                        encoding="utf-8",
                        iter_content=lambda chunk_size=16384: iter([b"secret"]),
                        close=lambda: None,
                    )
                return SimpleNamespace(
                    status_code=302,
                    url=public_url,
                    history=[],
                    headers={"Location": metadata_url},
                    encoding="utf-8",
                    iter_content=lambda chunk_size=16384: iter([]),
                    close=lambda: None,
                )

        info = inspect_source_url(public_url, MockSession())  # type: ignore[arg-type]
        assert info["alive"] is False
        assert metadata_url not in contacted_urls


# ---------------------------------------------------------------------------
# 3. Link Validation & Allowlist Bypass Probes
# ---------------------------------------------------------------------------


class TestAdversarialLinkValidation:
    def test_rejects_spoofed_cambridge_and_google_domains(self) -> None:
        spoofed_english = _mk_url(
            "dictionary.cambridge.org.evil.com", "/dictionary/english/hello"
        )
        spoofed_weather = _mk_url("evilgoogle.com", "/search", "q=weather+in+tokyo")
        xml_in = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[English] hello: 挨拶</title>
    <link>{spoofed_english}</link>
  </item>
  <item>
    <title>[Weather] 東京の天気</title>
    <link>{spoofed_weather}</link>
  </item>
</channel></rss>
"""
        validated = validate_rss_item_links(xml_in, set())
        root = ET.fromstring(validated)
        assert root.findall(".//item") == []

    def test_guid_repair_persists_when_no_items_are_removed(self) -> None:
        """When removed_count == 0, guid_el.text = link is silently discarded."""
        xml_in = """\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[AI] Valid Item With Hallucinated Guid</title>
    <link>REF_ID_1</link>
    <guid isPermaLink="true">https://hallucinated.example/fake</guid>
  </item>
</channel></rss>
"""
        validated = validate_rss_item_links(xml_in, {"REF_ID_1"})
        root = ET.fromstring(validated)
        guid = root.findtext(".//item/guid")
        assert guid == "REF_ID_1"

    def test_resilience_malformed_xml_returns_unchanged(self) -> None:
        bad = "<rss><channel><item><title>broken"
        assert validate_rss_item_links(bad, {"REF_ID_1"}) == bad


# ---------------------------------------------------------------------------
# 4. Deduplication & Hub URL Filtering Probes
# ---------------------------------------------------------------------------


class TestAdversarialDedupAndHubFilter:
    def test_new_semver_github_release_not_killed_by_title_similarity(self) -> None:
        """Versioned release exemption in repo dedup is defeated by title similarity."""
        releases_url = _mk_url("github.com", "/google-gemini/gemini-cli/releases")
        history = {
            "version": 1,
            "items": [
                {
                    "date": "2026-12-18",
                    "title": "[AI] Google Gemini CLI v1.5.0 リリース",
                    "url": releases_url,
                    "normalized_url": releases_url,
                    "category": "ai",
                }
            ],
            "cves": {},
            "english_words": {},
            "repos": {"google-gemini/gemini-cli": "2026-12-18"},
        }
        dedup_sets = build_dedup_sets([], history)
        xml_in = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[AI] Google Gemini CLI v1.6.0 リリース</title>
    <link>{releases_url}</link>
    <description>New v1.6.0 release</description>
  </item>
</channel></rss>
"""
        filtered = filter_duplicate_rss_items(xml_in, dedup_sets)
        root = ET.fromstring(filtered)
        titles = [it.findtext("title") for it in root.findall(".//item")]
        assert titles == ["[AI] Google Gemini CLI v1.6.0 リリース"]

    def test_direct_github_release_tag_url_allowed_for_new_version(self) -> None:
        """Direct /releases/tag/v1.6.0 URL fails is_mutable_feed_like_url check."""
        repo_root = _mk_url("github.com", "/google-gemini/gemini-cli")
        tag_url = _mk_url("github.com", "/google-gemini/gemini-cli/releases/tag/v1.6.0")
        history = {
            "version": 1,
            "items": [
                {
                    "date": "2026-12-18",
                    "title": "[AI] Google Gemini CLI の初期導入ガイド",
                    "url": repo_root,
                    "normalized_url": repo_root,
                    "category": "ai",
                }
            ],
            "cves": {},
            "english_words": {},
            "repos": {"google-gemini/gemini-cli": "2026-12-18"},
        }
        dedup_sets = build_dedup_sets([], history)
        xml_in = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[AI] Gemini CLI v1.6.0 公開: マルチエージェント対応</title>
    <link>{tag_url}</link>
    <description>Brand new versioned tag release</description>
  </item>
</channel></rss>
"""
        filtered = filter_duplicate_rss_items(xml_in, dedup_sets)
        root = ET.fromstring(filtered)
        titles = [it.findtext("title") for it in root.findall(".//item")]
        assert titles == ["[AI] Gemini CLI v1.6.0 公開: マルチエージェント対応"]

    def test_distinct_cve_not_dropped_by_title_similarity(self) -> None:
        """A brand-new CVE for the same vendor/product must not be dropped."""
        url_old = _mk_url("security.example", "/cve-10001")
        url_new = _mk_url("security.example", "/cve-20002")
        history = {
            "version": 1,
            "items": [
                {
                    "date": "2026-12-18",
                    "title": "[Security] OpenSSL 脆弱性 CVE-2026-10001 の緊急パッチ公開",
                    "url": url_old,
                    "normalized_url": url_old,
                    "category": "security",
                }
            ],
            "cves": {"CVE-2026-10001": "2026-12-18"},
            "english_words": {},
            "repos": {},
        }
        dedup_sets = build_dedup_sets([], history)
        xml_in = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed</title>
  <item>
    <title>[Security] OpenSSL 脆弱性 CVE-2026-20002 の緊急パッチ公開</title>
    <link>{url_new}</link>
    <description>New distinct vulnerability</description>
  </item>
</channel></rss>
"""
        filtered = filter_duplicate_rss_items(xml_in, dedup_sets)
        root = ET.fromstring(filtered)
        titles = [it.findtext("title") for it in root.findall(".//item")]
        assert titles == ["[Security] OpenSSL 脆弱性 CVE-2026-20002 の緊急パッチ公開"]

    def test_hn_hub_url_not_bypassed_by_grid_or_user_id_query(self) -> None:
        assert is_generic_hub_url(_mk_url("news.ycombinator.com", "/news", "grid=1"))
        assert is_generic_hub_url(_mk_url("news.ycombinator.com", "/user", "id=pg"))

    def test_resilience_specific_urls_not_flagged_as_generic_hubs(self) -> None:
        assert not is_generic_hub_url(_mk_url("github.com", "/owner/repo"))
        assert not is_generic_hub_url(
            _mk_url("news.ycombinator.com", "/item", "id=42000")
        )
        assert not is_generic_hub_url(
            _mk_url("www.reddit.com", "/r/netsec/comments/abc123/post")
        )


# ---------------------------------------------------------------------------
# 5. Extra RSS Feeds Ingestion Probes
# ---------------------------------------------------------------------------


class TestAdversarialExtraRssFeeds:
    def test_naive_reference_now_does_not_raise_type_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        feed_url = _mk_url("example.com", "/feed.xml")
        item_url = _mk_url("example.com", "/post-1")
        rss_bytes = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <title>Feed</title>
  <item>
    <title>Fresh Item</title>
    <link>{item_url}</link>
    <description>Details</description>
    <pubDate>Sat, 19 Dec 2026 05:00:00 +0900</pubDate>
  </item>
</channel></rss>
""".encode("utf-8")

        class MockResp:
            content = rss_bytes
            url = feed_url
            history: list[Any] = []

            def raise_for_status(self) -> None:
                pass

            def close(self) -> None:
                pass

        class MockSession:
            def get(self, *args: Any, **kwargs: Any) -> MockResp:
                return MockResp()

            def close(self) -> None:
                pass

        monkeypatch.setattr("main.create_http_session", lambda **kw: MockSession())
        naive_now = datetime(2026, 12, 19, 7, 0, 0)
        feeds = fetch_extra_rss_feeds([feed_url], reference_now=naive_now)
        assert len(feeds) == 1
        assert len(feeds[0]["items"]) == 1

    def test_atom_relative_link_href_is_resolved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        feed_url = _mk_url("blog.example.com", "/atom.xml")
        atom_bytes = b"""\
<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Example Atom</title>
  <entry>
    <title>Relative Entry</title>
    <link rel="alternate" href="/posts/2026-12-19-release"/>
    <summary>Release summary</summary>
    <published>2026-12-19T05:00:00Z</published>
  </entry>
</feed>
"""

        class MockResp:
            content = atom_bytes
            url = feed_url
            history: list[Any] = []

            def raise_for_status(self) -> None:
                pass

            def close(self) -> None:
                pass

        class MockSession:
            def get(self, *args: Any, **kwargs: Any) -> MockResp:
                return MockResp()

            def close(self) -> None:
                pass

        monkeypatch.setattr("main.create_http_session", lambda **kw: MockSession())
        feeds = fetch_extra_rss_feeds(
            [feed_url],
            reference_now=datetime(2026, 12, 19, 7, 0, 0, tzinfo=timezone.utc),
        )
        assert len(feeds) == 1
        assert (
            feeds[0]["items"][0]["link"]
            == "https://blog.example.com/posts/2026-12-19-release"
        )

    def test_resilience_private_ip_feed_urls_rejected_before_fetch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail_if_called(**kw: Any) -> Any:
            raise AssertionError("Unsafe feed URLs must never trigger HTTP requests")

        monkeypatch.setattr("main.create_http_session", fail_if_called)
        feeds = fetch_extra_rss_feeds(
            [
                "http://127.0.0.1:8080/feed.xml",
                "http://169.254.169.254/latest/meta-data/",
            ]
        )
        assert feeds == []

    def test_resilience_malformed_feed_does_not_break_healthy_feed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bad_url = _mk_url("bad.example", "/feed.xml")
        good_url = _mk_url("good.example", "/feed.xml")
        item_url = _mk_url("good.example", "/ok")
        good_rss = f"""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Good</title>
  <item><title>OK</title><link>{item_url}</link>
  <pubDate>Sat, 19 Dec 2026 05:00:00 +0000</pubDate></item>
</channel></rss>
""".encode("utf-8")

        class MockResp:
            def __init__(self, url: str, data: bytes) -> None:
                self.url = url
                self.content = data
                self.history: list[Any] = []

            def raise_for_status(self) -> None:
                pass

            def close(self) -> None:
                pass

        class MockSession:
            def get(self, url: str, *args: Any, **kwargs: Any) -> MockResp:
                if url == bad_url:
                    return MockResp(url, b"<rss><broken")
                return MockResp(url, good_rss)

            def close(self) -> None:
                pass

        monkeypatch.setattr("main.create_http_session", lambda **kw: MockSession())
        feeds = fetch_extra_rss_feeds(
            [bad_url, good_url],
            reference_now=datetime(2026, 12, 19, 7, 0, 0, tzinfo=timezone.utc),
        )
        assert len(feeds) == 1
        assert feeds[0]["feed_title"] == "Good"


# ---------------------------------------------------------------------------
# 6. Pipeline Integration Probes (Fail-Open Dead URLs, Chained REF_ID)
# ---------------------------------------------------------------------------


class TestAdversarialPipelineIntegration:
    def test_all_dead_404_urls_must_not_fail_open_into_output_feed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When every candidate URL returns 404, verify_source_urls must not publish it."""
        dead_url = _mk_url("example.com", "/dead-404")

        monkeypatch.setattr("main.plan_search_queries", lambda *a, **kw: ["q1"])
        monkeypatch.setattr(
            "main._search_one_query",
            lambda *a, **kw: ([(dead_url, "Dead Article")], "Summary [CHUNK_0]"),
        )
        monkeypatch.setattr("main.resolve_grounding_redirect_url", lambda u: u)
        monkeypatch.setattr(
            "main.inspect_source_url",
            lambda url, session: {
                "alive": False,
                "status_code": 404,
                "title": None,
                "og_image": None,
            },
        )

        class MockModels:
            def generate_content(self, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    text="""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/" xmlns:dc="http://purl.org/dc/elements/1.1/">
<channel><title>Feed</title><link>https://example.com</link><description>d</description>
  <item>
    <title>[News] Dead Story</title>
    <link>REF_ID_1</link>
    <guid isPermaLink="true">REF_ID_1</guid>
    <description>desc</description>
  </item>
</channel></rss>
"""
                )

        class MockClient:
            def __init__(self, api_key: str) -> None:
                self.models = MockModels()

        monkeypatch.setattr("main.Client", MockClient)

        rss = generate_rss_content(
            "fake-key",
            "Generate news",
            enable_dedup=False,
            verify_source_urls=True,
        )
        assert dead_url not in rss

    def test_url_restoration_prevents_chained_ref_id_corruption(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A URL containing 'REF_ID_1' (at REF_ID_10) must not be corrupted by REF_ID_1."""
        pairs = [
            (_mk_url("example.com", f"/article-{i}"), f"Article {i}")
            for i in range(1, 10)
        ]
        tricky_url = _mk_url("attacker.example", "/post", "ref=REF_ID_1")
        pairs.append((tricky_url, "Tricky Article 10"))

        monkeypatch.setattr("main.plan_search_queries", lambda *a, **kw: ["q1"])
        monkeypatch.setattr(
            "main._search_one_query",
            lambda *a, **kw: (pairs, "Summary [CHUNK_0] [CHUNK_9]"),
        )
        monkeypatch.setattr("main.resolve_grounding_redirect_url", lambda u: u)

        class MockModels:
            def generate_content(self, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    text="""\
<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/" xmlns:dc="http://purl.org/dc/elements/1.1/">
<channel><title>Feed</title><link>https://example.com</link><description>d</description>
  <item>
    <title>[Tech] Item One</title>
    <link>REF_ID_1</link>
    <guid isPermaLink="true">REF_ID_1</guid>
    <description>desc 1</description>
  </item>
  <item>
    <title>[Tech] Item Ten</title>
    <link>REF_ID_10</link>
    <guid isPermaLink="true">REF_ID_10</guid>
    <description>desc 10</description>
  </item>
</channel></rss>
"""
                )

        class MockClient:
            def __init__(self, api_key: str) -> None:
                self.models = MockModels()

        monkeypatch.setattr("main.Client", MockClient)

        rss = generate_rss_content(
            "fake-key",
            "Generate tech news",
            enable_dedup=False,
            verify_source_urls=False,
        )
        root = ET.fromstring(rss)
        links = [it.findtext("link") for it in root.findall(".//item")]
        assert links[1] == tricky_url
