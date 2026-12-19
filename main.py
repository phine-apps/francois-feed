# Copyright (c) 2026 phine-apps
# This software is released under the MIT License.
# http://opensource.org/licenses/mit-license.php

import argparse
import html
import ipaddress
import json
import logging
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
import xml.sax.saxutils
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from datetime import date, datetime, timedelta, timezone
from email.utils import format_datetime, parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any, Callable, TypeVar
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import requests
from dotenv import load_dotenv
from google.genai import Client
from google.genai.errors import APIError
from google.genai.types import GenerateContentResponse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class RSSGenerationError(Exception):
    """Raised when RSS content generation fails for any reason.

    Using a custom exception instead of sys.exit() keeps the generation
    logic independently testable and allows callers to handle errors
    gracefully without coupling to process exit semantics.
    """


# Timeout (seconds) applied to all outbound HTTP requests
_REQUEST_TIMEOUT = 30

# Default Gemini models — all overridable via environment variables.
# GEMINI_SEARCH_MODEL: used for query planning (Step 0) and web search (Step 1).
# GEMINI_GEN_MODEL:    used for RSS XML generation (Step 2).
# GEMINI_MODEL:        legacy single-model override; used as fallback for both above.
_DEFAULT_SEARCH_MODEL = "gemini-3.5-flash-lite"
_DEFAULT_GEN_MODEL = "gemini-3.8-flash"

# Gist filenames and deduplication history defaults
_RSS_FILENAME = "my_rss.xml"
_HISTORY_FILENAME = "history.json"
_HISTORY_VERSION = 1
_HISTORY_ITEM_TTL_DAYS = 14
_HISTORY_CVE_TTL_DAYS = 30
_HISTORY_ENGLISH_TTL_DAYS = 90
_HISTORY_REPO_TTL_DAYS = 14
_HISTORY_MAX_ITEMS = 300
_HISTORY_MAX_ENGLISH_WORDS = 500
_HISTORY_PROMPT_MAX_ITEMS = 80

_TRACKING_QUERY_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "hl",
        "locale",
        "mc_cid",
        "mc_eid",
        "ref",
        "source",
    }
)
_NON_DEDUP_CATEGORIES = frozenset({"weather", "train"})
_NON_REPO_GITHUB_PREFIXES = frozenset(
    {
        "about",
        "explore",
        "features",
        "login",
        "marketplace",
        "orgs",
        "search",
        "settings",
        "signup",
        "sponsors",
        "topics",
        "trending",
        "users",
    }
)

_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
_ENGLISH_TITLE_RE = re.compile(r"\[English\]\s*([A-Za-z][A-Za-z\-']*)", re.IGNORECASE)
_CATEGORY_PREFIX_RE = re.compile(r"^\s*\[([^\]]+)\]")

# RSS media, atom, content, and Dublin Core namespace URIs
_MEDIA_NS = "http://search.yahoo.com/mrss/"
_ATOM_NS = "http://www.w3.org/2005/Atom"
_CONTENT_NS = "http://purl.org/rss/1.0/modules/content/"
_DC_NS = "http://purl.org/dc/elements/1.1/"

_XML_NAMESPACES: dict[str, str] = {
    "media": _MEDIA_NS,
    "atom": _ATOM_NS,
    "content": _CONTENT_NS,
    "dc": _DC_NS,
}
for _prefix, _uri in _XML_NAMESPACES.items():
    ET.register_namespace(_prefix, _uri)

_JST = timezone(timedelta(hours=9))
_META_CHARSET_RE = re.compile(r"charset\s*=\s*[\"']?([A-Za-z0-9._-]+)", re.IGNORECASE)
_TZ_ABBREV_OFFSETS: dict[str, int] = {
    "UTC": 0,
    "GMT": 0,
    "JST": 9,
    "KST": 9,
    "EST": -5,
    "EDT": -4,
    "CST": -6,
    "CDT": -5,
    "MST": -7,
    "MDT": -6,
    "PST": -8,
    "PDT": -7,
}
_SEMVER_RE = re.compile(r"\bv?(\d+\.\d+(?:\.\d+)?)\b", re.IGNORECASE)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._+-]{1,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u30a0-\u30ff]{2,}")
_TITLE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "that",
        "this",
        "new",
        "news",
        "update",
        "updates",
        "release",
        "releases",
        "guide",
        "tool",
        "tools",
        "ai",
        "agent",
        "agents",
        "2025",
        "2026",
        "2027",
    }
)
_DEAD_HTTP_STATUSES = frozenset({404, 410, 451})


class _HTMLMetadataParser(HTMLParser):
    """Linear-time HTML parser for extracting title, og:title, og:image, and twitter:image."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.og_title: str | None = None
        self.og_image: str | None = None
        self.twitter_image: str | None = None
        self._in_title = False
        self._title_parts: list[str] = []

    @property
    def html_title(self) -> str | None:
        joined = "".join(self._title_parts).strip()
        return joined or None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower == "title":
            self._in_title = True
            return
        if tag_lower != "meta":
            return
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs if k}
        content = attr_map.get("content", "")
        if not content:
            return
        prop = attr_map.get("property", "").lower()
        name = attr_map.get("name", "").lower()
        if prop == "og:title" or name == "og:title":
            if self.og_title is None:
                self.og_title = content
        elif prop == "og:image" or name == "og:image":
            if self.og_image is None:
                self.og_image = content
        elif prop == "twitter:image" or name == "twitter:image":
            if self.twitter_image is None:
                self.twitter_image = content

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)


def _parse_html_metadata(html_text: str) -> dict[str, str | None]:
    """Extracts og:title, <title>, og:image, and twitter:image in O(N) time."""
    parser = _HTMLMetadataParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        pass
    return {
        "og_title": parser.og_title,
        "html_title": parser.html_title,
        "og_image": parser.og_image,
        "twitter_image": parser.twitter_image,
    }


def _decode_html_bytes(raw_bytes: bytes, resp: Any) -> str:
    """Decodes HTML bytes without falling into requests' ISO-8859-1 text/html default."""
    headers = getattr(resp, "headers", None) or {}
    content_type = headers.get("Content-Type") or headers.get("content-type") or ""
    if "charset=" in content_type.lower():
        encoding = getattr(resp, "encoding", None) or "utf-8"
        return raw_bytes.decode(encoding, errors="replace")

    resp_enc = getattr(resp, "encoding", None)
    if isinstance(resp_enc, str) and resp_enc.lower() not in (
        "iso-8859-1",
        "latin-1",
        "latin1",
    ):
        return raw_bytes.decode(resp_enc, errors="replace")

    head_ascii = raw_bytes[:4096].decode("ascii", errors="ignore")
    meta_match = _META_CHARSET_RE.search(head_ascii)
    if meta_match:
        try:
            return raw_bytes.decode(meta_match.group(1), errors="replace")
        except LookupError:
            pass

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        apparent = getattr(resp, "apparent_encoding", None) or "utf-8"
        return raw_bytes.decode(apparent, errors="replace")


def create_http_session(
    total_retries: int = 3,
    respect_retry_after_header: bool = True,
    retry_after_max: int = 10,
) -> requests.Session:
    """Creates a requests.Session with automatic retry and exponential backoff.

    Retries up to ``total_retries`` times on transient server errors (5xx) and
    rate limiting (429), with a 1-second base backoff factor between attempts.
    Caps ``Retry-After`` sleeps to ``retry_after_max`` seconds so external rate
    limits cannot stall a run for hours.

    Args:
        total_retries (int): Maximum number of retry attempts. Defaults to 3.
        respect_retry_after_header (bool): Whether to honor Retry-After headers.
            Defaults to True.
        retry_after_max (int): Maximum seconds to sleep for Retry-After headers.
            Defaults to 10.

    Returns:
        requests.Session: A configured session ready for use.
    """
    session = requests.Session()
    retry = Retry(
        total=total_retries,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "PATCH"],
        raise_on_status=False,
        respect_retry_after_header=respect_retry_after_header,
        retry_after_max=retry_after_max,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# Load environment variables from .env file
load_dotenv()

# Apply timezone from environment if configured
if hasattr(time, "tzset") and "TZ" in os.environ:
    time.tzset()


def is_safe_url(url: str) -> bool:
    """Validates that a URL is a safe public HTTP/HTTPS URL, mitigating SSRF risks.

    Rejects non-HTTP(S) schemes, localhost, private/loopback/link-local IP addresses,
    and internal domain names.

    Args:
        url (str): The URL to check.

    Returns:
        bool: True if safe, False otherwise.
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in ("http", "https"):
            return False
        host = parsed.hostname
        if not host:
            return False
        host_lower = host.lower()
        if host_lower in (
            "localhost",
            "metadata.google.internal",
        ) or host_lower.endswith((".local", ".internal", ".localhost")):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_unspecified
            ):
                return False
        except ValueError:
            pass
        return True
    except Exception:
        return False


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


T = TypeVar("T")


def execute_with_retry(
    func: Callable[..., T],
    *args: Any,
    max_retries: int = 5,
    initial_backoff: float = 2.0,
    backoff_factor: float = 2.0,
    **kwargs: Any,
) -> T:
    """Executes a function (usually a Gemini API call) with exponential backoff on transient errors (429, 503, 5xx, etc.).

    Args:
        func: The callable to run.
        max_retries (int): Maximum number of attempts.
        initial_backoff (float): The initial delay in seconds.
        backoff_factor (float): Multiplier applied to the backoff delay.
        *args, **kwargs: Arguments passed to the function.

    Returns:
        The return value of func.
    """
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            is_transient = False
            if isinstance(e, APIError):
                if e.code in (429, 500, 502, 503, 504):
                    is_transient = True
                elif getattr(e, "status", None) in (
                    "RESOURCE_EXHAUSTED",
                    "UNAVAILABLE",
                    "INTERNAL",
                    "DEADLINE_EXCEEDED",
                ):
                    is_transient = True
            if not is_transient:
                err_msg = str(e).lower()
                transient_keywords = (
                    "429",
                    "503",
                    "500",
                    "502",
                    "504",
                    "resource_exhausted",
                    "quota",
                    "unavailable",
                    "high demand",
                    "internal server error",
                    "temporarily unavailable",
                )
                if any(kw in err_msg for kw in transient_keywords):
                    is_transient = True

            if is_transient and attempt < max_retries - 1:
                sleep_time = (
                    initial_backoff * (backoff_factor**attempt)
                ) + random.uniform(0, 1.0)
                logger.warning(
                    f"Gemini API transient error encountered. "
                    f"Retrying in {sleep_time:.2f} seconds (attempt {attempt + 1}/{max_retries}). Error: {e}"
                )
                time.sleep(sleep_time)
            else:
                raise e

    raise RuntimeError("Unreachable")


def normalize_url(url: str) -> str:
    """Normalizes a URL for deduplication by stripping tracking params, fragments, and trailing slashes."""
    stripped = (url or "").strip()
    if not stripped:
        return ""
    try:
        parsed = urlparse(stripped)
        if not parsed.scheme or not parsed.netloc:
            return stripped
        filtered_params = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if not k.lower().startswith("utm_")
            and k.lower() not in _TRACKING_QUERY_PARAMS
        ]
        filtered_params.sort()
        path = parsed.path.rstrip("/") if parsed.path != "/" else "/"
        return urlunparse(
            (
                parsed.scheme.lower(),
                parsed.netloc.lower(),
                path,
                parsed.params,
                urlencode(filtered_params),
                "",
            )
        )
    except Exception:
        return stripped


def _host_matches_domain(host: str, domain: str) -> bool:
    """Returns True if host equals domain or is a subdomain of domain."""
    return host == domain or host.endswith(f".{domain}")


def _is_github_release_url(url: str) -> bool:
    """Returns True for GitHub repository releases listing or tag release URLs."""
    try:
        parsed = urlparse((url or "").strip())
        host = (parsed.hostname or "").lower()
        path = parsed.path.rstrip("/").lower()
        if host not in ("github.com", "www.github.com"):
            return False
        return path.endswith("/releases") or "/releases/tag/" in path
    except Exception:
        return False


def is_mutable_feed_like_url(url: str) -> bool:
    """Returns True for URLs whose content updates over time at a fixed address."""
    try:
        parsed = urlparse((url or "").strip())
        host = (parsed.hostname or "").lower()
        path = parsed.path.rstrip("/").lower()
        if _host_matches_domain(host, "google.com") and path == "/search":
            return True
        if host in ("github.com", "www.github.com") and path.endswith("/releases"):
            return True
        if _host_matches_domain(host, "releasebot.io") and "/updates" in path:
            return True
        if _host_matches_domain(host, "wikipedia.org") and "/wiki/portal:" in path:
            return True
        return False
    except Exception:
        return False


def is_generic_hub_url(url: str) -> bool:
    """Returns True for generic index/topic/listing pages rather than specific articles or repos."""
    try:
        parsed = urlparse((url or "").strip())
        host = (parsed.hostname or "").lower()
        path = parsed.path.rstrip("/").lower()
        if host in ("github.com", "www.github.com"):
            if (
                path in ("", "/trending", "/explore", "/search", "/topics")
                or path.startswith("/trending/")
                or path.startswith("/topics/")
            ):
                return True
        if host == "news.ycombinator.com":
            query_keys = {
                k.lower() for k, _ in parse_qsl(parsed.query, keep_blank_values=True)
            }
            if path != "/item" or "id" not in query_keys:
                return True
        if host in ("reddit.com", "www.reddit.com", "old.reddit.com"):
            if re.fullmatch(r"/r/[^/]+(?:/(?:hot|new|top|rising))?", path):
                return True
        return False
    except Exception:
        return False


def _extract_title_tokens(title: str) -> set[str]:
    """Extracts normalized ASCII words and Kanji/Katakana bigrams for title similarity."""
    cleaned = _CATEGORY_PREFIX_RE.sub("", title or "").strip().lower()
    tokens: set[str] = set()
    for word in _ASCII_TOKEN_RE.findall(cleaned):
        if word not in _TITLE_STOPWORDS:
            tokens.add(word)
    for run in _CJK_RUN_RE.findall(cleaned):
        if len(run) == 2:
            tokens.add(run)
        else:
            for idx in range(len(run) - 1):
                tokens.add(run[idx : idx + 2])
    return tokens


def _compute_title_similarity(title_a: str, title_b: str) -> float:
    """Computes Sørensen-Dice similarity between two item titles."""
    tokens_a = _extract_title_tokens(title_a)
    tokens_b = _extract_title_tokens(title_b)
    if len(tokens_a) < 3 or len(tokens_b) < 3:
        return 0.0
    overlap = len(tokens_a & tokens_b)
    if overlap < 2:
        return 0.0
    return (2.0 * overlap) / (len(tokens_a) + len(tokens_b))


def extract_category(title: str) -> str:
    """Extracts the leading bracketed category name (lowercased) from an item title."""
    match = _CATEGORY_PREFIX_RE.match(title or "")
    return match.group(1).strip().lower() if match else ""


def extract_cves(text: str) -> list[str]:
    """Extracts unique uppercase CVE identifiers from text in appearance order."""
    if not text:
        return []
    seen: set[str] = set()
    cves: list[str] = []
    for match in _CVE_RE.findall(text):
        normalized = match.upper()
        if normalized not in seen:
            seen.add(normalized)
            cves.append(normalized)
    return cves


def extract_english_word(title: str, link: str = "") -> str | None:
    """Extracts the vocabulary word (lowercased) from an [English] item title or dictionary link."""
    match = _ENGLISH_TITLE_RE.search(title or "")
    if match:
        return match.group(1).lower()
    if link:
        try:
            parsed = urlparse(link.strip())
            host = (parsed.hostname or "").lower()
            if (
                host == "dictionary.cambridge.org"
                and "/dictionary/english/" in parsed.path
            ):
                word = parsed.path.rstrip("/").split("/")[-1].strip().lower()
                if word and re.fullmatch(r"[a-z][a-z\-']*", word):
                    return word
        except Exception:
            pass
    return None


def extract_github_repo(url: str) -> str | None:
    """Extracts 'owner/repo' (lowercased) from a GitHub repository URL if applicable."""
    try:
        parsed = urlparse((url or "").strip())
        host = (parsed.hostname or "").lower()
        if host not in ("github.com", "www.github.com"):
            return None
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            return None
        owner, repo = parts[0].lower(), parts[1].lower()
        if owner in _NON_REPO_GITHUB_PREFIXES:
            return None
        if repo.endswith(".git"):
            repo = repo[:-4]
        if not owner or not repo:
            return None
        return f"{owner}/{repo}"
    except Exception:
        return None


def create_empty_history() -> dict[str, Any]:
    """Creates an empty deduplication history structure."""
    return {
        "version": _HISTORY_VERSION,
        "updated_at": "",
        "items": [],
        "cves": {},
        "english_words": {},
        "repos": {},
    }


def parse_history_json(raw_json: str | None) -> dict[str, Any]:
    """Parses history.json safely, falling back to an empty history on errors."""
    history = create_empty_history()
    if not raw_json or not raw_json.strip():
        return history
    try:
        data = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError) as e:
        logger.warning(f"Failed to parse deduplication history JSON: {e}")
        return history

    if not isinstance(data, dict):
        return history

    raw_items = data.get("items")
    if isinstance(raw_items, list):
        valid_items: list[dict[str, str]] = []
        for entry in raw_items:
            if isinstance(entry, dict) and isinstance(entry.get("title"), str):
                valid_items.append(
                    {
                        "date": str(entry.get("date", "")),
                        "title": entry["title"],
                        "url": str(entry.get("url", "")),
                        "normalized_url": str(
                            entry.get("normalized_url")
                            or normalize_url(str(entry.get("url", "")))
                        ),
                        "category": str(entry.get("category", "")),
                    }
                )
        history["items"] = valid_items

    for dict_key in ("cves", "english_words", "repos"):
        raw_map = data.get(dict_key)
        if isinstance(raw_map, dict):
            history[dict_key] = {
                str(k): str(v)
                for k, v in raw_map.items()
                if isinstance(k, str) and isinstance(v, str)
            }

    if isinstance(data.get("updated_at"), str):
        history["updated_at"] = data["updated_at"]
    return history


def _parse_iso_date(date_str: str) -> date | None:
    try:
        return date.fromisoformat((date_str or "")[:10])
    except ValueError:
        return None


def prune_history(
    history: dict[str, Any],
    reference_date: date | None = None,
) -> dict[str, Any]:
    """Removes expired entries from the deduplication history according to per-type TTLs."""
    ref = reference_date or datetime.now().date()
    item_cutoff = ref - timedelta(days=_HISTORY_ITEM_TTL_DAYS)
    cve_cutoff = ref - timedelta(days=_HISTORY_CVE_TTL_DAYS)
    english_cutoff = ref - timedelta(days=_HISTORY_ENGLISH_TTL_DAYS)
    repo_cutoff = ref - timedelta(days=_HISTORY_REPO_TTL_DAYS)

    pruned_items: list[dict[str, str]] = []
    seen_norm_urls: set[str] = set()
    for entry in reversed(history.get("items", [])):
        entry_date = _parse_iso_date(entry.get("date", ""))
        if entry_date is not None and entry_date < item_cutoff:
            continue
        norm_url = entry.get("normalized_url") or normalize_url(entry.get("url", ""))
        dedup_key = norm_url or entry.get("title", "").strip()
        if dedup_key and dedup_key in seen_norm_urls:
            continue
        if dedup_key:
            seen_norm_urls.add(dedup_key)
        pruned_items.append(entry)
    pruned_items.reverse()
    if len(pruned_items) > _HISTORY_MAX_ITEMS:
        pruned_items = pruned_items[-_HISTORY_MAX_ITEMS:]

    def _prune_map(
        raw_map: dict[str, str], cutoff: date, max_len: int | None = None
    ) -> dict[str, str]:
        kept = [
            (k, v)
            for k, v in raw_map.items()
            if (d := _parse_iso_date(v)) is None or d >= cutoff
        ]
        if max_len is not None and len(kept) > max_len:
            kept.sort(key=lambda kv: kv[1])
            kept = kept[-max_len:]
        return dict(kept)

    return {
        "version": _HISTORY_VERSION,
        "updated_at": history.get("updated_at", ""),
        "items": pruned_items,
        "cves": _prune_map(history.get("cves", {}), cve_cutoff),
        "english_words": _prune_map(
            history.get("english_words", {}),
            english_cutoff,
            max_len=_HISTORY_MAX_ENGLISH_WORDS,
        ),
        "repos": _prune_map(history.get("repos", {}), repo_cutoff),
    }


def _parse_rss_pubdate_date(pubdate_str: str) -> date | None:
    """Parses an RFC 822/2822 RSS <pubDate> string into its calendar date."""
    if not pubdate_str or not pubdate_str.strip():
        return None
    try:
        dt = parsedate_to_datetime(pubdate_str.strip())
    except (TypeError, ValueError):
        return None
    return dt.date()


def extract_items_with_details(rss_content: str) -> list[dict[str, str]]:
    """Parses RSS XML and extracts title, link, description, and pubDate for each <item>."""
    if not rss_content:
        return []
    try:
        root = ET.fromstring(rss_content)
        items: list[dict[str, str]] = []
        for item in root.findall(".//item"):
            title_el = item.find("title")
            link_el = item.find("link")
            desc_el = item.find("description")
            pub_el = item.find("pubDate")
            if title_el is not None and link_el is not None:
                items.append(
                    {
                        "title": title_el.text or "",
                        "link": link_el.text or "",
                        "description": (desc_el.text or "")
                        if desc_el is not None
                        else "",
                        "pubDate": (pub_el.text or "").strip()
                        if pub_el is not None
                        else "",
                    }
                )
        return items
    except ET.ParseError as e:
        logger.warning(f"Failed to parse RSS content for item extraction: {e}")
        return []


def update_history_from_rss(
    history: dict[str, Any] | None,
    rss_content: str,
    current_date_str: str | None = None,
    use_item_pubdate: bool = False,
) -> dict[str, Any]:
    """Updates deduplication history with items, CVEs, English words, and repos from RSS XML."""
    base = (
        parse_history_json(json.dumps(history)) if history else create_empty_history()
    )
    local_now = datetime.now().astimezone()
    today_str = current_date_str or local_now.strftime("%Y-%m-%d")
    ref_date = _parse_iso_date(today_str) or local_now.date()
    min_seed_date = ref_date - timedelta(days=_HISTORY_ITEM_TTL_DAYS)
    items: list[dict[str, str]] = list(base.get("items", []))
    cves: dict[str, str] = dict(base.get("cves", {}))
    english_words: dict[str, str] = dict(base.get("english_words", {}))
    repos: dict[str, str] = dict(base.get("repos", {}))

    for entry in extract_items_with_details(rss_content):
        title = entry["title"].strip()
        link = entry["link"].strip()
        desc = entry["description"].strip()
        cat = extract_category(title)

        if cat in _NON_DEDUP_CATEGORIES:
            continue

        item_date_str = today_str
        if use_item_pubdate:
            parsed_date = _parse_rss_pubdate_date(entry.get("pubDate", ""))
            if parsed_date is not None and min_seed_date <= parsed_date <= ref_date:
                item_date_str = parsed_date.isoformat()

        norm_url = normalize_url(link)
        if title or norm_url:
            items.append(
                {
                    "date": item_date_str,
                    "title": title,
                    "url": link,
                    "normalized_url": norm_url,
                    "category": cat,
                }
            )

        for cve in extract_cves(f"{title} {desc} {link}"):
            cves[cve] = item_date_str

        eng_word = extract_english_word(title, link)
        if eng_word:
            english_words[eng_word] = item_date_str

        repo = extract_github_repo(link)
        if repo:
            repos[repo] = item_date_str

    updated = {
        "version": _HISTORY_VERSION,
        "updated_at": local_now.isoformat(timespec="seconds"),
        "items": items,
        "cves": cves,
        "english_words": english_words,
        "repos": repos,
    }
    return prune_history(updated, reference_date=ref_date)


def build_dedup_sets(
    previous_items: list[dict[str, str]] | None,
    history: dict[str, Any] | None,
) -> dict[str, Any]:
    """Builds fast lookup sets and prompt summary lists from previous items and history."""
    blocked_urls: set[str] = set()
    blocked_cves: set[str] = set()
    blocked_english_words: set[str] = set()
    blocked_repos: set[str] = set()
    recent_items: list[dict[str, str]] = []
    seen_recent_keys: set[str] = set()

    if history:
        blocked_cves.update(k.upper() for k in history.get("cves", {}))
        blocked_english_words.update(
            k.lower() for k in history.get("english_words", {})
        )
        blocked_repos.update(k.lower() for k in history.get("repos", {}))
        for entry in reversed(history.get("items", [])):
            title = (entry.get("title") or "").strip()
            url = (entry.get("url") or "").strip()
            norm_url = (entry.get("normalized_url") or normalize_url(url)).strip()
            cat = (entry.get("category") or extract_category(title)).lower()
            if cat in _NON_DEDUP_CATEGORIES:
                continue
            if norm_url and not is_mutable_feed_like_url(norm_url):
                blocked_urls.add(norm_url)
            for cve in extract_cves(f"{title} {url}"):
                blocked_cves.add(cve)
            eng = extract_english_word(title, url)
            if eng:
                blocked_english_words.add(eng)
            repo = extract_github_repo(url)
            if repo:
                blocked_repos.add(repo)
            key = norm_url or title
            if key and key not in seen_recent_keys:
                seen_recent_keys.add(key)
                recent_items.append(
                    {
                        "date": entry.get("date", ""),
                        "title": title,
                        "link": url,
                    }
                )

    for prev in previous_items or []:
        title = (prev.get("title") or "").strip()
        url = (prev.get("link") or "").strip()
        cat = extract_category(title)
        if cat in _NON_DEDUP_CATEGORIES:
            continue
        norm_url = normalize_url(url)
        if norm_url and not is_mutable_feed_like_url(norm_url):
            blocked_urls.add(norm_url)
        for cve in extract_cves(f"{title} {url}"):
            blocked_cves.add(cve)
        eng = extract_english_word(title, url)
        if eng:
            blocked_english_words.add(eng)
        repo = extract_github_repo(url)
        if repo:
            blocked_repos.add(repo)
        key = norm_url or title
        if key and key not in seen_recent_keys:
            seen_recent_keys.add(key)
            recent_items.append({"date": "", "title": title, "link": url})

    return {
        "blocked_urls": blocked_urls,
        "blocked_cves": blocked_cves,
        "blocked_english_words": blocked_english_words,
        "blocked_repos": blocked_repos,
        "recent_items": recent_items[:_HISTORY_PROMPT_MAX_ITEMS],
    }


def filter_duplicate_rss_items(
    xml_content: str,
    dedup_sets: dict[str, Any],
) -> str:
    """Step 3 safety-net filter removing items matching blocked URLs, CVEs, repos, English words, or similar titles."""
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return xml_content

    channel = root.find("channel")
    if channel is None:
        return xml_content

    blocked_urls: set[str] = set(dedup_sets.get("blocked_urls", set()))
    blocked_cves: set[str] = set(dedup_sets.get("blocked_cves", set()))
    blocked_words: set[str] = set(dedup_sets.get("blocked_english_words", set()))
    blocked_repos: set[str] = set(dedup_sets.get("blocked_repos", set()))
    recent_titles: list[tuple[str, str]] = [
        (extract_category(it.get("title", "")), (it.get("title") or "").strip())
        for it in dedup_sets.get("recent_items", [])
        if (it.get("title") or "").strip()
    ]

    seen_urls_in_batch: set[str] = set()
    seen_cves_in_batch: set[str] = set()
    seen_words_in_batch: set[str] = set()
    seen_repos_in_batch: set[str] = set()
    seen_titles_in_batch: list[tuple[str, str]] = []

    removed_count = 0
    for item in list(channel.findall("item")):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        desc = (item.findtext("description") or "").strip()
        cat = extract_category(title)

        if cat in _NON_DEDUP_CATEGORIES:
            continue

        reason: str | None = None
        item_cves = extract_cves(f"{title} {desc} {link}")
        matched_cves = [
            c for c in item_cves if c in blocked_cves or c in seen_cves_in_batch
        ]
        if matched_cves:
            reason = f"duplicate CVE {', '.join(matched_cves)}"

        eng_word = extract_english_word(title, link)
        if (
            not reason
            and eng_word
            and (eng_word in blocked_words or eng_word in seen_words_in_batch)
        ):
            reason = f"duplicate English word '{eng_word}'"

        norm_url = normalize_url(link)
        if (
            not reason
            and norm_url
            and not is_mutable_feed_like_url(norm_url)
            and (norm_url in blocked_urls or norm_url in seen_urls_in_batch)
        ):
            reason = f"duplicate URL '{norm_url}'"

        repo = extract_github_repo(link)
        item_semvers = {m.lower() for m in _SEMVER_RE.findall(title)}
        is_versioned_release = bool(
            repo and _is_github_release_url(norm_url) and item_semvers
        )
        if not reason and repo:
            if repo in seen_repos_in_batch or (
                repo in blocked_repos and not is_versioned_release
            ):
                reason = f"duplicate GitHub repo '{repo}'"

        if not reason and title and cat != "english":
            item_cve_set = set(item_cves)
            for prev_cat, prev_title in recent_titles + seen_titles_in_batch:
                if item_cve_set:
                    prev_cves = set(extract_cves(prev_title))
                    if prev_cves and prev_cves.isdisjoint(item_cve_set):
                        continue
                if is_versioned_release:
                    prev_semvers = {m.lower() for m in _SEMVER_RE.findall(prev_title)}
                    if not prev_semvers or prev_semvers.isdisjoint(item_semvers):
                        continue
                threshold = 0.45 if (cat and cat == prev_cat) else 0.55
                sim = _compute_title_similarity(title, prev_title)
                if sim >= threshold:
                    reason = f"similar title ({sim:.2f}) to '{prev_title[:50]}'"
                    break

        if reason:
            logger.info(f"Step 3 dedup filter removed item '{title[:60]}': {reason}")
            channel.remove(item)
            removed_count += 1
            continue

        if norm_url and not is_mutable_feed_like_url(norm_url):
            seen_urls_in_batch.add(norm_url)
        seen_cves_in_batch.update(item_cves)
        if eng_word:
            seen_words_in_batch.add(eng_word)
        if repo:
            seen_repos_in_batch.add(repo)
        if title:
            seen_titles_in_batch.append((cat, title))

    if removed_count == 0:
        return xml_content

    serialized = ET.tostring(root, encoding="unicode")
    serialized = ensure_xml_namespaces(serialized)
    if not serialized.startswith("<?xml"):
        serialized = '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized
    return serialized


def _history_filepath_for(rss_filepath: str) -> str:
    return f"{rss_filepath}.history.json"


def save_history_to_file(history: dict[str, Any], rss_filepath: str) -> None:
    """Saves deduplication history to a sidecar JSON file next to the local RSS output."""
    history_path = _history_filepath_for(rss_filepath)
    try:
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        logger.info(f"Successfully wrote deduplication history to {history_path}")
    except OSError as e:
        logger.warning(f"Failed to write deduplication history to {history_path}: {e}")


def update_gist(
    gist_id: str,
    content: str,
    extra_files: dict[str, str] | None = None,
) -> None:
    """Updates a GitHub Gist with the provided RSS content and optional extra files.

    This function updates the specified Gist with the new content provided.
    It requires the `GH_TOKEN` environment variable to be set.

    Args:
        gist_id (str): The ID of the Gist to update.
        content (str): The new content to write to the Gist.
        extra_files (dict[str, str] | None): Optional mapping of additional
            filenames to contents to update in the same Gist commit.

    Raises:
        SystemExit: If the GH_TOKEN environment variable is not set or if the request fails.
    """
    token = os.environ.get("GH_TOKEN")
    if not token:
        logger.error("GH_TOKEN environment variable is not set.")
        sys.exit(1)

    headers = {"Authorization": f"token {token}"}
    files_payload: dict[str, dict[str, str]] = {_RSS_FILENAME: {"content": content}}
    if extra_files:
        for fname, fcontent in extra_files.items():
            files_payload[fname] = {"content": fcontent}
    data = {"files": files_payload}

    session = create_http_session()
    try:
        response = session.patch(
            f"https://api.github.com/gists/{gist_id}",
            headers=headers,
            json=data,
            timeout=_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        logger.info("Successfully updated Gist")
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to update Gist: {e}")
        if hasattr(e, "response") and e.response is not None:
            logger.error(f"Response content: {e.response.text}")
        sys.exit(1)
    finally:
        if hasattr(session, "close"):
            session.close()


def _fetch_gist_files(gist_id: str) -> dict[str, str]:
    """Fetches file contents from a GitHub Gist as a filename-to-content mapping."""
    token = os.environ.get("GH_TOKEN")
    if not token:
        logger.warning("GH_TOKEN not set, cannot fetch previous Gist content.")
        return {}

    headers = {"Authorization": f"token {token}"}
    session = create_http_session()
    try:
        response = session.get(
            f"https://api.github.com/gists/{gist_id}",
            headers=headers,
            timeout=_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        gist_data = response.json()
        raw_files = gist_data.get("files", {})
        result: dict[str, str] = {}
        if isinstance(raw_files, dict):
            for fname, meta in raw_files.items():
                if isinstance(meta, dict) and isinstance(meta.get("content"), str):
                    result[fname] = meta["content"]
        return result
    except requests.exceptions.RequestException as e:
        logger.warning(f"Failed to fetch previous Gist content: {e}")
        return {}
    finally:
        if hasattr(session, "close"):
            session.close()


def get_previous_feed_state(
    gist_id: str | None,
    filepath: str | None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Retrieves both previous RSS XML and deduplication history from a Gist or local files."""
    if gist_id:
        files = _fetch_gist_files(gist_id)
        rss_content = files.get(_RSS_FILENAME)
        raw_history = files.get(_HISTORY_FILENAME)
        history = parse_history_json(raw_history) if raw_history is not None else None
        return rss_content, history

    rss_content: str | None = None
    history: dict[str, Any] | None = None
    if filepath and os.path.exists(filepath):
        try:
            with open(filepath, encoding="utf-8") as f:
                rss_content = f.read()
        except OSError as e:
            logger.warning(f"Failed to read previous RSS from file: {e}")

    if filepath:
        history_path = _history_filepath_for(filepath)
        if os.path.exists(history_path):
            try:
                with open(history_path, encoding="utf-8") as f:
                    history = parse_history_json(f.read())
            except OSError as e:
                logger.warning(f"Failed to read deduplication history from file: {e}")

    return rss_content, history


def get_previous_rss_content(gist_id: str | None, filepath: str | None) -> str | None:
    """Retrieves the previous RSS content from a Gist or a local file.

    Args:
        gist_id (str | None): The ID of the Gist to fetch from.
        filepath (str | None): The path to the local file to read from.

    Returns:
        str | None: The RSS content if successfully retrieved, None otherwise.
    """
    rss_content, _ = get_previous_feed_state(gist_id, filepath)
    return rss_content


def extract_previous_items(rss_content: str) -> list[dict[str, str]]:
    """Parses an RSS XML string and extracts item titles and links.

    Args:
        rss_content (str): The RSS XML content to parse.

    Returns:
        list[dict[str, str]]: A list of dictionaries, each containing 'title' and 'link'.
    """
    return [
        {"title": entry["title"], "link": entry["link"]}
        for entry in extract_items_with_details(rss_content)
    ]


def _filter_search_sources(
    unique_pairs: list[tuple[str, str]],
    resolved_pairs: list[tuple[str, str]],
    dedup_sets: dict[str, Any],
) -> tuple[list[tuple[tuple[str, str], tuple[str, str]]], set[str]]:
    """Filters out search sources that match blocked URLs or blocked CVEs.

    Falls back to keeping all sources if filtering would leave zero sources.
    """
    blocked_urls: set[str] = dedup_sets.get("blocked_urls", set())
    blocked_cves: set[str] = dedup_sets.get("blocked_cves", set())
    if not blocked_urls and not blocked_cves:
        return list(zip(unique_pairs, resolved_pairs)), set()

    kept: list[tuple[tuple[str, str], tuple[str, str]]] = []
    filtered_raw_urls: set[str] = set()
    for orig_pair, resolved_pair in zip(unique_pairs, resolved_pairs):
        orig_url, _ = orig_pair
        resolved_url, resolved_title = resolved_pair
        norm_url = normalize_url(resolved_url)

        matched_cve = next(
            (
                cve
                for cve in extract_cves(f"{resolved_title} {resolved_url}")
                if cve in blocked_cves
            ),
            None,
        )
        url_blocked = (
            bool(norm_url)
            and not is_mutable_feed_like_url(norm_url)
            and norm_url in blocked_urls
        )

        if matched_cve or url_blocked:
            reason = f"CVE {matched_cve}" if matched_cve else f"URL {norm_url}"
            logger.info(
                f"Step 1 dedup filter excluded source '{resolved_title[:60]}' ({reason})."
            )
            filtered_raw_urls.add(orig_url)
            filtered_raw_urls.add(resolved_url)
            continue

        kept.append((orig_pair, resolved_pair))

    if not kept and unique_pairs:
        logger.warning(
            "All search sources matched deduplication history; keeping unfiltered sources for Step 2."
        )
        return list(zip(unique_pairs, resolved_pairs)), set()

    return kept, filtered_raw_urls


def _build_dedup_instruction(dedup_sets: dict[str, Any]) -> str:
    """Builds the structured deduplication prompt block from recent items and blocklists."""
    recent_items: list[dict[str, str]] = dedup_sets.get("recent_items", [])
    blocked_cves: set[str] = dedup_sets.get("blocked_cves", set())
    blocked_words: set[str] = dedup_sets.get("blocked_english_words", set())
    blocked_repos: set[str] = dedup_sets.get("blocked_repos", set())

    if (
        not recent_items
        and not blocked_cves
        and not blocked_words
        and not blocked_repos
    ):
        return ""

    sections: list[str] = [
        "\n### Deduplication Rules (System-Provided)",
        "The following history is provided automatically by the system. "
        "Do NOT repeat previously covered stories, CVEs, or English vocabulary words:",
    ]

    if recent_items:
        lines = []
        for item in recent_items:
            date_prefix = f"[{item['date']}] " if item.get("date") else ""
            lines.append(
                f"- {date_prefix}Title: {item['title']}\n  Link: {item['link']}"
            )
        sections.append("#### Recently Published Items:\n" + "\n".join(lines))

    if blocked_cves:
        cve_list = ", ".join(sorted(blocked_cves))
        sections.append(
            "#### Blocked CVEs (Last 30 Days — NEVER cover these even from another news source):\n"
            + cve_list
        )

    if blocked_words:
        word_list = ", ".join(sorted(blocked_words))
        sections.append(
            "#### Blocked English Words (Last 90 Days — NEVER select these words or their derivatives):\n"
            + word_list
        )

    if blocked_repos:
        repo_list = ", ".join(sorted(blocked_repos))
        sections.append(
            "#### Recently Covered GitHub Repositories (Last 14 Days — SKIP unless a brand-new version release is confirmed):\n"
            + repo_list
        )

    sections.append(
        "Rules:\n"
        "1. If a story in the current context describes the SAME event or CVE as "
        "an item or Blocked CVE above, SKIP it even if the headline or source differs.\n"
        "2. Any segment marked [ALREADY_COVERED_SKIP] in the Search Context refers to an "
        "already-published source; SKIP it completely and NEVER assign another REF_ID to it.\n"
        "3. If a mutable release/changelog URL now announces a genuinely NEW version number "
        "not covered before, you MAY include it as a new entry.\n"
    )
    return "\n\n".join(sections) + "\n"


def plan_search_queries(
    client: Client,
    instruction: str,
    model: str,
    current_date: str | None = None,
    has_live_weather: bool = False,
    recent_topics: list[str] | None = None,
) -> list[str]:
    """Step 0: Uses an LLM to derive targeted search queries from the RSS instruction.

    Reads the RSS_CONFIG_PROMPT and generates a small set of focused Google
    search queries — one per content category. This allows the search phase
    (Step 1) to run category-specific sequential searches rather than a single
    broad query, and automatically adapts when the prompt changes.

    Args:
        client (Client): Authenticated Gemini API client.
        instruction (str): The RSS configuration prompt (RSS_CONFIG_PROMPT).
        model (str): The Gemini model to use for planning.
        current_date (str | None): Optional ISO date string for recency context.
        has_live_weather (bool): If True, skip generating a weather search query.
        recent_topics (list[str] | None): Recent item titles to encourage query diversity.

    Returns:
        list[str]: A list of 5-8 search query strings. Returns [] on failure.
    """
    date_str = current_date or datetime.now().strftime("%Y-%m-%d")
    weather_rule = (
        "- Live weather data is already fetched directly from the official API, "
        "so do NOT generate a weather search query.\n"
        if has_live_weather
        else ""
    )
    diversity_block = ""
    if recent_topics:
        sample = "\n".join(f"- {t}" for t in recent_topics[:25])
        diversity_block = (
            "\nRecently covered topics (avoid narrow queries that only resurface "
            "the exact same sub-themes; diversify angles and keywords):\n"
            f"{sample}\n"
        )
    planning_prompt = (
        "You are a search query planner for an RSS feed generator.\n"
        f"Current date: {date_str}.\n"
        "Read the RSS configuration below and produce 5 to 8 specific Google "
        "search queries that together cover every required content category.\n"
        "Rules:\n"
        "- Output ONLY a valid JSON array of strings. No explanation, no markdown.\n"
        "- Each query must be concrete and targeted (include site: filters where helpful).\n"
        "- English queries are preferred for global tech/security/news; Japanese is fine for local Japan topics.\n"
        "- Vocabulary / word-of-the-day categories do NOT need a search query "
        "(the model generates them from its own knowledge).\n"
        f"{weather_rule}"
        f"{diversity_block}\n"
        f"RSS Configuration:\n{instruction}"
    )
    try:
        response: GenerateContentResponse = execute_with_retry(
            client.models.generate_content,
            model=model,
            contents=planning_prompt,
        )
        text = (response.text or "").strip()
        # Strip accidental markdown fences
        text = re.sub(r"```(?:json)?\n?|```", "", text).strip()
        # Resiliently extract JSON array if wrapped in explanatory text
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and start < end:
            text = text[start : end + 1]
        queries: list[str] = json.loads(text)
        if not isinstance(queries, list) or not all(
            isinstance(q, str) for q in queries
        ):
            raise ValueError("Parsed result is not a list of strings.")
        logger.info(f"Step 0: planned {len(queries)} search queries.")
        return queries
    except Exception as e:
        logger.warning(
            f"Step 0 query planning failed ({e}); will fall back to single search."
        )
        return []


def annotate_text_with_supports(
    text: str,
    supports: list[Any] | None,
    num_chunks: int,
    chunk_index_map: dict[int, int] | None = None,
) -> str:
    """Annotates text with [CHUNK_idx] markers using GroundingSupport metadata.

    Inserts source chunk index tags at the end of referenced text segments,
    allowing downstream generation to precisely map summary claims to source URLs.

    Args:
        text (str): The raw generated text.
        supports (list[Any] | None): Grounding supports from Gemini API.
        num_chunks (int): Total number of valid grounding chunks available.
        chunk_index_map (dict[int, int] | None): Optional mapping from original
            grounding_chunks index to filtered results index.

    Returns:
        str: Text annotated with [CHUNK_X] markers, or original text if no supports.
    """
    if not text or not supports or num_chunks <= 0:
        return text

    text_bytes = text.encode("utf-8")
    search_start_char = 0
    valid_supports: list[tuple[int, list[int]]] = []
    for s in supports:
        segment = getattr(s, "segment", None)
        chunk_indices = getattr(s, "grounding_chunk_indices", None)
        if not segment or not chunk_indices:
            continue

        if chunk_index_map is not None:
            valid_indices = [
                chunk_index_map[idx]
                for idx in chunk_indices
                if isinstance(idx, int) and idx in chunk_index_map
            ]
        else:
            valid_indices = [
                idx
                for idx in chunk_indices
                if isinstance(idx, int) and 0 <= idx < num_chunks
            ]
        if not valid_indices:
            continue

        seg_text = getattr(segment, "text", None)
        start_idx = getattr(segment, "start_index", None)
        end_idx = getattr(segment, "end_index", None)

        actual_end: int | None = None
        # 1. Try UTF-8 byte offsets first (standard Gemini API GroundingSupport behavior)
        if (
            isinstance(start_idx, int)
            and isinstance(end_idx, int)
            and 0 <= start_idx < end_idx <= len(text_bytes)
        ):
            try:
                prefix_str = text_bytes[:start_idx].decode("utf-8")
                sliced_str = text_bytes[start_idx:end_idx].decode("utf-8")
                if seg_text is None or sliced_str == seg_text:
                    actual_end = len(prefix_str) + len(sliced_str)
            except UnicodeDecodeError:
                pass

        # 2. Try character offsets if caller provided code-point indices
        if (
            actual_end is None
            and isinstance(start_idx, int)
            and isinstance(end_idx, int)
            and 0 <= start_idx < end_idx <= len(text)
        ):
            if (seg_text is not None and text[start_idx:end_idx] == seg_text) or (
                seg_text is None and text.isascii()
            ):
                actual_end = end_idx

        # 3. Fallback to progressive substring search to handle repeated phrases in order
        if actual_end is None and seg_text and seg_text in text:
            pos = text.find(seg_text, search_start_char)
            if pos == -1:
                pos = text.find(seg_text)
            if pos != -1:
                actual_end = pos + len(seg_text)

        if actual_end is not None:
            search_start_char = max(search_start_char, actual_end)
            valid_supports.append((actual_end, valid_indices))

    if not valid_supports:
        return text

    # Sort descending by offset so insertion does not alter earlier offsets
    valid_supports.sort(key=lambda item: item[0], reverse=True)

    annotated = text
    for end_offset, indices in valid_supports:
        tag = " " + " ".join(f"[CHUNK_{idx}]" for idx in indices)
        annotated = annotated[:end_offset] + tag + annotated[end_offset:]

    return annotated


def _search_one_query(
    client: Client,
    query: str,
    model: str,
    current_date: str,
) -> tuple[list[tuple[str, str]], str]:
    """Runs a single Google-grounded search and returns URL/title pairs and a summary.

    Args:
        client (Client): Authenticated Gemini API client.
        query (str): The search query string.
        model (str): The Gemini model to use.
        current_date (str): ISO date string injected for recency context.

    Returns:
        tuple: ([(url, title), ...], summary_text)
    """
    prompt = (
        f"Search for the latest information about: {query}\n"
        f"Current date: {current_date}.\n"
        "Summarize the most relevant results from the last 24 hours."
    )
    response: GenerateContentResponse = client.models.generate_content(
        model=model,
        contents=prompt,
        config={"tools": [{"google_search": {}}]},
    )
    results: list[tuple[str, str]] = []
    chunk_index_map: dict[int, int] = {}
    candidates = response.candidates
    metadata = candidates[0].grounding_metadata if candidates else None
    chunks = getattr(metadata, "grounding_chunks", None) if metadata else None
    if chunks:
        for orig_idx, chunk in enumerate(chunks):
            if chunk.web and chunk.web.uri:
                chunk_index_map[orig_idx] = len(results)
                results.append((chunk.web.uri, chunk.web.title or "No Title"))

    raw_summary = response.text or ""
    supports = getattr(metadata, "grounding_supports", None) if metadata else None
    summary = annotate_text_with_supports(
        raw_summary,
        supports,
        len(results),
        chunk_index_map=chunk_index_map,
    )
    return results, summary


def _is_response_chain_safe(resp: Any) -> bool:
    """Validates that the final response URL and any redirect hops are safe public URLs."""
    final_url = getattr(resp, "url", None)
    if isinstance(final_url, str) and final_url and not is_safe_url(final_url):
        return False
    for hop in getattr(resp, "history", None) or ():
        hop_url = getattr(hop, "url", None)
        if isinstance(hop_url, str) and hop_url and not is_safe_url(hop_url):
            return False
    return True


def resolve_grounding_redirect_url(url: str, max_hops: int = 5) -> str:
    """Resolves a Gemini search grounding redirect URL without contacting the target site.

    Reads the ``Location`` header using ``allow_redirects=False`` and stops as soon
    as the URL leaves ``grounding-api-redirect`` (or fails SSRF safety checks).
    This avoids hanging on third-party sites that tarpit, block datacenter IPs,
    or return long ``Retry-After`` headers.

    Args:
        url (str): Candidate URL returned by Gemini Search Grounding.
        max_hops (int): Maximum number of grounding redirect hops to follow.

    Returns:
        str: The resolved safe public URL, or the original URL if resolution fails.
    """
    if "grounding-api-redirect" not in url or not is_safe_url(url):
        return url

    current_url = url
    session = create_http_session(total_retries=1, respect_retry_after_header=False)
    try:
        for _ in range(max_hops):
            if "grounding-api-redirect" not in current_url:
                break

            resp: Any = None
            try:
                resp = session.head(current_url, allow_redirects=False, timeout=5)
                location = resp.headers.get("Location")
                if not (300 <= resp.status_code < 400 and location):
                    if hasattr(resp, "close"):
                        resp.close()
                    resp = session.get(
                        current_url, allow_redirects=False, timeout=5, stream=True
                    )
                    location = resp.headers.get("Location")

                if not (300 <= resp.status_code < 400 and location):
                    break

                next_url = urljoin(current_url, location)
                if not is_safe_url(next_url):
                    logger.debug(
                        f"Skipping unsafe grounding redirect target for {current_url}: {next_url}"
                    )
                    break
                current_url = next_url
            except Exception as e:
                logger.debug(f"Failed to resolve redirect for {current_url}: {e}")
                break
            finally:
                if resp is not None and hasattr(resp, "close"):
                    resp.close()
    finally:
        session.close()

    return current_url


def _safe_http_get(
    session: requests.Session,
    url: str,
    *,
    timeout: int | float,
    headers: dict[str, str],
    stream: bool = True,
    max_redirects: int = 5,
) -> Any | None:
    """Performs a GET with manual per-hop SSRF validation so private redirect targets are never contacted."""
    current_url = url
    for _ in range(max_redirects + 1):
        if not is_safe_url(current_url):
            return None
        resp = session.get(
            current_url,
            timeout=timeout,
            headers=headers,
            allow_redirects=False,
            stream=stream,
        )
        if not _is_response_chain_safe(resp):
            if hasattr(resp, "close"):
                resp.close()
            return None
        status = getattr(resp, "status_code", None)
        resp_headers = getattr(resp, "headers", None) or {}
        location = resp_headers.get("Location") or resp_headers.get("location")
        if isinstance(status, int) and 300 <= status < 400 and location:
            if hasattr(resp, "close"):
                resp.close()
            next_url = urljoin(current_url, location)
            if not is_safe_url(next_url):
                return None
            current_url = next_url
            continue
        return resp
    return None


def _read_response_bytes(resp: Any, max_bytes: int) -> bytes:
    """Reads up to max_bytes from a streamed or mocked HTTP response."""
    iter_content: Any = getattr(resp, "iter_content", None)
    if callable(iter_content):
        chunks: list[bytes] = []
        total = 0
        chunk_iter: Any = iter_content(chunk_size=16384)
        for chunk in chunk_iter:
            if not chunk or not isinstance(chunk, (bytes, bytearray)):
                continue
            remaining = max_bytes - total
            if remaining <= 0:
                break
            chunks.append(bytes(chunk[:remaining]))
            total += min(len(chunk), remaining)
            if total >= max_bytes:
                break
        return b"".join(chunks)
    raw = getattr(resp, "content", b"")
    return bytes(raw[:max_bytes]) if isinstance(raw, (bytes, bytearray)) else b""


def extract_og_image(url: str, session: requests.Session) -> str | None:
    """Fetches a URL and extracts the og:image meta tag value.

    Validates URL safety before each redirect hop to mitigate SSRF, bounds
    response reading to 512KB to prevent memory exhaustion, and always closes
    the streamed response.

    Args:
        url (str): The page URL to inspect.
        session (requests.Session): HTTP session with retry logic.

    Returns:
        str | None: The OG image URL, or None if not found or on error.
    """
    if not is_safe_url(url):
        logger.debug(f"Skipping unsafe or private URL for og:image: {url}")
        return None

    resp: Any = None
    try:
        resp = _safe_http_get(
            session,
            url,
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0 (compatible; FrancoisFeed/1.0)"},
            stream=True,
        )
        if resp is None:
            logger.debug(f"Skipping unsafe redirect target for og:image: {url}")
            return None
        resp.raise_for_status()

        raw_bytes = _read_response_bytes(resp, 512 * 1024)
        text = _decode_html_bytes(raw_bytes, resp)
        meta = _parse_html_metadata(text)

        for key in ("og_image", "twitter_image"):
            img_url = meta.get(key)
            if img_url and is_safe_url(img_url):
                return img_url
    except Exception:
        pass
    finally:
        if resp is not None and hasattr(resp, "close"):
            resp.close()
    return None


def _parse_int_temp(val: Any) -> int | None:
    """Safely parses a JMA temperature value into an integer, returning None for invalid/empty entries."""
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def fetch_jma_weather_forecast(
    area_code: str,
    region_name: str | None = None,
    city_name: str | None = None,
    reference_now: datetime | None = None,
) -> str | None:
    """Fetches official weather forecast data from the Japan Meteorological Agency (JMA) JSON API."""
    code = (area_code or "").strip()
    if not re.fullmatch(r"[0-9]{6}", code):
        logger.warning(
            f"Invalid WEATHER_JMA_AREA_CODE '{code}'; expected 6 ASCII digits."
        )
        return None

    api_url = urlunparse(
        (
            "https",
            "www.jma.go.jp",
            f"/bosai/forecast/data/forecast/{code}.json",
            "",
            "",
            "",
        )
    )
    official_link = urlunparse(
        (
            "https",
            "www.jma.go.jp",
            "/bosai/forecast/",
            "",
            "",
            f"area_type=offices&area_code={code}",
        )
    )
    session = create_http_session(total_retries=2, respect_retry_after_header=False)
    try:
        resp = session.get(api_url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        logger.warning(f"Failed to fetch JMA weather forecast ({code}): {e}")
        return None
    finally:
        if hasattr(session, "close"):
            session.close()

    if not isinstance(data, list) or not data:
        return None

    short_term = data[0] if isinstance(data[0], dict) else {}
    publishing_office = str(short_term.get("publishingOffice", "気象庁"))
    report_datetime = str(short_term.get("reportDatetime", ""))
    time_series = short_term.get("timeSeries", [])
    if not isinstance(time_series, list) or not time_series:
        return None

    now_raw = reference_now or datetime.now(_JST)
    now = (
        now_raw.replace(tzinfo=_JST)
        if now_raw.tzinfo is None
        else now_raw.astimezone(_JST)
    )
    today_iso = now.strftime("%Y-%m-%d")

    def _pick_area(
        areas: list[dict[str, Any]], preferred: str | None
    ) -> dict[str, Any] | None:
        if not areas:
            return None
        if preferred:
            pref_clean = preferred.strip()
            for area_entry in areas:
                name = str(area_entry.get("area", {}).get("name", ""))
                if pref_clean in name:
                    return area_entry
        return areas[0]

    # timeSeries[0]: weather text & winds
    ts_weather = time_series[0] if len(time_series) > 0 else {}
    weather_area = _pick_area(ts_weather.get("areas", []), region_name)
    resolved_region = (
        str(weather_area.get("area", {}).get("name", "")) if weather_area else ""
    )
    weather_lines: list[str] = []
    if weather_area:
        w_times = ts_weather.get("timeDefines", [])
        weathers = weather_area.get("weathers", [])
        winds = weather_area.get("winds", [])
        for idx, t_def in enumerate(w_times[:2]):
            w_txt = (
                re.sub(r"\s+", " ", str(weathers[idx]).replace("\u3000", " ")).strip()
                if idx < len(weathers) and weathers[idx] is not None
                else ""
            )
            wind_txt = (
                re.sub(r"\s+", " ", str(winds[idx]).replace("\u3000", " ")).strip()
                if idx < len(winds) and winds[idx] is not None
                else ""
            )
            day_label = "本日" if str(t_def)[:10] == today_iso else str(t_def)[:10]
            if w_txt:
                line = f"{day_label}: {w_txt}"
                if wind_txt:
                    line += f" (風: {wind_txt})"
                weather_lines.append(line)

    # timeSeries[1]: 6-hour precipitation probabilities (PoPs)
    pop_parts: list[str] = []
    if len(time_series) > 1:
        ts_pop = time_series[1]
        pop_area = _pick_area(ts_pop.get("areas", []), region_name)
        if pop_area:
            p_times = ts_pop.get("timeDefines", [])
            pops = pop_area.get("pops", [])
            for idx, t_def in enumerate(p_times):
                if idx >= len(pops) or pops[idx] in (None, ""):
                    continue
                t_str = str(t_def)
                if t_str[:10] == today_iso:
                    hour_str = t_str[11:16] if len(t_str) >= 16 else t_str
                    pop_parts.append(f"{hour_str}〜 {pops[idx]}%")

    # timeSeries[2]: temperatures
    resolved_city = ""
    temp_summary = ""
    if len(time_series) > 2:
        ts_temp = time_series[2]
        temp_area = _pick_area(ts_temp.get("areas", []), city_name)
        if temp_area:
            resolved_city = str(temp_area.get("area", {}).get("name", ""))
            t_times = ts_temp.get("timeDefines", [])
            temps = temp_area.get("temps", [])
            today_nums: list[int] = []
            tomorrow_nums: list[int] = []
            tomorrow_iso = (now.date() + timedelta(days=1)).isoformat()
            for idx, t_def in enumerate(t_times):
                if idx >= len(temps):
                    continue
                parsed_temp = _parse_int_temp(temps[idx])
                if parsed_temp is None:
                    continue
                t_str = str(t_def)
                if t_str[:10] == today_iso:
                    today_nums.append(parsed_temp)
                elif t_str[:10] == tomorrow_iso:
                    tomorrow_nums.append(parsed_temp)

            parts: list[str] = []
            if len(today_nums) == 2 and today_nums[0] == today_nums[1]:
                parts.append(
                    f"本日予想最高気温: {today_nums[0]}℃ (朝の最低気温は発表時点ですでに観測済みのため省略)"
                )
            elif len(today_nums) >= 2:
                parts.append(
                    f"本日予想最低/最高気温: {min(today_nums)}℃ / {max(today_nums)}℃"
                )
            elif len(today_nums) == 1:
                parts.append(f"本日予想気温: {today_nums[0]}℃")
            if len(tomorrow_nums) >= 2:
                parts.append(
                    f"参考(明日)最低/最高: {min(tomorrow_nums)}℃ / {max(tomorrow_nums)}℃"
                )
            temp_summary = " / ".join(parts)

    lines = [
        "### Authoritative Live Weather Data (JMA Official Forecast — MUST use this exact data for [Weather])",
        f"- 発表元: {publishing_office} (発表時刻: {report_datetime})",
        f"- 対象日: {today_iso}",
        f"- 対象地域: {resolved_region or code}"
        + (f" (気温観測点: {resolved_city})" if resolved_city else ""),
    ]
    if weather_lines:
        lines.append("- 天気概況: " + " / ".join(weather_lines))
    if pop_parts:
        lines.append("- 本日の降水確率: " + ", ".join(pop_parts))
    if temp_summary:
        lines.append("- 気温: " + temp_summary)
    lines.append(f"- 公式リンク: {official_link}")
    return "\n".join(lines)


def inspect_source_url(url: str, session: requests.Session) -> dict[str, Any]:
    """Checks URL liveness and extracts HTML <title> and og:image in a single bounded GET."""
    if not is_safe_url(url) or "grounding-api-redirect" in url:
        return {"alive": False, "status_code": None, "title": None, "og_image": None}

    resp: Any = None
    try:
        resp = _safe_http_get(
            session,
            url,
            timeout=6,
            headers={"User-Agent": "Mozilla/5.0 (compatible; FrancoisFeed/1.0)"},
            stream=True,
        )
        if resp is None:
            return {
                "alive": False,
                "status_code": None,
                "title": None,
                "og_image": None,
            }

        status = getattr(resp, "status_code", None)
        if status in _DEAD_HTTP_STATUSES:
            return {
                "alive": False,
                "status_code": status,
                "title": None,
                "og_image": None,
            }
        if not (isinstance(status, int) and 200 <= status < 400):
            # Keep 401/403/429/5xx so bot-walled major news outlets aren't wrongly dropped
            return {
                "alive": True,
                "status_code": status,
                "title": None,
                "og_image": None,
            }

        resp_headers = getattr(resp, "headers", None) or {}
        content_type = (
            resp_headers.get("Content-Type") or resp_headers.get("content-type") or ""
        ).lower()
        if content_type and not any(
            token in content_type for token in ("html", "xml", "text/plain", "xhtml")
        ):
            return {
                "alive": True,
                "status_code": status,
                "title": None,
                "og_image": None,
            }

        raw_bytes = _read_response_bytes(resp, 128 * 1024)
        text = _decode_html_bytes(raw_bytes, resp)
        meta = _parse_html_metadata(text)

        raw_title = meta.get("og_title") or meta.get("html_title") or ""
        page_title: str | None = re.sub(r"\s+", " ", raw_title).strip() or None
        if page_title and len(page_title) > 160:
            page_title = page_title[:157] + "..."

        og_image: str | None = None
        for key in ("og_image", "twitter_image"):
            candidate = meta.get(key)
            if candidate and is_safe_url(candidate):
                og_image = candidate
                break

        return {
            "alive": True,
            "status_code": status,
            "title": page_title,
            "og_image": og_image,
        }
    except Exception:
        return {"alive": True, "status_code": None, "title": None, "og_image": None}
    finally:
        if resp is not None and hasattr(resp, "close"):
            resp.close()


def _parse_feed_datetime(raw: str) -> datetime | None:
    """Parses RFC 822 or ISO 8601 timestamps commonly found in RSS 2.0 and Atom feeds."""
    val = (raw or "").strip()
    if not val:
        return None
    try:
        dt = parsedate_to_datetime(val)
        if dt.tzinfo is None:
            tz_token = val.split()[-1].upper() if val.split() else ""
            offset_hours = _TZ_ABBREV_OFFSETS.get(tz_token)
            tz = (
                timezone(timedelta(hours=offset_hours))
                if offset_hours is not None
                else timezone.utc
            )
            dt = dt.replace(tzinfo=tz)
        return dt
    except (TypeError, ValueError):
        pass
    try:
        iso = val.replace("Z", "+00:00") if val.endswith("Z") else val
        dt = datetime.fromisoformat(iso)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def fetch_extra_rss_feeds(
    feed_urls: list[str],
    max_age_hours: int = 72,
    max_items_per_feed: int = 10,
    reference_now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Fetches recent items from public RSS 2.0 or Atom feeds (e.g. Mastodon, KitPloit, Bluesky)."""
    valid_urls = [u.strip() for u in feed_urls if u and is_safe_url(u.strip())]
    if not valid_urls:
        return []

    now = reference_now if reference_now is not None else datetime.now().astimezone()
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    cutoff = now - timedelta(hours=max_age_hours)

    def _fetch_one(feed_url: str) -> dict[str, Any] | None:
        session = create_http_session(total_retries=1, respect_retry_after_header=False)
        resp: Any = None
        try:
            resp = _safe_http_get(
                session,
                feed_url,
                timeout=10,
                headers={"User-Agent": "Mozilla/5.0 (compatible; FrancoisFeed/1.0)"},
                stream=True,
            )
            if resp is None:
                return None
            resp.raise_for_status()
            raw_bytes = _read_response_bytes(resp, 2 * 1024 * 1024)
            root = ET.fromstring(raw_bytes)

            items: list[dict[str, str]] = []
            feed_title = urlparse(feed_url).hostname or feed_url

            # RSS 2.0 format
            channel = root.find("channel")
            if channel is not None:
                ch_t = (channel.findtext("title") or "").strip()
                if ch_t:
                    feed_title = ch_t
                for it in channel.findall("item"):
                    title = (it.findtext("title") or "").strip()
                    raw_link = (it.findtext("link") or "").strip()
                    link = urljoin(feed_url, raw_link) if raw_link else ""
                    desc = (it.findtext("description") or "").strip()
                    pub_raw = (it.findtext("pubDate") or "").strip()
                    pub_dt = _parse_feed_datetime(pub_raw)
                    if pub_dt is not None and pub_dt < cutoff:
                        continue
                    if link and is_safe_url(link):
                        clean_desc = re.sub(r"<[^>]+>", " ", html.unescape(desc))
                        clean_desc = re.sub(r"\s+", " ", clean_desc).strip()[:280]
                        items.append(
                            {
                                "title": title or clean_desc[:80] or feed_title,
                                "link": link,
                                "summary": clean_desc,
                            }
                        )
                        if len(items) >= max_items_per_feed:
                            break
            else:
                # Atom format
                atom_ns = f"{{{_ATOM_NS}}}"
                t_el = root.find(f"{atom_ns}title")
                if t_el is not None and t_el.text and t_el.text.strip():
                    feed_title = t_el.text.strip()
                for entry in root.findall(f"{atom_ns}entry"):
                    e_title = (entry.findtext(f"{atom_ns}title") or "").strip()
                    raw_link = ""
                    for link_el in entry.findall(f"{atom_ns}link"):
                        href = (link_el.get("href") or "").strip()
                        rel = (link_el.get("rel") or "alternate").strip()
                        if href and rel == "alternate":
                            raw_link = href
                            break
                        if href and not raw_link:
                            raw_link = href
                    link = urljoin(feed_url, raw_link) if raw_link else ""
                    summary = (
                        entry.findtext(f"{atom_ns}summary")
                        or entry.findtext(f"{atom_ns}content")
                        or ""
                    ).strip()
                    pub_raw = (
                        entry.findtext(f"{atom_ns}published")
                        or entry.findtext(f"{atom_ns}updated")
                        or ""
                    ).strip()
                    pub_dt = _parse_feed_datetime(pub_raw)
                    if pub_dt is not None and pub_dt < cutoff:
                        continue
                    if link and is_safe_url(link):
                        clean_desc = re.sub(r"<[^>]+>", " ", html.unescape(summary))
                        clean_desc = re.sub(r"\s+", " ", clean_desc).strip()[:280]
                        items.append(
                            {
                                "title": e_title or clean_desc[:80] or feed_title,
                                "link": link,
                                "summary": clean_desc,
                            }
                        )
                        if len(items) >= max_items_per_feed:
                            break

            if not items:
                return None
            return {"feed_url": feed_url, "feed_title": feed_title, "items": items}
        except Exception as e:
            logger.warning(f"Failed to fetch extra RSS feed '{feed_url}': {e}")
            return None
        finally:
            if resp is not None and hasattr(resp, "close"):
                resp.close()
            if hasattr(session, "close"):
                session.close()

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(5, len(valid_urls))) as executor:
        futures = [executor.submit(_fetch_one, u) for u in valid_urls]
        for fut in as_completed(futures):
            try:
                res = fut.result()
            except Exception as e:
                logger.warning(f"Unexpected error while fetching extra RSS feed: {e}")
                continue
            if res:
                results.append(res)
    return results


def _is_allowed_self_generated_url(url: str, category: str) -> bool:
    """Checks if a non-REF_ID link is an approved self-generated URL for Weather or English items."""
    if not is_safe_url(url):
        return False
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    if category == "english":
        return host == "dictionary.cambridge.org" and "/dictionary/english/" in path
    if category == "weather":
        if (
            _host_matches_domain(host, "google.com")
            and path == "/search"
            and "weather" in parsed.query.lower()
        ):
            return True
        if host == "www.jma.go.jp" and path.startswith("/bosai/forecast"):
            return True
    return False


def validate_rss_item_links(xml_content: str, valid_ref_ids: set[str]) -> str:
    """Drops RSS items whose <link> is neither a valid REF_ID nor an allowed Weather/English URL."""
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return xml_content

    channel = root.find("channel")
    if channel is None:
        return xml_content

    modified = False
    for item in list(channel.findall("item")):
        title = (item.findtext("title") or "").strip()
        link_el = item.find("link")
        link = (link_el.text or "").strip() if link_el is not None else ""
        cat = extract_category(title)

        if link in valid_ref_ids:
            guid_el = item.find("guid")
            if guid_el is not None and (guid_el.text or "").strip() != link:
                guid_el.text = link
                modified = True
            continue

        if cat in ("weather", "english") and _is_allowed_self_generated_url(link, cat):
            continue

        logger.warning(
            f"Step 3 link validator removed item '{title[:60]}': unverified link '{link}'"
        )
        channel.remove(item)
        modified = True

    if not modified:
        return xml_content

    serialized = ET.tostring(root, encoding="unicode")
    serialized = ensure_xml_namespaces(serialized)
    if not serialized.startswith("<?xml"):
        serialized = '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized
    return serialized


def ensure_xml_namespaces(xml_content: str) -> str:
    """Ensures used XML namespace prefixes are declared on the root <rss> element.

    Args:
        xml_content (str): The RSS XML string.

    Returns:
        str: XML string with missing xmlns declarations added to <rss>.
    """
    missing_attrs: list[str] = []
    for prefix, uri in _XML_NAMESPACES.items():
        if f"<{prefix}:" in xml_content and f"xmlns:{prefix}=" not in xml_content:
            missing_attrs.append(f'xmlns:{prefix}="{uri}"')

    if not missing_attrs:
        return xml_content

    attrs_str = " ".join(missing_attrs)
    return re.sub(
        r"<rss(\s+|>)",
        rf"<rss {attrs_str}\1",
        xml_content,
        count=1,
    )


def _sanitize_xml_ampersands(content: str) -> str:
    """Escapes stray unescaped ampersands outside CDATA sections.

    Args:
        content (str): Raw XML string potentially containing CDATA blocks.

    Returns:
        str: XML string with stray ampersands escaped outside CDATA.
    """
    parts = re.split(r"(<!\[CDATA\[.*?\]\]>)", content, flags=re.DOTALL)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(
            r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)",
            "&amp;",
            parts[i],
        )
    return "".join(parts)


def inject_channel_metadata(
    xml_content: str,
    feed_image_url: str | None = None,
    feed_self_url: str | None = None,
) -> str:
    """Injects optional channel-level metadata (<image> and <atom:link rel="self">).

    Args:
        xml_content (str): Valid RSS 2.0 XML string.
        feed_image_url (str | None): Optional public URL for the feed icon.
        feed_self_url (str | None): Optional canonical self URL for the feed.

    Returns:
        str: Updated RSS 2.0 XML string.
    """
    if not feed_image_url and not feed_self_url:
        return xml_content

    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as e:
        logger.warning(f"Could not parse XML for channel metadata injection: {e}")
        return xml_content

    channel = root.find("channel")
    if channel is None:
        return xml_content

    if feed_self_url and is_safe_url(feed_self_url):
        has_self_link = any(
            el.get("rel") == "self" for el in channel.findall(f"{{{_ATOM_NS}}}link")
        )
        if not has_self_link:
            atom_link = ET.SubElement(channel, f"{{{_ATOM_NS}}}link")
            atom_link.set("href", feed_self_url)
            atom_link.set("rel", "self")
            atom_link.set("type", "application/rss+xml")

    if feed_image_url and is_safe_url(feed_image_url):
        if channel.find("image") is None:
            title_el = channel.find("title")
            link_el = channel.find("link")
            image_el = ET.SubElement(channel, "image")
            url_sub = ET.SubElement(image_el, "url")
            url_sub.text = feed_image_url
            title_sub = ET.SubElement(image_el, "title")
            title_sub.text = (
                title_el.text if title_el is not None and title_el.text else "RSS Feed"
            )
            link_sub = ET.SubElement(image_el, "link")
            link_sub.text = (
                link_el.text
                if link_el is not None and link_el.text
                else feed_self_url or feed_image_url
            )

    serialized = ET.tostring(root, encoding="unicode")
    serialized = ensure_xml_namespaces(serialized)
    if not serialized.startswith("<?xml"):
        serialized = '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized
    return serialized


def sanitize_rss_pubdates(
    xml_content: str,
    reference_now: datetime | None = None,
    max_age_days: int = 7,
) -> str:
    """Validates and normalizes channel and item <pubDate> values to RFC 822 in local timezone.

    Ensures <channel><pubDate> (and <lastBuildDate> if present) reflects the actual
    generation timestamp, and replaces missing, unparseable, future, or stale
    <item><pubDate> values with staggered recent timestamps before reference_now.
    """
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as e:
        logger.warning(f"Could not parse XML for pubDate sanitization: {e}")
        return xml_content

    channel = root.find("channel")
    if channel is None:
        return xml_content

    now = reference_now if reference_now is not None else datetime.now().astimezone()
    if now.tzinfo is None:
        now = now.astimezone()
    now_rfc822 = format_datetime(now)

    ch_pub = channel.find("pubDate")
    if ch_pub is None:
        ch_pub = ET.SubElement(channel, "pubDate")
    ch_pub.text = now_rfc822

    ch_last_build = channel.find("lastBuildDate")
    if ch_last_build is not None:
        ch_last_build.text = now_rfc822

    earliest_allowed = now - timedelta(days=max_age_days)
    latest_allowed = now + timedelta(minutes=5)
    corrected_count = 0

    for idx, item in enumerate(channel.findall("item")):
        fallback_dt = now - timedelta(minutes=15 * (idx + 1))
        pub_el = item.find("pubDate")
        raw_pub = (pub_el.text or "").strip() if pub_el is not None else ""

        parsed_dt: datetime | None = None
        if raw_pub:
            try:
                candidate_dt = parsedate_to_datetime(raw_pub)
                if candidate_dt.tzinfo is None:
                    candidate_dt = candidate_dt.replace(tzinfo=now.tzinfo)
                else:
                    candidate_dt = candidate_dt.astimezone(now.tzinfo)
                if earliest_allowed <= candidate_dt <= latest_allowed:
                    parsed_dt = min(candidate_dt, now)
            except (TypeError, ValueError):
                parsed_dt = None

        if parsed_dt is None or pub_el is None:
            if pub_el is None:
                pub_el = ET.SubElement(item, "pubDate")
            pub_el.text = format_datetime(fallback_dt)
            corrected_count += 1
        else:
            pub_el.text = format_datetime(parsed_dt)

    if corrected_count:
        logger.warning(
            f"Sanitized {corrected_count} invalid, future, or stale item <pubDate> value(s)."
        )

    serialized = ET.tostring(root, encoding="unicode")
    serialized = ensure_xml_namespaces(serialized)
    if not serialized.startswith("<?xml"):
        serialized = '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized
    return serialized


def merge_rss_items(
    new_xml: str,
    previous_xml: str | None,
    max_items: int = 50,
) -> str:
    """Merges previous RSS <item> entries into newly generated RSS XML.

    Preserves newly generated items at the top and appends non-duplicate
    items from previous_xml up to max_items total entries.

    Args:
        new_xml (str): Newly generated valid RSS 2.0 XML string.
        previous_xml (str | None): Previous RSS 2.0 XML string, if any.
        max_items (int): Maximum number of <item> elements to retain.

    Returns:
        str: Merged RSS 2.0 XML string, or new_xml if merging is skipped/fails.
    """
    if not previous_xml or max_items <= 0:
        return new_xml

    try:
        new_root = ET.fromstring(new_xml)
        prev_root = ET.fromstring(previous_xml)
    except ET.ParseError as e:
        logger.warning(f"Could not parse XML for feed merge: {e}")
        return new_xml

    new_channel = new_root.find("channel")
    if new_channel is None:
        return new_xml

    current_items = new_channel.findall("item")
    if len(current_items) >= max_items:
        return new_xml

    def _item_key(item: ET.Element) -> str:
        guid_el = item.find("guid")
        if guid_el is not None and guid_el.text and guid_el.text.strip():
            return guid_el.text.strip()
        link_el = item.find("link")
        if link_el is not None and link_el.text and link_el.text.strip():
            return link_el.text.strip()
        title_el = item.find("title")
        return title_el.text.strip() if title_el is not None and title_el.text else ""

    seen_keys = {k for k in (_item_key(it) for it in current_items) if k}
    added_count = 0
    for prev_item in prev_root.findall(".//item"):
        if len(current_items) + added_count >= max_items:
            break
        key = _item_key(prev_item)
        if key and key in seen_keys:
            continue
        if key:
            seen_keys.add(key)
        new_channel.append(prev_item)
        added_count += 1

    if added_count == 0:
        return new_xml

    serialized = ET.tostring(new_root, encoding="unicode")
    serialized = ensure_xml_namespaces(serialized)
    if not serialized.startswith("<?xml"):
        serialized = '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized
    logger.info(
        f"Merged {added_count} previous items into feed (total: {len(current_items) + added_count})."
    )
    return serialized


def add_media_thumbnails(
    xml_content: str,
    prefetched_og_images: dict[str, str] | None = None,
) -> str:
    """Adds <media:thumbnail> elements to RSS items by fetching og:image URLs.

    Parses the RSS XML, reuses any prefetched og:image URLs, fetches remaining
    item link URLs in parallel (up to 5 workers), and embeds thumbnail elements.
    Items for which fetching fails are left unchanged (graceful degradation).

    Args:
        xml_content (str): A valid RSS 2.0 XML string.
        prefetched_og_images (dict[str, str] | None): Optional URL-to-image cache.

    Returns:
        str: The RSS XML with <media:thumbnail> elements added where available.
    """
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError as e:
        logger.warning(f"Could not parse XML for thumbnail injection: {e}")
        return xml_content

    items = root.findall(".//item")
    if not items:
        return xml_content

    cache = prefetched_og_images or {}
    item_url_pairs: list[tuple[ET.Element, str]] = []
    for item in items:
        link_el = item.find("link")
        if link_el is not None and link_el.text:
            url = link_el.text
            if url in cache and is_safe_url(cache[url]):
                thumb = ET.SubElement(item, f"{{{_MEDIA_NS}}}thumbnail")
                thumb.set("url", cache[url])
            else:
                item_url_pairs.append((item, url))

    # Fetch remaining OG images in parallel with thread-isolated HTTP sessions
    def _fetch(pair: tuple[ET.Element, str]) -> tuple[ET.Element, str | None]:
        element, url = pair
        thread_session = create_http_session(
            total_retries=0, respect_retry_after_header=False
        )
        try:
            return element, extract_og_image(url, thread_session)
        finally:
            thread_session.close()

    if item_url_pairs:
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {executor.submit(_fetch, pair): pair for pair in item_url_pairs}
            for future in as_completed(futures):
                element, og_url = future.result()
                if og_url:
                    thumb = ET.SubElement(element, f"{{{_MEDIA_NS}}}thumbnail")
                    thumb.set("url", og_url)

    # Serialize and ensure the media namespace is declared on the root <rss> element
    serialized = ET.tostring(root, encoding="unicode")
    if "xmlns:media" not in serialized:
        serialized = re.sub(
            r"<rss(\s+|>)",
            rf'<rss xmlns:media="{_MEDIA_NS}"\1',
            serialized,
            count=1,
        )
    if not serialized.startswith("<?xml"):
        serialized = '<?xml version="1.0" encoding="UTF-8"?>\n' + serialized
    logger.info("Added media:thumbnail elements where og:image was available.")
    return serialized


def generate_rss_content(
    api_key: str,
    instruction: str,
    previous_items: list[dict[str, str]] | None = None,
    gen_model: str = _DEFAULT_GEN_MODEL,
    search_model: str = _DEFAULT_SEARCH_MODEL,
    enable_thumbnails: bool = False,
    feed_image_url: str | None = None,
    feed_self_url: str | None = None,
    dedup_history: dict[str, Any] | None = None,
    enable_dedup: bool = True,
    verify_source_urls: bool = False,
    weather_context: str | None = None,
    extra_rss_feeds: list[str] | None = None,
) -> str:
    """Generates RSS content using a 4-step pipeline.

    Step 0 — Query Planning: An LLM reads the instruction and generates
        focused search queries (one per content category), diversified away
        from recently covered topics.
    Step 1 — Sequential Search & Optional Extra RSS Ingestion: Queries are
        executed sequentially with Google Search grounding, merged with any
        configured public RSS/Atom feeds, resolved, verified for liveness and
        real page titles, and deduplicated into topic-scoped REF_ID pools.
    Step 2 — Generation: The gen_model produces RSS 2.0 XML from the
        combined context and optional authoritative live weather data.
    Step 3 — Post-processing: Unverified/hallucinated links are rejected,
        IDs are restored to real URLs, citation markers are cleaned up,
        duplicate/similar items are filtered, pubDates are normalized,
        optional OG thumbnails are added, and the final XML is validated.

    Args:
        api_key (str): Gemini API key.
        instruction (str): The RSS configuration prompt (RSS_CONFIG_PROMPT).
        previous_items (list[dict[str, str]] | None): Items from the previous
            feed, used for semantic deduplication.
        gen_model (str): Model name for Step 2 generation.
        search_model (str): Model name for Steps 0 and 1.
        enable_thumbnails (bool): If True, fetch og:image and embed thumbnails.
        feed_image_url (str | None): Optional public URL for <channel><image>.
        feed_self_url (str | None): Optional canonical self URL for <atom:link>.
        dedup_history (dict[str, Any] | None): Persistent deduplication history.
        enable_dedup (bool): Whether to apply deduplication rules and filters.
        verify_source_urls (bool): If True, verify resolved URLs for liveness and
            extract real HTML <title> and og:image before Step 2.
        weather_context (str | None): Optional authoritative live weather block
            (e.g. from JMA official JSON API) injected directly into Step 2.
        extra_rss_feeds (list[str] | None): Optional public RSS/Atom feed URLs
            to ingest alongside Google Search results.

    Returns:
        str: Validated RSS 2.0 XML with real URLs restored.
    """
    try:
        client: Client = Client(api_key=api_key)
        now = datetime.now().astimezone()
        current_date = now.strftime("%Y-%m-%d")
        current_rfc822 = format_datetime(now)

        dedup_sets = (
            build_dedup_sets(previous_items, dedup_history)
            if enable_dedup
            else {
                "blocked_urls": set(),
                "blocked_cves": set(),
                "blocked_english_words": set(),
                "blocked_repos": set(),
                "recent_items": [],
            }
        )
        recent_topic_titles = [
            it["title"] for it in dedup_sets.get("recent_items", []) if it.get("title")
        ]

        # --------------------------------------------------------------
        # Step 0: Query Planning
        # --------------------------------------------------------------
        logger.info("Step 0: Planning search queries from instruction...")
        plan_kwargs: dict[str, Any] = {"current_date": current_date}
        if weather_context:
            plan_kwargs["has_live_weather"] = True
        if recent_topic_titles:
            plan_kwargs["recent_topics"] = recent_topic_titles
        queries = plan_search_queries(client, instruction, search_model, **plan_kwargs)

        # Fallback: if planning fails, use a single broad search
        if not queries:
            queries = [
                f"Search for the latest news and information for: {instruction}. "
                f"Current date: {current_date}. "
                "Provide a summary of the most relevant news from the last 24 hours or today."
            ]

        # --------------------------------------------------------------
        # Step 1: Sequential Search + Optional Extra Public RSS Feeds
        # --------------------------------------------------------------
        logger.info(f"Step 1: Running {len(queries)} search queries sequentially...")

        query_data: list[dict[str, Any]] = []
        all_url_title_pairs: list[tuple[str, str]] = []

        quota_exhausted = False
        for i, q in enumerate(queries):
            if i > 0:
                time.sleep(1.0)
            try:
                url_title_pairs, summary = execute_with_retry(
                    _search_one_query, client, q, search_model, current_date
                )
                query_data.append(
                    {
                        "query": q,
                        "pairs": url_title_pairs,
                        "summary": summary,
                        "is_rss_feed": False,
                    }
                )
                all_url_title_pairs.extend(url_title_pairs)
                logger.info(f"  Query '{q[:60]}': {len(url_title_pairs)} sources")
            except Exception as e:
                err_msg = str(e).lower()
                if "quota" in err_msg or "billing" in err_msg:
                    quota_exhausted = True
                logger.warning(f"  Search failed for query '{q[:60]}': {e}")

        if extra_rss_feeds:
            logger.info(
                f"Step 1b: Fetching {len(extra_rss_feeds)} extra public RSS/Atom feed(s)..."
            )
            fetched_feeds = fetch_extra_rss_feeds(extra_rss_feeds, reference_now=now)
            for feed in fetched_feeds:
                feed_pairs: list[tuple[str, str]] = []
                summary_lines: list[str] = []
                for idx, f_item in enumerate(feed["items"]):
                    feed_pairs.append((f_item["link"], f_item["title"]))
                    summary_text = f_item.get("summary", "")
                    line = f"- {f_item['title']}"
                    if summary_text:
                        line += f": {summary_text}"
                    line += f" [CHUNK_{idx}]"
                    summary_lines.append(line)
                query_data.append(
                    {
                        "query": f"External RSS Feed ({feed['feed_title']})",
                        "pairs": feed_pairs,
                        "summary": "\n".join(summary_lines),
                        "is_rss_feed": True,
                    }
                )
                all_url_title_pairs.extend(feed_pairs)
                logger.info(
                    f"  RSS feed '{feed['feed_title'][:50]}': {len(feed_pairs)} recent items"
                )

        # Deduplicate URLs while preserving insertion order
        seen_urls: set[str] = set()
        unique_pairs: list[tuple[str, str]] = []
        for url, title in all_url_title_pairs:
            if url not in seen_urls:
                seen_urls.add(url)
                unique_pairs.append((url, title))

        if not unique_pairs:
            if quota_exhausted:
                raise RSSGenerationError(
                    "Gemini Google Search Grounding quota has been exhausted. "
                    "Please check your plan/billing details in Google AI Studio or wait for the daily quota to reset."
                )
            raise RSSGenerationError(
                "No search results found with valid URLs from any query."
            )

        # Resolve redirect URLs in parallel to obtain clean, direct links in the RSS feed
        logger.info("Resolving search grounding redirect URLs...")

        def _resolve(pair: tuple[str, str]) -> tuple[str, str]:
            url, title = pair
            return resolve_grounding_redirect_url(url), title

        resolved_pairs: list[tuple[str, str]] = list(unique_pairs)
        executor = ThreadPoolExecutor(max_workers=10)
        try:
            future_to_idx = {
                executor.submit(_resolve, pair): idx
                for idx, pair in enumerate(unique_pairs)
            }
            done, not_done = wait(future_to_idx.keys(), timeout=30)
            for future in done:
                idx = future_to_idx[future]
                try:
                    resolved_pairs[idx] = future.result()
                except Exception as e:
                    logger.debug(
                        f"Redirect resolution task failed for {unique_pairs[idx][0]}: {e}"
                    )
            if not_done:
                logger.warning(
                    f"Timed out waiting for {len(not_done)} redirect URL(s); using original URLs."
                )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        # Filter out unresolved grounding redirects and generic hub/topic pages (fail-closed)
        clean_unique: list[tuple[str, str]] = []
        clean_resolved: list[tuple[str, str]] = []
        dropped_hub_or_redirect_urls: set[str] = set()
        dropped_hub_or_redirect = 0
        for orig_pair, resolved_pair in zip(unique_pairs, resolved_pairs):
            res_url, _ = resolved_pair
            if "grounding-api-redirect" in res_url or is_generic_hub_url(res_url):
                dropped_hub_or_redirect += 1
                dropped_hub_or_redirect_urls.add(orig_pair[0])
                dropped_hub_or_redirect_urls.add(res_url)
                continue
            clean_unique.append(orig_pair)
            clean_resolved.append(resolved_pair)
        unique_pairs = clean_unique
        resolved_pairs = clean_resolved
        if dropped_hub_or_redirect:
            logger.info(
                f"Step 1 filtered {dropped_hub_or_redirect} unresolved redirect or generic hub URL(s)."
            )

        kept_pairs, filtered_raw_urls = _filter_search_sources(
            unique_pairs, resolved_pairs, dedup_sets
        )
        filtered_raw_urls.update(dropped_hub_or_redirect_urls)

        # Optional: verify source URL liveness, enrich bare-domain titles, and cache og:image
        prefetched_og_images: dict[str, str] = {}
        enriched_titles: dict[str, str] = {}
        if verify_source_urls and kept_pairs:
            logger.info(
                f"Verifying liveness and page titles for {len(kept_pairs)} candidate URL(s)..."
            )

            def _inspect(url: str) -> dict[str, Any]:
                thread_session = create_http_session(
                    total_retries=0, respect_retry_after_header=False
                )
                try:
                    return inspect_source_url(url, thread_session)
                finally:
                    thread_session.close()

            inspection_results: dict[int, dict[str, Any]] = {}
            insp_executor = ThreadPoolExecutor(max_workers=10)
            try:
                fut_map = {
                    insp_executor.submit(_inspect, res_pair[0]): idx
                    for idx, (_, res_pair) in enumerate(kept_pairs)
                }
                done_insp, _ = wait(fut_map.keys(), timeout=20)
                for fut in done_insp:
                    idx = fut_map[fut]
                    try:
                        inspection_results[idx] = fut.result()
                    except Exception:
                        pass
            finally:
                insp_executor.shutdown(wait=False, cancel_futures=True)

            verified_kept: list[tuple[tuple[str, str], tuple[str, str]]] = []
            dead_count = 0
            for idx, (orig_pair, resolved_pair) in enumerate(kept_pairs):
                res_url, res_title = resolved_pair
                info = inspection_results.get(idx)
                if info and not info.get("alive", True):
                    dead_count += 1
                    logger.info(
                        f"Step 1 URL verifier excluded dead URL ({info.get('status_code')}): {res_url}"
                    )
                    filtered_raw_urls.add(orig_pair[0])
                    filtered_raw_urls.add(res_url)
                    continue
                if info and info.get("og_image"):
                    prefetched_og_images[res_url] = info["og_image"]
                if info and info.get("title"):
                    enriched_titles[res_url] = info["title"]
                verified_kept.append((orig_pair, resolved_pair))

            kept_pairs = verified_kept
            if dead_count:
                logger.info(
                    f"Step 1 URL verifier removed {dead_count} dead/broken URL(s)."
                )

        # Assign global REF_IDs to deduplicated, verified sources
        url_map: dict[str, str] = {}
        raw_url_to_id: dict[str, str] = {}
        id_to_display_info: dict[str, str] = {}
        for i, (orig_pair, resolved_pair) in enumerate(kept_pairs, start=1):
            source_id = f"REF_ID_{i}"
            resolved_url, resolved_title = resolved_pair
            orig_url, _ = orig_pair
            url_map[source_id] = resolved_url
            raw_url_to_id[orig_url] = source_id
            raw_url_to_id[resolved_url] = source_id

            parsed_res = urlparse(resolved_url)
            domain = (parsed_res.hostname or "").lower()
            path_slug = parsed_res.path.rstrip("/")
            if len(path_slug) > 80:
                path_slug = path_slug[:77] + "..."
            real_page_title = enriched_titles.get(resolved_url)
            display_title = resolved_title
            if real_page_title and real_page_title.lower() != resolved_title.lower():
                if (
                    resolved_title.lower() in (domain, "no title", "")
                    or "." in resolved_title
                ):
                    display_title = f"{resolved_title} — {real_page_title}"
                else:
                    display_title = f"{resolved_title} ({real_page_title})"
            meta_suffix = f" | Domain: {domain}" if domain else ""
            if path_slug and path_slug != "/":
                meta_suffix += f" | Path: {path_slug}"
            id_to_display_info[source_id] = (
                f"ID: {source_id} | Title: {display_title}{meta_suffix}"
            )

        # Build topic-grouped context with mapped REF_IDs (strictly scoped per topic)
        category_sections: list[str] = []
        for q_item in query_data:
            q_str = q_item["query"]
            q_pairs = q_item["pairs"]
            q_summary = q_item["summary"]

            # Map chunk tags [CHUNK_0] in q_summary to [REF_ID_X] or skip marker
            for chunk_idx, (p_url, _) in enumerate(q_pairs):
                ref_id = raw_url_to_id.get(p_url)
                if ref_id:
                    q_summary = q_summary.replace(f"[CHUNK_{chunk_idx}]", f"[{ref_id}]")
                elif p_url in filtered_raw_urls:
                    q_summary = q_summary.replace(
                        f"[CHUNK_{chunk_idx}]", "[ALREADY_COVERED_SKIP]"
                    )
            # Clean up any leftover unmapped [CHUNK_\d+]
            q_summary = re.sub(r"\[CHUNK_\d+\]", "", q_summary)

            # Query-specific sources
            q_sources_lines: list[str] = []
            seen_q_ids: set[str] = set()
            for p_url, p_title in q_pairs:
                ref_id = raw_url_to_id.get(p_url)
                if ref_id and ref_id not in seen_q_ids:
                    seen_q_ids.add(ref_id)
                    q_sources_lines.append(
                        f"  - {id_to_display_info.get(ref_id, f'ID: {ref_id} | Title: {p_title}')}"
                    )

            sources_text = "\n".join(q_sources_lines) if q_sources_lines else "  (None)"

            section = (
                f"### Search Topic: {q_str}\n"
                f"Available Sources for this topic:\n{sources_text}\n\n"
                f"Context & Findings:\n{q_summary}"
            )
            category_sections.append(section)

        combined_context = "\n\n---\n\n".join(category_sections)
        logger.info(
            f"Step 1 complete: {len(url_map)} unique verified sources across all queries "
            f"({len(unique_pairs) - len(kept_pairs)} excluded by dedup/verification)."
        )

        # --------------------------------------------------------------
        # Step 2: Generation
        # --------------------------------------------------------------
        logger.info(f"Step 2: Generating RSS with {gen_model}...")

        dedup_instr = _build_dedup_instruction(dedup_sets) if enable_dedup else ""
        weather_block = f"{weather_context}\n\n" if weather_context else ""

        generation_prompt = (
            f"Current Date and Time: {now.strftime('%Y-%m-%d %H:%M:%S %z')} "
            f"(RFC 822: {current_rfc822})\n\n"
            f"User Requirement: {instruction}\n\n"
            f"{weather_block}"
            f"Search Context by Topic:\n{combined_context}\n\n"
            f"{dedup_instr}\n"
            "Task: Generate a valid RSS 2.0 XML feed based on the requirements and search context above.\n"
            f'Declare xmlns:content="{_CONTENT_NS}" and xmlns:dc="{_DC_NS}" on the root <rss version="2.0"> element.\n'
            "Rules:\n"
            '1. For any item based on the Search Context, you MUST use the exact ID (e.g., REF_ID_1) in BOTH the <link> and <guid isPermaLink="true"> tags. Do NOT invent or write raw URLs for these items — any non-Weather/non-English item without a valid REF_ID_X will be automatically dropped.\n'
            "2. Strict Source-to-Story Fidelity: Every Source ID shows its Title, Domain, and URL Path under its specific Search Topic. You MUST verify that the Source ID's Title/Domain/Path genuinely matches the article you are writing about. NEVER cross-assign a Source ID from another topic or an unrelated article just to meet an item count quota.\n"
            "3. Only [Weather] and [English] items may use real public URLs directly (https://dictionary.cambridge.org/dictionary/english/<word> for [English]; the JMA official forecast URL or https://www.google.com/search?q=weather+in+<city> for [Weather]). If Authoritative Live Weather Data is provided above, you MUST base the [Weather] item exclusively on that data. NEVER map [Weather] or [English] to any REF_ID_X.\n"
            "4. Add a category prefix in brackets to each <title> (e.g., '[Weather]', '[AI]', '[News]', '[Book]', '[Quote]'), AND include a matching <category> element (e.g., <category>AI</category>) in each <item>.\n"
            "5. Include a <dc:creator> element in each <item> indicating the source publication name (or 'Francois Feed AI' for self-generated knowledge items).\n"
            "6. For <channel><pubDate> and every <item><pubDate>, ALWAYS anchor on the Current Date and Time above (NEVER copy any example date shown in the User Requirement). "
            "Use the specific publication time if mentioned in the context (only if recent and not in the future); otherwise assign a realistic, varied RFC 822 time within the 24 hours BEFORE Current Date and Time so that items are not all identical.\n"
            "7. If no relevant sources or NEW updates are available for a specific topic, SKIP it entirely. "
            "NEVER generate entries like 'no news found' or 'No new announcements or updates were confirmed', and NEVER fabricate stories to pad the item count.\n"
            "8. If a total number of items is requested, fulfill it ONLY using categories that DO have valid, verified sources. "
            "Fewer accurate items with verified links are strictly better than padded items with mismatched links.\n"
            "9. Deduplication (Internal): If multiple search results describe the same news story within this current run, merge them or choose the best one.\n"
            "10. Keep <title> and <description> as plain text without HTML tags; escape '<' and '>' as '&lt;' and '&gt;'. Do NOT output citation brackets like [REF_ID_X] or [cite: ...] in <title>, <description>, or <content:encoded>.\n"
            "11. Include <content:encoded><![CDATA[...]]></content:encoded> in each <item> with clean structured HTML (<p>, <ul>, <li>, <strong>) providing a rich, readable digest for offline RSS readers like Feeder.\n"
            "12. Return ONLY raw XML. No markdown, no explanations."
        )

        rss_response: GenerateContentResponse = execute_with_retry(
            client.models.generate_content,
            model=gen_model,
            contents=generation_prompt,
            config={
                "system_instruction": (
                    "You are an RSS feed generation engine. "
                    "You strictly use the provided Source IDs in <link> tags for search-based items, and approved public URLs only for [Weather] and [English] items. "
                    "Never pair an article with an unrelated Source ID. "
                    "Return ONLY standard RSS 2.0 XML data. Markdown is strictly prohibited."
                )
            },
        )

        if not rss_response.text:
            raise RSSGenerationError(
                "Gemini API returned empty response during generation phase."
            )

        # --------------------------------------------------------------
        # Step 3: Post-processing
        # --------------------------------------------------------------
        content = rss_response.text

        # Remove markdown code fences if present
        content = re.sub(r"```xml\n?|```", "", content).strip()

        # Normalize any bracketed IDs inside link/guid tags: <link>[REF_ID_1]</link> -> <link>REF_ID_1</link>
        content = re.sub(
            r"(<(?:link|guid)[^>]*>)\s*\[(REF_ID_\d+)\]\s*(</(?:link|guid)>)",
            r"\1\2\3",
            content,
        )

        # Strip bracketed citation tags from text content before URL substitution
        content = re.sub(r" ?\[cite:.*?\]", "", content)
        content = re.sub(r" ?\[REF_ID_\d+\]", "", content)

        # Sanitize stray ampersands and ensure namespaces before XML-based validators
        content = _sanitize_xml_ampersands(content)
        content = ensure_xml_namespaces(content)

        # Strict link validation: drop items with hallucinated/unverified URLs before ID substitution
        content = validate_rss_item_links(content, set(url_map.keys()))

        # Restore real URLs in a single pass with XML entity escaping to prevent chained substitution
        if url_map:
            escaped_url_map = {
                sid: xml.sax.saxutils.escape(raw_url, entities={'"': "&quot;"})
                for sid, raw_url in url_map.items()
            }
            ref_pattern = re.compile(
                "|".join(
                    re.escape(sid)
                    for sid in sorted(escaped_url_map.keys(), key=len, reverse=True)
                )
            )
            content = ref_pattern.sub(lambda m: escaped_url_map[m.group(0)], content)

        # Re-sanitize stray ampersands in case restored URLs or edits introduced any
        content = _sanitize_xml_ampersands(content)
        content = ensure_xml_namespaces(content)

        # Safety-net deduplication filter on generated items before thumbnail fetching
        if enable_dedup:
            content = filter_duplicate_rss_items(content, dedup_sets)

        # Normalize and validate channel/item <pubDate> values against local current time
        content = sanitize_rss_pubdates(content, reference_now=now)

        # Optional: add <media:thumbnail> from og:image / twitter:image (CON-4)
        if enable_thumbnails:
            logger.info("Step 3: Fetching OG images for media:thumbnail elements...")
            content = add_media_thumbnails(
                content, prefetched_og_images=prefetched_og_images
            )

        # Optional: inject channel-level <image> and <atom:link rel="self">
        if feed_image_url or feed_self_url:
            content = inject_channel_metadata(
                content,
                feed_image_url=feed_image_url,
                feed_self_url=feed_self_url,
            )

        # Validate well-formedness (BUG-1)
        try:
            ET.fromstring(content)
        except ET.ParseError as e:
            lines = content.splitlines()
            line_num = e.position[0] if getattr(e, "position", None) else None
            if line_num and 1 <= line_num <= len(lines):
                start = max(1, line_num - 2)
                end = min(len(lines), line_num + 2)
                snippet = "\n".join(
                    f"  {idx:4d}: {lines[idx - 1]}" for idx in range(start, end + 1)
                )
                logger.error(
                    f"Malformed XML snippet around line {line_num}:\n{snippet}"
                )
            raise RSSGenerationError(f"Generated XML is malformed: {e}") from e

        return content

    except RSSGenerationError:
        raise
    except Exception as e:
        logger.error(f"An unexpected error occurred during content generation: {e}")
        raise RSSGenerationError(str(e)) from e


def save_to_file(content: str, filepath: str) -> None:
    """Saves the provided content to a file.

    Args:
        content (str): The content to save.
        filepath (str): The path to the output file.

    Raises:
        SystemExit: If a file I/O error occurs.
    """
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        logger.info(f"Successfully wrote RSS to {filepath}")
    except IOError as e:
        logger.error(f"Failed to write to file {filepath}: {e}")
        sys.exit(1)


def main() -> None:
    """Main function to generate RSS feed.

    Parses command-line arguments, retrieves environment variables,
    generates RSS content using Gemini API, and handles output (stdout, file, or Gist).
    """
    parser = argparse.ArgumentParser(description="Generate RSS feed using Gemini API.")
    parser.add_argument("-o", "--output", help="Output to a file")
    parser.add_argument("-g", "--gist", help="Update a GitHub Gist with the given ID")
    parser.add_argument("--no-dedup", action="store_true", help="Disable deduplication")
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge newly generated items with previous feed items",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="Maximum number of items to retain when --merge is enabled (default: 50)",
    )
    args = parser.parse_args()

    instruction: str | None = os.environ.get("RSS_CONFIG_PROMPT")
    api_key: str | None = os.environ.get("GEMINI_API_KEY")
    gist_id: str | None = args.gist or os.environ.get("GIST_ID") or None
    system_tz = datetime.now().astimezone().tzname() or "Unknown"
    timezone_info = os.environ.get("TZ") or f"{system_tz} (system default)"

    # Model selection: specific env vars take priority; legacy GEMINI_MODEL is the fallback.
    legacy_model = os.environ.get("GEMINI_MODEL", "")
    search_model: str = (
        os.environ.get("GEMINI_SEARCH_MODEL") or legacy_model or _DEFAULT_SEARCH_MODEL
    )
    gen_model: str = (
        os.environ.get("GEMINI_GEN_MODEL") or legacy_model or _DEFAULT_GEN_MODEL
    )
    enable_thumbnails = (
        os.environ.get("ENABLE_MEDIA_THUMBNAILS", "false").lower() == "true"
    )
    verify_source_urls = (
        os.environ.get("ENABLE_URL_VERIFICATION") or "true"
    ).strip().lower() == "true"
    weather_jma_area_code = (os.environ.get("WEATHER_JMA_AREA_CODE") or "").strip()
    weather_jma_region = (os.environ.get("WEATHER_JMA_REGION") or "").strip() or None
    weather_jma_city = (os.environ.get("WEATHER_JMA_CITY") or "").strip() or None
    raw_extra_feeds = (os.environ.get("EXTRA_RSS_FEEDS") or "").strip()
    extra_rss_feeds = [
        u.strip() for u in re.split(r"[\n,]+", raw_extra_feeds) if u.strip()
    ]
    merge_enabled = (
        args.merge or os.environ.get("ENABLE_FEED_MERGE", "false").lower() == "true"
    )
    max_items_raw = os.environ.get("MAX_FEED_ITEMS", "50")
    try:
        default_max_items = max(1, int(max_items_raw))
    except ValueError:
        default_max_items = 50
    max_items = args.max_items if args.max_items is not None else default_max_items
    feed_image_url = os.environ.get("FEED_IMAGE_URL") or None
    feed_self_url = os.environ.get("FEED_SELF_URL") or None

    logger.info(f"Starting RSS generation at {datetime.now()} (TZ: {timezone_info})")
    logger.info(f"Models — search: {search_model}, generation: {gen_model}")

    if not api_key:
        logger.error("GEMINI_API_KEY environment variable is not set.")
        sys.exit(1)

    if not instruction:
        logger.warning("RSS_CONFIG_PROMPT is not set. Using default instruction.")
        instruction = "Generate a generic RSS feed update."

    weather_context: str | None = None
    if weather_jma_area_code:
        logger.info(
            f"Fetching official JMA weather forecast for area {weather_jma_area_code}..."
        )
        weather_context = fetch_jma_weather_forecast(
            weather_jma_area_code,
            region_name=weather_jma_region,
            city_name=weather_jma_city,
        )

    prev_content: str | None = None
    previous_items: list[dict[str, str]] = []
    dedup_history: dict[str, Any] | None = None
    today_str = datetime.now().strftime("%Y-%m-%d")

    if not args.no_dedup or merge_enabled:
        logger.info("Attempting to fetch previous RSS content and history...")
        prev_content, dedup_history = get_previous_feed_state(gist_id, args.output)
        if not args.no_dedup:
            if prev_content:
                previous_items = extract_previous_items(prev_content)
                logger.info(f"Found {len(previous_items)} previous items to exclude.")
                if dedup_history is None:
                    dedup_history = update_history_from_rss(
                        None,
                        prev_content,
                        current_date_str=today_str,
                        use_item_pubdate=True,
                    )
                    logger.info(
                        "Seeded initial deduplication history from previous RSS content."
                    )
            elif dedup_history is None:
                logger.info("No previous RSS content or history found.")
        elif not prev_content:
            logger.info("No previous RSS content found.")

    try:
        rss_content = generate_rss_content(
            api_key,
            instruction,
            previous_items,
            gen_model=gen_model,
            search_model=search_model,
            enable_thumbnails=enable_thumbnails,
            feed_image_url=feed_image_url,
            feed_self_url=feed_self_url,
            dedup_history=dedup_history,
            enable_dedup=not args.no_dedup,
            verify_source_urls=verify_source_urls,
            weather_context=weather_context,
            extra_rss_feeds=extra_rss_feeds or None,
        )
    except RSSGenerationError as e:
        logger.error(f"RSS generation failed: {e}")
        sys.exit(1)

    updated_history: dict[str, Any] | None = None
    if not args.no_dedup:
        updated_history = update_history_from_rss(
            dedup_history, rss_content, current_date_str=today_str
        )

    if merge_enabled and prev_content:
        rss_content = merge_rss_items(rss_content, prev_content, max_items=max_items)

    if args.output:
        save_to_file(rss_content, args.output)
        if not gist_id and updated_history is not None:
            save_history_to_file(updated_history, args.output)

    if gist_id:
        extra_files = (
            {
                _HISTORY_FILENAME: json.dumps(
                    updated_history, ensure_ascii=False, indent=2
                )
            }
            if updated_history is not None
            else None
        )
        update_gist(gist_id, rss_content, extra_files=extra_files)

    if not args.output and not gist_id:
        print(rss_content)


if __name__ == "__main__":
    main()
