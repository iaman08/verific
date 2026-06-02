"""
VERIFIC — Multi-source web search engine.

Searches DuckDuckGo, Wikipedia, Google, and Google News WITHOUT any API
keys.  All requests use ``urllib`` from the standard library — no extra
dependencies required.

Sources and methods:
    ┌────────────────┬──────────────────────────────────────────────┐
    │ Source         │ Method                                       │
    ├────────────────┼──────────────────────────────────────────────┤
    │ DuckDuckGo     │ POST to html.duckduckgo.com/html/           │
    │ Wikipedia      │ en.wikipedia.org/w/api.php (free JSON API)  │
    │ Google         │ google.com/search HTML scraping              │
    │ Google News    │ news.google.com/rss/search RSS feed          │
    └────────────────┴──────────────────────────────────────────────┘
"""

from __future__ import annotations

import html as html_lib
import json
import logging
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from orchid.verific.models import SearchResult

logger = logging.getLogger(__name__)

# ── Shared Helpers ──────────────────────────────────────────────────

_USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15",
]

# Reuse an unverified SSL context so self-signed certs don't block us.
_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE


def _get_ua(index: int = 0) -> str:
    return _USER_AGENTS[index % len(_USER_AGENTS)]


def _strip_html(text: str) -> str:
    """Remove HTML tags and decode entities."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _safe_urlopen(
    req: urllib.request.Request, timeout: int = 12
) -> bytes | None:
    """Open a URL with robust error handling and fallback."""
    try:
        resp = urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX)
        return resp.read()
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError) as exc:
        logger.debug("URL request failed: %s — %s", req.full_url, exc)
        return None


# ════════════════════════════════════════════════════════════════════
# Individual Source Searchers
# ════════════════════════════════════════════════════════════════════


class DuckDuckGoSearcher:
    """Search DuckDuckGo via HTML scraping — no API key needed."""

    _URL = "https://html.duckduckgo.com/html/"

    def search(self, query: str, num_results: int = 8, recent_only: bool = False) -> list[SearchResult]:
        """POST a query to DuckDuckGo's HTML endpoint and parse results.

        Args:
            query: Search query string.
            num_results: Max results to return.
            recent_only: If True, filter to past-year results (df=y).
        """
        form_data: dict[str, str] = {"q": query, "b": ""}
        if recent_only:
            form_data["df"] = "y"  # past year
        data = urllib.parse.urlencode(form_data).encode("utf-8")
        req = urllib.request.Request(
            self._URL,
            data=data,
            headers={
                "User-Agent": _get_ua(0),
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        body = _safe_urlopen(req)
        if body is None:
            return []
        return self._parse(body.decode("utf-8", errors="ignore"), num_results)

    # ── Parsing ─────────────────────────────────────────────────────

    @staticmethod
    def _parse(html: str, limit: int) -> list[SearchResult]:
        results: list[SearchResult] = []

        # DuckDuckGo HTML: each result has class="result" with an <a class="result__a">
        # and a <a class="result__snippet"> or <span class="result__snippet">
        blocks = re.split(r'class="result\s', html)

        for block in blocks[1:]:
            if len(results) >= limit:
                break

            # Extract URL
            url_match = re.search(
                r'class="result__a"[^>]*href="([^"]+)"', block
            )
            if not url_match:
                continue
            raw_url = url_match.group(1)

            # DuckDuckGo proxies URLs through //duckduckgo.com/l/?uddg=<encoded>
            uddg = re.search(r"uddg=([^&]+)", raw_url)
            url = urllib.parse.unquote(uddg.group(1)) if uddg else raw_url
            if not url.startswith("http"):
                continue

            # Extract title
            title_match = re.search(
                r'class="result__a"[^>]*>(.+?)</a>', block, re.DOTALL
            )
            title = _strip_html(title_match.group(1)) if title_match else ""

            # Extract snippet
            snippet_match = re.search(
                r'class="result__snippet"[^>]*>(.+?)</(?:a|span)>',
                block,
                re.DOTALL,
            )
            snippet = _strip_html(snippet_match.group(1)) if snippet_match else ""

            if title or snippet:
                results.append(
                    SearchResult(
                        title=title,
                        snippet=snippet,
                        url=url,
                        source="duckduckgo",
                    )
                )

        return results


class WikipediaSearcher:
    """Search Wikipedia via the free MediaWiki API — no key needed."""

    _API = "https://en.wikipedia.org/w/api.php"

    def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "srlimit": str(num_results),
            "srprop": "snippet|titlesnippet|size",
            "utf8": "1",
        }
        url = f"{self._API}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url, headers={"User-Agent": "Orchid-VERIFIC/0.1 (fact-checker)"}
        )
        body = _safe_urlopen(req)
        if body is None:
            return []
        return self._parse(body.decode("utf-8"), num_results)

    @staticmethod
    def _parse(raw: str, limit: int) -> list[SearchResult]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []

        results: list[SearchResult] = []
        for item in data.get("query", {}).get("search", [])[:limit]:
            title = item.get("title", "")
            snippet = _strip_html(item.get("snippet", ""))
            page_url = (
                "https://en.wikipedia.org/wiki/"
                + urllib.parse.quote(title.replace(" ", "_"))
            )
            results.append(
                SearchResult(
                    title=title,
                    snippet=snippet,
                    url=page_url,
                    source="wikipedia",
                )
            )
        return results

    def fetch_article_summary(self, title: str) -> str:
        """Fetch the intro / summary section of a Wikipedia article."""
        params = {
            "action": "query",
            "titles": title,
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "format": "json",
            "utf8": "1",
        }
        url = f"{self._API}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url, headers={"User-Agent": "Orchid-VERIFIC/0.1 (fact-checker)"}
        )
        body = _safe_urlopen(req)
        if body is None:
            return ""
        try:
            data = json.loads(body.decode("utf-8"))
            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                return page.get("extract", "")
        except (json.JSONDecodeError, KeyError):
            pass
        return ""


class GoogleSearcher:
    """Search Google by scraping the results page — no API key needed.

    Note: Google may block automated requests.  This searcher is a
    best-effort fallback; DuckDuckGo and Wikipedia are primary.
    """

    def search(self, query: str, num_results: int = 5, recent_only: bool = False) -> list[SearchResult]:
        """Search Google, optionally filtering to recent results.

        Args:
            query: Search query string.
            num_results: Max results to return.
            recent_only: If True, add tbs=qdr:y for past-year results.
        """
        encoded = urllib.parse.quote_plus(query)
        url = f"https://www.google.com/search?q={encoded}&num={num_results + 2}&hl=en"
        if recent_only:
            url += "&tbs=qdr:y"  # past year
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": _get_ua(1),
                "Accept-Language": "en-US,en;q=0.9",
                "Accept": "text/html",
            },
        )
        body = _safe_urlopen(req)
        if body is None:
            return []
        return self._parse(body.decode("utf-8", errors="ignore"), num_results)

    @staticmethod
    def _parse(html: str, limit: int) -> list[SearchResult]:
        results: list[SearchResult] = []

        # Google wraps result URLs in <a href="/url?q=...&sa=...">
        url_pattern = re.compile(r'<a[^>]+href="/url\?q=([^"&]+)&')
        urls_found = url_pattern.findall(html)

        # Extract title+snippet from the surrounding div
        # Google's HTML is obfuscated, so we do our best
        snippet_blocks = re.findall(
            r'<div[^>]*class="[^"]*"[^>]*>(.*?)</div>', html, re.DOTALL
        )

        snippet_texts = []
        for block in snippet_blocks:
            clean = _strip_html(block)
            if len(clean) > 40 and not clean.startswith("http"):
                snippet_texts.append(clean)

        for i, raw_url in enumerate(urls_found):
            if len(results) >= limit:
                break
            url = urllib.parse.unquote(raw_url)
            if not url.startswith("http"):
                continue
            # Skip Google's own pages
            if "google.com" in url or "googleapis.com" in url:
                continue

            snippet = snippet_texts[i] if i < len(snippet_texts) else ""

            # Try to extract title from URL domain as fallback
            title = url.split("/")[2] if len(url.split("/")) > 2 else url

            results.append(
                SearchResult(
                    title=title,
                    snippet=snippet[:500],
                    url=url,
                    source="google",
                )
            )

        return results


class GoogleNewsSearcher:
    """Search Google News via the public RSS feed — no API key needed."""

    _RSS = "https://news.google.com/rss/search"

    def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        params = {
            "q": query,
            "hl": "en-US",
            "gl": "US",
            "ceid": "US:en",
        }
        url = f"{self._RSS}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": _get_ua(2)},
        )
        body = _safe_urlopen(req)
        if body is None:
            return []
        return self._parse(body.decode("utf-8", errors="ignore"), num_results)

    @staticmethod
    def _parse(xml_str: str, limit: int) -> list[SearchResult]:
        results: list[SearchResult] = []
        try:
            root = ET.fromstring(xml_str)
        except ET.ParseError:
            return []

        for item in root.iter("item"):
            if len(results) >= limit:
                break
            title = item.findtext("title", "")
            link = item.findtext("link", "")
            description = _strip_html(item.findtext("description", ""))
            pub_date = item.findtext("pubDate", "")
            source_el = item.find("source")
            source_name = source_el.text if source_el is not None else "news"

            snippet = description
            if pub_date:
                snippet = f"[{pub_date}] {snippet}"
            if source_name and source_name != "news":
                snippet = f"({source_name}) {snippet}"

            results.append(
                SearchResult(
                    title=title,
                    snippet=snippet[:500],
                    url=link,
                    source="news",
                )
            )

        return results


# ════════════════════════════════════════════════════════════════════
# Orchestrator
# ════════════════════════════════════════════════════════════════════


class MultiSourceSearcher:
    """Orchestrates parallel search across all sources.

    Usage::

        searcher = MultiSourceSearcher()
        results = searcher.search("Python programming language")
        for r in results:
            print(f"[{r.source}] {r.title}")
    """

    def __init__(self) -> None:
        self._ddg = DuckDuckGoSearcher()
        self._wiki = WikipediaSearcher()
        self._google = GoogleSearcher()
        self._news = GoogleNewsSearcher()

    def search(
        self,
        query: str,
        num_per_source: int = 5,
        timeout: int = 20,
    ) -> list[SearchResult]:
        """Search all sources in parallel and return deduplicated results.

        Args:
            query: The search query string.
            num_per_source: Maximum results per source.
            timeout: Per-future timeout in seconds.

        Returns:
            Deduplicated list of SearchResult objects.
        """
        all_results: list[SearchResult] = []

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(self._ddg.search, query, num_per_source): "duckduckgo",
                pool.submit(self._wiki.search, query, num_per_source): "wikipedia",
                pool.submit(self._google.search, query, num_per_source): "google",
                pool.submit(self._news.search, query, num_per_source): "news",
            }
            for future in as_completed(futures, timeout=timeout + 5):
                source = futures[future]
                try:
                    source_results = future.result(timeout=timeout)
                    all_results.extend(source_results)
                    logger.info(
                        "VERIFIC search [%s]: %d results for query '%s'",
                        source,
                        len(source_results),
                        query[:60],
                    )
                except Exception as exc:
                    logger.warning(
                        "VERIFIC search [%s] failed for '%s': %s",
                        source,
                        query[:60],
                        exc,
                    )

        return self._deduplicate(all_results)

    def search_multiple_queries(
        self,
        queries: list[str],
        num_per_source: int = 4,
    ) -> list[SearchResult]:
        """Search multiple queries across all sources and merge results.

        This is the primary entry point for the Brain, which generates
        multiple context-aware queries per claim.

        Args:
            queries: List of search queries.
            num_per_source: Results per source per query.

        Returns:
            Merged, deduplicated results from all queries and sources.
        """
        all_results: list[SearchResult] = []
        for query in queries:
            results = self.search(query, num_per_source)
            all_results.extend(results)
        return self._deduplicate(all_results)

    def deep_fetch(self, url: str, max_chars: int = 5000) -> str:
        """Fetch and extract text content from a URL for deep analysis.

        Args:
            url: URL to fetch.
            max_chars: Maximum characters to return.

        Returns:
            Extracted text content, or empty string on failure.
        """
        req = urllib.request.Request(
            url,
            headers={"User-Agent": _get_ua(3), "Accept": "text/html"},
        )
        body = _safe_urlopen(req, timeout=10)
        if body is None:
            return ""

        html = body.decode("utf-8", errors="ignore")

        # Remove script and style blocks
        html = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r"<style[^>]*>.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)
        html = re.sub(r"<!--.*?-->", "", html, flags=re.DOTALL)

        # Extract text from common content tags
        content_pattern = re.compile(
            r"<(?:p|li|td|th|h[1-6]|blockquote|figcaption|caption)[^>]*>(.*?)</(?:p|li|td|th|h[1-6]|blockquote|figcaption|caption)>",
            re.DOTALL | re.IGNORECASE,
        )
        paragraphs = content_pattern.findall(html)
        text = " ".join(_strip_html(p) for p in paragraphs if len(_strip_html(p)) > 20)

        # Fallback: strip all tags
        if len(text) < 100:
            text = _strip_html(html)

        return text[:max_chars]

    def fetch_wikipedia_detail(self, title: str) -> str:
        """Fetch detailed Wikipedia article summary for deep evidence."""
        return self._wiki.fetch_article_summary(title)

    @staticmethod
    def _deduplicate(results: list[SearchResult]) -> list[SearchResult]:
        """Deduplicate results by URL, preferring higher relevance scores."""
        seen_urls: dict[str, SearchResult] = {}
        for r in results:
            normalized = r.url.rstrip("/").lower()
            if normalized not in seen_urls:
                seen_urls[normalized] = r
            elif r.relevance_score > seen_urls[normalized].relevance_score:
                seen_urls[normalized] = r
        return list(seen_urls.values())


# ════════════════════════════════════════════════════════════════════
# Context-Aware Search Engine
# ════════════════════════════════════════════════════════════════════


_YEAR_PATTERN = re.compile(r"\b(19\d{2}|20[0-2]\d)\b")
_RECENCY_KEYWORDS = [
    "latest", "recent", "current", "today", "now", "2024", "2025",
    "2026", "this year", "right now", "breaking", "update",
]


class ContextAwareSearchEngine:
    """Search engine that uses the Brain's context for smarter retrieval.

    Features beyond ``MultiSourceSearcher``:

    1. **Recency-aware** — Automatically applies date filters when the
       user input or claim references current events, and boosts results
       with recent publication dates.

    2. **Context-driven queries** — Formulates search queries using the
       Brain's ``InputContext`` (topic, domain, timeframe, keywords) for
       higher-relevance results.

    3. **Domain-appropriate sourcing** — Prefers academic/reference sources
       for science, news for politics/current events, etc.

    4. **Parallel redundancy** — For each claim, runs both a "standard"
       and a "recent" search pass to maximise coverage.

    Usage::

        engine = ContextAwareSearchEngine()
        results = engine.search_for_claim(
            claim_text="India's GDP growth is 7%",
            brain=brain,
        )
    """

    def __init__(self) -> None:
        self._searcher = MultiSourceSearcher()

    @property
    def base_searcher(self) -> MultiSourceSearcher:
        """Expose the underlying MultiSourceSearcher for deep fetch, etc."""
        return self._searcher

    # ── Primary API ─────────────────────────────────────────────────

    def search_for_claim(
        self,
        claim_text: str,
        brain: Any,
        num_per_source: int = 5,
    ) -> list[SearchResult]:
        """Run a context-aware search for a single claim.

        Uses the Brain to generate queries and scores results for
        contextual relevance.  Automatically applies recency filters
        when the context demands current information.

        Args:
            claim_text: The claim to search evidence for.
            brain: The VerificBrain instance (has InputContext).
            num_per_source: Max results per source per query.

        Returns:
            Relevance-sorted, deduplicated list of SearchResult.
        """
        context = brain.context

        # Generate context-aware queries from the Brain
        queries = brain.generate_search_queries(claim_text)

        # Determine if we need recency filtering
        needs_recency = self._needs_recency(
            claim_text, context.timeframe, brain.user_input
        )

        all_results: list[SearchResult] = []

        # ── Pass 1: Standard search across all queries ──────────────
        for query in queries:
            results = self._search_single_query(
                query, num_per_source, recent_only=False
            )
            all_results.extend(results)

        # ── Pass 2: Recency-prioritized search (if needed) ─────────
        if needs_recency:
            recency_queries = self._build_recency_queries(queries, context)
            for query in recency_queries:
                results = self._search_single_query(
                    query, num_per_source, recent_only=True
                )
                # Boost recency results
                for r in results:
                    r.relevance_score += 0.1  # recency bonus
                all_results.extend(results)

            logger.info(
                "Recency pass: %d additional results for claim: %s",
                len(all_results), claim_text[:60],
            )

        # ── Score all results using the Brain ───────────────────────
        for r in all_results:
            base_relevance = brain.score_evidence_relevance(r.snippet, claim_text)
            # Apply recency boost if the snippet mentions recent dates
            recency_boost = self._compute_recency_boost(r.snippet)
            r.relevance_score = min(1.0, base_relevance + recency_boost)

        # ── Deduplicate and sort by relevance ───────────────────────
        deduped = MultiSourceSearcher._deduplicate(all_results)
        deduped.sort(key=lambda r: r.relevance_score, reverse=True)

        logger.info(
            "Context-aware search: %d results (recency=%s) for: %s",
            len(deduped), needs_recency, claim_text[:60],
        )
        return deduped

    # ── Internal ────────────────────────────────────────────────────

    def _search_single_query(
        self,
        query: str,
        num_per_source: int,
        recent_only: bool,
    ) -> list[SearchResult]:
        """Run a single query across all sources."""
        all_results: list[SearchResult] = []

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {
                pool.submit(
                    self._searcher._ddg.search, query, num_per_source, recent_only
                ): "duckduckgo",
                pool.submit(
                    self._searcher._wiki.search, query, num_per_source
                ): "wikipedia",
                pool.submit(
                    self._searcher._google.search, query, num_per_source, recent_only
                ): "google",
                pool.submit(
                    self._searcher._news.search, query, num_per_source
                ): "news",
            }
            for future in as_completed(futures, timeout=25):
                source = futures[future]
                try:
                    results = future.result(timeout=20)
                    all_results.extend(results)
                except Exception as exc:
                    logger.debug(
                        "Context search [%s] failed for '%s': %s",
                        source, query[:50], exc,
                    )

        return all_results

    def _needs_recency(
        self,
        claim_text: str,
        timeframe: str,
        user_input: str,
    ) -> bool:
        """Determine if recency filtering is appropriate."""
        # Explicit current timeframe
        if timeframe in ("current", "unspecified"):
            combined = f"{claim_text} {user_input}".lower()
            if any(kw in combined for kw in _RECENCY_KEYWORDS):
                return True

        # Check for current-year references in claim
        years = _YEAR_PATTERN.findall(claim_text)
        if years:
            max_year = max(int(y) for y in years)
            if max_year >= 2023:
                return True

        # Check if claim asserts something about "now" or "currently"
        if any(kw in claim_text.lower() for kw in _RECENCY_KEYWORDS[:6]):
            return True

        # Default: use recency for unspecified timeframes
        # (better to have recent data than stale data)
        if timeframe == "unspecified":
            return True

        return False

    @staticmethod
    def _build_recency_queries(
        base_queries: list[str],
        context: Any,
    ) -> list[str]:
        """Generate recency-focused query variants."""
        recency_queries: list[str] = []
        for q in base_queries[:3]:  # top 3 queries only
            # Add "latest" / "2025" / "current" to make queries time-aware
            recency_queries.append(f"{q} latest")
            recency_queries.append(f"{q} 2025 2026")
        return recency_queries

    @staticmethod
    def _compute_recency_boost(snippet: str) -> float:
        """Compute a recency boost based on dates found in the snippet."""
        years = _YEAR_PATTERN.findall(snippet)
        if not years:
            return 0.0
        max_year = max(int(y) for y in years)
        if max_year >= 2025:
            return 0.15
        if max_year >= 2024:
            return 0.10
        if max_year >= 2023:
            return 0.05
        return 0.0
