"""Polite, bounded web fetching for explicitly supplied URLs and search results."""

from __future__ import annotations

import ipaddress
import logging
import socket
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests
import trafilatura
from bs4 import BeautifulSoup

LOGGER = logging.getLogger(__name__)
USER_AGENT = "AutoTune-WebLLM/1.0 (+https://github.com/shivamxjoshi/AutoTune-WebLLM)"
MAX_RESPONSE_BYTES = 2_000_000
MAX_REDIRECTS = 5


@dataclass(frozen=True)
class WebDocument:
    """Extracted text and provenance for one fetched web page."""

    url: str
    text: str


class CrawlError(RuntimeError):
    """Raised when a URL cannot be fetched safely or respectfully."""


class WebCrawler:
    """Fetch only requested pages, checking robots.txt and pacing each host."""

    def __init__(self, requests_per_second: float = 0.5, timeout: float = 15.0) -> None:
        if requests_per_second <= 0:
            raise ValueError("requests_per_second must be greater than zero.")
        self._minimum_interval = 1.0 / requests_per_second
        self._timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html"})
        self._last_request: dict[str, float] = {}
        self._robots: dict[str, RobotFileParser] = {}

    def crawl(self, urls: list[str], max_pages: int) -> list[WebDocument]:
        documents: list[WebDocument] = []
        seen: set[str] = set()
        for raw_url in urls:
            if len(documents) >= max_pages:
                break
            try:
                url = _normalize_url(raw_url)
                if url in seen:
                    continue
                seen.add(url)
                if not self._allowed_by_robots(url):
                    LOGGER.info("Rejected by robots.txt: %s", url)
                    continue
                html, final_url = self._fetch_html(url)
                extracted = trafilatura.extract(
                    html,
                    url=final_url,
                    include_comments=False,
                    include_tables=False,
                    favor_precision=True,
                )
                text = (extracted or "").strip()
                if not text:
                    soup = BeautifulSoup(html, "html.parser")
                    for element in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                        element.decompose()
                    text = soup.get_text(" ", strip=True)
                if text:
                    documents.append(WebDocument(url=final_url, text=text))
                else:
                    LOGGER.info("No readable body text found: %s", final_url)
            except (CrawlError, requests.RequestException, OSError, ValueError) as exc:
                LOGGER.warning("Skipping %s: %s", raw_url, exc)
        return documents

    def _allowed_by_robots(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
        parser = self._robots.get(origin)
        if parser is None:
            robots_url = urljoin(f"{origin}/", "robots.txt")
            try:
                response = self._request(robots_url, allow_redirects=False)
                if response.status_code in (404, 410):
                    lines: list[str] = []
                elif response.status_code != 200:
                    LOGGER.info("Robots policy unavailable (%s); denying crawl for %s", response.status_code, origin)
                    return False
                else:
                    lines = response.text.splitlines()
                parser = RobotFileParser()
                parser.set_url(robots_url)
                parser.parse(lines)
                self._robots[origin] = parser
            except (requests.RequestException, CrawlError, OSError) as exc:
                LOGGER.info("Could not read robots.txt for %s; denying crawl: %s", origin, exc)
                return False
        return parser.can_fetch(USER_AGENT, url)

    def _fetch_html(self, url: str) -> tuple[str, str]:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            response = self._request(current, allow_redirects=False, stream=True)
            if response.is_redirect:
                location = response.headers.get("Location")
                response.close()
                if not location:
                    raise CrawlError("Redirect response did not include a Location header.")
                current = _normalize_url(urljoin(current, location))
                continue
            if response.status_code != 200:
                response.close()
                raise CrawlError(f"HTTP status {response.status_code}.")
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" not in content_type and "application/xhtml+xml" not in content_type:
                response.close()
                raise CrawlError(f"Unsupported content type: {content_type or 'unknown'}.")
            length = response.headers.get("Content-Length")
            if length and int(length) > MAX_RESPONSE_BYTES:
                response.close()
                raise CrawlError("Response exceeds the 2 MB page limit.")
            body = bytearray()
            try:
                for chunk in response.iter_content(chunk_size=16_384):
                    body.extend(chunk)
                    if len(body) > MAX_RESPONSE_BYTES:
                        raise CrawlError("Response exceeds the 2 MB page limit.")
            finally:
                response.close()
            encoding = response.encoding or "utf-8"
            return bytes(body).decode(encoding, errors="replace"), current
        raise CrawlError("Too many redirects.")

    def _request(
        self,
        url: str,
        *,
        allow_redirects: bool,
        stream: bool = False,
    ) -> requests.Response:
        safe_url = _normalize_url(url)
        _require_public_host(urlsplit(safe_url).hostname or "")
        host = urlsplit(safe_url).netloc.lower()
        wait = self._minimum_interval - (time.monotonic() - self._last_request.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        response = self._session.get(
            safe_url,
            timeout=self._timeout,
            allow_redirects=allow_redirects,
            stream=stream,
        )
        self._last_request[host] = time.monotonic()
        return response


def _normalize_url(raw_url: str) -> str:
    parts = urlsplit(raw_url.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
        raise CrawlError("Only public HTTP(S) URLs without embedded credentials are allowed.")
    if parts.port is not None and parts.port not in (80, 443):
        raise CrawlError("Only standard HTTP(S) ports are allowed.")
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", parts.query, ""))


def _require_public_host(hostname: str) -> None:
    try:
        addresses = {result[4][0] for result in socket.getaddrinfo(hostname, None)}
        if not addresses:
            raise CrawlError(f"Host did not resolve: {hostname}")
        if any(not ipaddress.ip_address(address).is_global for address in addresses):
            raise CrawlError(f"Non-public host is not allowed: {hostname}")
    except socket.gaierror as exc:
        raise CrawlError(f"Host could not be resolved: {hostname}") from exc
