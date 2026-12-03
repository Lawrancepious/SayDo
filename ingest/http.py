"""A polite HTTP client: honours robots.txt, spaces out requests per host, retries gently."""

import logging
import time
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from core.config import Settings, get_settings

log = logging.getLogger(__name__)


class DisallowedByRobots(Exception):
    pass


class PoliteClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.client = httpx.Client(
            headers={"User-Agent": self.settings.http_user_agent},
            follow_redirects=True,
            timeout=60,
        )
        self._robots: dict[str, RobotFileParser] = {}
        self._last_hit: dict[str, float] = {}

    def __enter__(self) -> "PoliteClient":
        return self

    def __exit__(self, *exc) -> None:
        self.client.close()

    def _robots_for(self, url: str) -> RobotFileParser:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            rp = RobotFileParser()
            try:
                resp = self.client.get(f"{origin}/robots.txt")
                if resp.status_code >= 500:
                    rp.disallow_all = True  # RFC 9309: server error means assume full disallow
                elif resp.status_code >= 400:
                    rp.allow_all = True  # no robots.txt: everything is allowed
                else:
                    rp.parse(resp.text.splitlines())
            except httpx.HTTPError as exc:
                log.warning("could not read %s/robots.txt (%s); skipping host", origin, exc)
                rp.disallow_all = True
            self._robots[origin] = rp
        return self._robots[origin]

    def _wait_turn(self, host: str) -> None:
        wait = self.settings.http_min_interval_s - (time.monotonic() - self._last_hit.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self._last_hit[host] = time.monotonic()

    def get(self, url: str, **kwargs) -> httpx.Response:
        if not self._robots_for(url).can_fetch(self.settings.http_user_agent, url):
            raise DisallowedByRobots(url)
        host = urlsplit(url).netloc
        for attempt in range(3):
            self._wait_turn(host)
            try:
                resp = self.client.get(url, **kwargs)
                if resp.status_code in (429, 503) and attempt < 2:
                    time.sleep(30 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
        resp.raise_for_status()
        return resp
