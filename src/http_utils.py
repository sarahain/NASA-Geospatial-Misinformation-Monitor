"""Shared HTTP helpers for the scientific-data connectors (USGS, FIRMS, NWS,
GLOBE, US Drought Monitor): retry with exponential backoff, rate-limit
handling (HTTP 429 + ``Retry-After``) and a small on-disk TTL cache.

Nothing here knows about a particular API; connectors pass their own URLs,
parameters and headers.
"""
import hashlib
import json
import logging
import time
from pathlib import Path

import requests

log = logging.getLogger("http")
MAX_RETRY_AFTER = 60
RETRY_STATUSES = {429, 500, 502, 503, 504}
DEFAULT_TIMEOUT = 45


class SourceError(RuntimeError):
    """A scientific source could not be queried. ``kind`` is one of
    ``rate_limited`` / ``http_error`` / ``network_error`` / ``invalid_response``."""

    def __init__(self, kind, message, status=None, url=None):
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.status = status
        self.url = url


def get_json(url, params=None, headers=None, session=None, retries=3, backoff=1.5,
             timeout=DEFAULT_TIMEOUT, sleep=time.sleep):
    """GET ``url`` and return parsed JSON, retrying transient failures.

    429 responses honour ``Retry-After`` (seconds) when present. Raises
    ``SourceError`` after the final attempt.
    """
    http = session or requests
    last = None
    for attempt in range(retries + 1):
        try:
            resp = http.get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as exc:
            last = SourceError("network_error", f"{type(exc).__name__}: {exc}"[:300], url=url)
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise SourceError("invalid_response", f"non-JSON body: {exc}", 200, url) from exc
            kind = "rate_limited" if resp.status_code == 429 else "http_error"
            body = (resp.text or "")[:300]
            last = SourceError(kind, f"HTTP {resp.status_code}: {body}", resp.status_code, url)
            if resp.status_code not in RETRY_STATUSES:
                raise last
            retry_after = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
            if retry_after and str(retry_after).isdigit() and float(retry_after) > MAX_RETRY_AFTER:
                log.warning("HTTP 429 from %s; Retry-After %ss exceeds %ss -> quota exhausted", url, retry_after,
                            MAX_RETRY_AFTER)
                raise QuotaExhausted(float(retry_after), url)
            if retry_after and str(retry_after).isdigit() and attempt < retries:
                wait = float(retry_after)
                log.warning("HTTP %s from %s; Retry-After %ss (waiting %ss)", resp.status_code, url, retry_after, wait)
                sleep(wait)
                continue
        if attempt < retries:
            log.warning("retry %d/%d for %s after %s", attempt + 1, retries, url, last.kind)
            sleep(backoff * (2 ** attempt))
    raise last


class QuotaExhausted(SourceError):
    """HTTP 429 whose Retry-After exceeds MAX_RETRY_AFTER (e.g. an hourly quota).
    Callers should pause the whole batch rather than record a failed lookup."""

    def __init__(self, retry_after, url=None):
        super().__init__("rate_limited", f"quota exhausted; retry after {retry_after:.0f} s", 429, url)
        self.retry_after = retry_after


class DiskCache:
    """JSON-on-disk cache keyed by (url, params) with a per-entry TTL."""

    def __init__(self, directory):
        self.dir = Path(directory)

    def _path(self, url, params):
        key = json.dumps([url, sorted((params or {}).items())], default=str)
        return self.dir / (hashlib.sha1(key.encode()).hexdigest() + ".json")

    def get(self, url, params, ttl_seconds, now=None):
        path = self._path(url, params)
        if ttl_seconds <= 0 or not path.exists():
            return None
        try:
            entry = json.loads(path.read_text())
        except ValueError:
            return None
        if (now or time.time()) - entry.get("stored_at", 0) > ttl_seconds:
            return None
        return entry.get("payload")

    def put(self, url, params, payload, now=None):
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path(url, params).write_text(json.dumps({"stored_at": now or time.time(), "url": url,
                                                       "params": params, "payload": payload}))
