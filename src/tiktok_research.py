"""OPTIONAL TikTok Research API adapter -- INACTIVE until access is approved.

TikTok's Research API is available only to approved academic researchers
(https://developers.tiktok.com/products/research-api/). This adapter is wired
to the documented OAuth client-credentials flow and the video-query endpoint
so it can be enabled later, but ``ENABLED`` stays False and nothing is called
until (1) the Kean research application is approved, (2) TIKTOK_CLIENT_KEY /
TIKTOK_CLIENT_SECRET are set, and (3) the terms of the approval are reviewed
(storage, redistribution and retention limits differ from X's).

Records are mapped to the same post schema as src/x_ingestion.py so the
claim pipeline can consume them unchanged.
"""
import os

ENABLED = False
TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
QUERY_URL = "https://open.tiktokapis.com/v2/research/video/query/"
FIELDS = "id,video_description,create_time,region_code,hashtag_names"


class NotApproved(RuntimeError):
    pass


def credentials():
    return os.environ.get("TIKTOK_CLIENT_KEY"), os.environ.get("TIKTOK_CLIENT_SECRET")


def status():
    key, secret = credentials()
    if not ENABLED:
        return "disabled: Research API access not yet approved"
    if not (key and secret):
        return "enabled but TIKTOK_CLIENT_KEY / TIKTOK_CLIENT_SECRET missing"
    return "ready"


def to_post(video):
    """Map a Research API video record onto the project's post schema."""
    from datetime import datetime, timezone
    ts = video.get("create_time")
    return {"post_id": f"tiktok-{video.get('id')}", "platform": "TikTok",
            "text": video.get("video_description") or "",
            "created_at": datetime.fromtimestamp(int(ts), timezone.utc).isoformat() if ts else None,
            "region_code": video.get("region_code"), "hashtags": "|".join(video.get("hashtag_names") or [])}


def search(keywords, start_date, end_date, max_count=100, session=None):
    """Query videos whose description matches ``keywords`` (YYYYMMDD dates)."""
    if not ENABLED:
        raise NotApproved(status())
    import requests
    http = session or requests
    key, secret = credentials()
    tok = http.post(TOKEN_URL, data={"client_key": key, "client_secret": secret,
                                     "grant_type": "client_credentials"}, timeout=30).json()["access_token"]
    body = {"query": {"and": [{"operation": "IN", "field_name": "keyword", "field_values": list(keywords)}]},
            "start_date": start_date, "end_date": end_date, "max_count": min(max_count, 100)}
    r = http.post(f"{QUERY_URL}?fields={FIELDS}", json=body, timeout=60,
                  headers={"Authorization": f"Bearer {tok}"})
    r.raise_for_status()
    return [to_post(v) for v in r.json().get("data", {}).get("videos", [])]
