"""Optional extension: drone / aerial imagery as an evidence source.

Independent of the main pipeline: a collaborator drops approved images into a
folder and this module turns them into a provenance manifest and
``EvidenceRecord`` objects. No imagery has been collected for this project;
nothing here is used by any reported result.

    python src/aerial.py ingest path/to/images     # -> data/evidence/aerial_manifest.jsonl

Per image: SHA-256, capture time, GPS position and altitude (EXIF), camera,
dimensions, a sharpness/exposure quality check and, when altitude is known, an
approximate ground footprint. GeoTIFF bounds are read when ``rasterio`` is
installed (optional).

An aerial image is recorded with ``relation="neutral"``: a person must look at
it and decide what it shows before it can support or contradict a claim.
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence_adapters as ea  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import paths  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MANIFEST = paths.EVIDENCE / "aerial_manifest.jsonl"
MIN_SHARPNESS = 50.0
DEFAULT_HFOV_DEG = 73.7     # common small-drone wide camera; override per platform
GPS_IFD, EXIF_IFD = 0x8825, 0x8769


def _deg(values, ref):
    d, m, s = (float(v) for v in values)
    sign = -1.0 if str(ref).upper() in ("S", "W") else 1.0
    return sign * (d + m / 60.0 + s / 3600.0)


def read_metadata(path):
    """EXIF capture time, GPS and camera for one image. Missing fields are None."""
    from PIL import Image
    path = Path(path)
    out = {"file": path.name, "sha256": tracking.file_sha256(path), "bytes": path.stat().st_size,
           "captured_at": None, "latitude": None, "longitude": None, "altitude_m": None, "camera": None,
           "width": None, "height": None, "has_gps": False}
    with Image.open(path) as im:
        out["width"], out["height"] = im.size
        exif = im.getexif()
        gps = exif.get_ifd(GPS_IFD) if exif else {}
        detail = exif.get_ifd(EXIF_IFD) if exif else {}
        make, model = (str(exif.get(k) or "").strip() for k in (0x010F, 0x0110)) if exif else ("", "")
        out["camera"] = " ".join(x for x in (make, model) if x) or None
        stamp = detail.get(0x9003) or exif.get(0x0132) if exif else None
        if stamp:
            try:
                out["captured_at"] = datetime.strptime(str(stamp), "%Y:%m:%d %H:%M:%S").isoformat()
            except ValueError:
                pass
        if gps.get(2) and gps.get(4):
            out["latitude"] = round(_deg(gps[2], gps.get(1, "N")), 6)
            out["longitude"] = round(_deg(gps[4], gps.get(3, "E")), 6)
            out["has_gps"] = True
        if gps.get(6) is not None:
            out["altitude_m"] = round(float(gps[6]) * (-1.0 if gps.get(5) in (1, b"\x01") else 1.0), 1)
    return out


def quality(path, max_side=512):
    """Sharpness (variance of the Laplacian) and exposure on a downsampled grey image."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail((max_side, max_side))
        a = np.asarray(im, dtype="float32")
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    sharpness, brightness = float(lap.var()), float(a.mean())
    flags = [f for f, bad in (("blurred", sharpness < MIN_SHARPNESS), ("underexposed", brightness < 30),
                              ("overexposed", brightness > 225)) if bad]
    return {"sharpness": round(sharpness, 1), "brightness": round(brightness, 1), "flags": flags,
            "usable": not flags}


def footprint(lat, lon, altitude_m, width, height, hfov_deg=DEFAULT_HFOV_DEG):
    """Approximate ground footprint (GeoJSON polygon) assuming a nadir view over
    flat terrain and that ``altitude_m`` is height above ground."""
    if None in (lat, lon, altitude_m, width, height) or altitude_m <= 0:
        return None
    ground_w = 2 * altitude_m * math.tan(math.radians(hfov_deg) / 2)
    ground_h = ground_w * height / width
    dlat = (ground_h / 2) / 111_320.0
    dlon = (ground_w / 2) / (111_320.0 * max(0.01, math.cos(math.radians(lat))))
    ring = [[lon - dlon, lat - dlat], [lon + dlon, lat - dlat], [lon + dlon, lat + dlat],
            [lon - dlon, lat + dlat], [lon - dlon, lat - dlat]]
    return {"type": "Polygon", "coordinates": [[[round(x, 6), round(y, 6)] for x, y in ring]],
            "assumptions": "nadir view, flat terrain, altitude = height above ground",
            "ground_resolution_m": round(ground_w / width, 4)}


def geotiff_bounds(path):
    """WGS-84 bounds of a GeoTIFF; needs the optional ``rasterio`` package."""
    try:
        import rasterio
        from rasterio.warp import transform_bounds
    except ImportError as exc:
        raise RuntimeError("GeoTIFF support needs rasterio (pip install rasterio)") from exc
    with rasterio.open(path) as src:
        if src.crs is None:
            return None
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
        return {"west": west, "south": south, "east": east, "north": north, "crs": str(src.crs),
                "resolution": src.res}


def describe(path, provider=None, licence=None, hfov_deg=DEFAULT_HFOV_DEG):
    meta = read_metadata(path)
    meta["quality"] = quality(path)
    meta["footprint"] = footprint(meta["latitude"], meta["longitude"], meta["altitude_m"], meta["width"],
                                  meta["height"], hfov_deg)
    meta["provenance"] = {"provider": provider, "licence": licence,
                          "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "authenticity": "unverified: EXIF metadata can be edited; the SHA-256 identifies this "
                                          "exact file only"}
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        try:
            meta["geotiff_bounds"] = geotiff_bounds(path)
        except RuntimeError as exc:
            meta["geotiff_bounds"] = {"unavailable": str(exc)}
    return meta


def ingest(folder, provider=None, licence=None, manifest=MANIFEST):
    rows = [describe(p, provider, licence) for p in sorted(Path(folder).rglob("*"))
            if p.suffix.lower() in IMAGE_SUFFIXES]
    paths.atomic_write_jsonl(manifest, rows)
    return rows


def to_evidence(meta, claim):
    """EvidenceRecord for an image near a claim, or None when it has no position."""
    if not meta.get("has_gps"):
        return None
    distance = hours = None
    if claim.get("latitude") not in (None, ""):
        distance = round(ea.geodesic_km(float(claim["latitude"]), float(claim["longitude"]), meta["latitude"],
                                        meta["longitude"]), 3)
    if meta.get("captured_at") and claim.get("event_date"):
        captured = datetime.fromisoformat(meta["captured_at"])
        hours = round((captured - datetime.fromisoformat(str(claim["event_date"])[:10])).total_seconds() / 3600, 1)
    fp = meta.get("footprint") or {}
    return ea.EvidenceRecord(
        source_name="Aerial / drone imagery", product_id=meta["file"], source_reference=f"sha256:{meta['sha256']}",
        independence_group="aerial_imagery", family=str(meta.get("camera") or "unknown camera"), relation="neutral",
        assertion_addressed="image of the area; requires human interpretation",
        claim_categories=("wildfire", "flood"), observation_id=meta["sha256"][:16],
        observation_time=meta.get("captured_at"), latitude=meta["latitude"], longitude=meta["longitude"],
        geometry={k: fp[k] for k in ("type", "coordinates")} if fp else None,
        spatial_resolution_m=fp.get("ground_resolution_m"), quality_flags=meta["quality"],
        quality=1.0 if meta["quality"]["usable"] else 0.4, distance_km=distance, time_offset_hours=hours,
        limitations=("Capture time and position come from editable EXIF metadata.",
                     "Shows conditions at one moment from one viewpoint."))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["ingest"])
    ap.add_argument("folder")
    ap.add_argument("--provider")
    ap.add_argument("--licence")
    a = ap.parse_args(argv)
    rows = ingest(a.folder, a.provider, a.licence)
    print(json.dumps({"images": len(rows), "with_gps": sum(r["has_gps"] for r in rows),
                      "usable_quality": sum(r["quality"]["usable"] for r in rows), "manifest": str(MANIFEST)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
