"""milestone 1: building the YUAG asian art dataset.

input: --ids-csv FILE with an `object_id` column (optional `on_view` column), from our
milestone 1 list or from saved gallery search pages (python -m yuagle.ids_from_html).

for each object id the script:
  1. downloads the public IIIF manifest  https://manifests.collections.yale.edu/yuag/obj/<id>
     (title, maker, date, culture, medium, classification, department, rights, image list),
  2. keeps it only if department == "Asian Art" (--department / --no-dept-filter change this),
  3. gets the on-view status from the CSV's on_view column if there is one, otherwise from YUAG's own
     linked art record https://media.art.yale.edu/content/lux/obj/<id>.json (the feed yale's
     LUX system harvests). its "Access statement" says things like "Not on view". the raw text is
     saved in the access_statement column so it can be checked,
  4. downloads images through the IIIF image API at --size px:
     up to --views-onview images for on-view objects (extra angles help identify 3D objects),
     --views-offview images for everything else.

outputs (resumable, rerunning the same command skips finished work):
  data/metadata.csv
  data/images/<object_id>_<k>.jpg      (k = 0 is the primary catalog image)
  data/manifests/<object_id>.json      (raw caches)

example:
  python -m yuagle.scrape --ids-csv asian_art_ids.csv --out data --workers 8
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from .utils import coarse_class

MANIFEST_URL = "https://manifests.collections.yale.edu/yuag/obj/{oid}"
OBJECT_PAGE_URL = "https://artgallery.yale.edu/collections/objects/{oid}"
FEED_URL = "https://media.art.yale.edu/content/lux/obj/{oid}.json"   # YUAG linked art record

# manifest metadata label -> our column name
FIELD_MAP = {
    "title": "title", "creator(s)": "creators", "creator": "creators", "culture": "culture",
    "date": "date", "medium": "medium", "dimensions": "dimensions",
    "classification": "classification", "department": "department",
    "object number": "object_number", "creditline": "creditline",
    "copyright statement": "copyright",
}


def make_session(contact: str = "") -> requests.Session:
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"])
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=32))
    s.headers["User-Agent"] = f"YUAGle course project (Yale CPSC 480){' ' + contact if contact else ''}"
    return s


# ---------------------------------------------------------------------------
# IIIF manifest
# ---------------------------------------------------------------------------

def _first_text(lang_map) -> str:
    """IIIF v3 language maps look like {"en": ["..."]} (sometimes "none")."""
    if isinstance(lang_map, str):
        return lang_map
    if not isinstance(lang_map, dict):
        return ""
    for vals in lang_map.values():
        if vals:
            return "; ".join(str(v) for v in vals)
    return ""


def parse_manifest(m: dict, oid: int) -> dict:
    rec = {"object_id": oid, "label": _first_text(m.get("label", {})),
           "rights": m.get("rights", ""), "url": OBJECT_PAGE_URL.format(oid=oid)}
    for entry in m.get("metadata", []):
        key = _first_text(entry.get("label", {})).strip().lower()
        if key in FIELD_MAP:
            col = FIELD_MAP[key]
            val = re.sub(r"<[^>]+>", "", _first_text(entry.get("value", {}))).strip()
            rec[col] = f"{rec[col]}; {val}" if rec.get(col) else val
    rec["image_services"] = _image_services(m)
    rec["coarse_class"] = coarse_class(rec.get("classification", ""), rec.get("medium", ""))
    return rec


def _image_services(m: dict) -> list[str]:
    """walks canvases -> annotation pages -> annotations -> body and returns the IIIF image service ids."""
    out = []
    for canvas in m.get("items", []):
        for page in canvas.get("items", []):
            for anno in page.get("items", []):
                body = anno.get("body", {})
                bodies = body if isinstance(body, list) else [body]
                for b in bodies:
                    svc = b.get("service") or []
                    svc = svc if isinstance(svc, list) else [svc]
                    sid = next((x.get("@id") or x.get("id") for x in svc
                                if (x.get("@id") or x.get("id"))), None)
                    if sid is None and b.get("id"):
                        sid = re.sub(r"/full/.*$", "", b["id"])
                    if sid and sid not in out:
                        out.append(sid)
    return out


def iiif_image_url(service: str, size: int) -> str:
    return f"{service.rstrip('/')}/full/!{size},{size}/0/default.jpg"


def fetch_manifest(sess, oid: int, cache_dir: Path) -> dict | None:
    path = cache_dir / f"{oid}.json"
    if path.exists():
        return json.loads(path.read_text())
    r = sess.get(MANIFEST_URL.format(oid=oid), timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    path.write_text(r.text)
    return r.json()


# ---------------------------------------------------------------------------
# on-view status from YUAG's linked art record
# ---------------------------------------------------------------------------

def fetch_feed(sess, oid: int, cache_dir: Path) -> dict | None:
    path = cache_dir / f"{oid}.feed.json"
    if path.exists():
        return json.loads(path.read_text())
    try:
        r = sess.get(FEED_URL.format(oid=oid), timeout=30)
    except requests.RequestException:
        return None
    if r.status_code != 200 or not r.headers.get("content-type", "").startswith(("application/", "text/json")):
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    path.write_text(r.text)
    return data


def parse_feed(rec: dict) -> dict:
    """access statement(s) + set labels from a YUAG linked art object record.

    checked on a real record (dec 2026): {"content": "Not on view", classified_as "Access statement"},
    member_of "Asian Art Collection, Yale University Art Gallery". we didn't check the wording for on-view
    objects, so anything that isn't "not on view" but mentions view/gallery/floor
    counts as on view, other wording -> unknown (shows up in the access_statement column)."""
    access = []

    def walk(x):
        if isinstance(x, dict):
            labels = " ".join(str(c.get("_label", "")) for c in x.get("classified_as", []) if isinstance(c, dict))
            if "access statement" in labels.lower() and isinstance(x.get("content"), str):
                access.append(x["content"].strip())
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(rec)
    text = " | ".join(dict.fromkeys(a for a in access if a))
    t = text.lower()
    if re.search(r"not (currently )?on view", t) or "appointment" in t:   # "By appointment, Wurtele Study Center"
        on = False
    elif re.search(r"\bon view\b|\bgallery\b|\bfloor\b", t):
        on = True
    else:
        on = None
    sets = "; ".join(m.get("_label", "") for m in rec.get("member_of", []) if isinstance(m, dict))
    return {"access_statement": text, "collection_sets": sets, "on_view": on}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def download(sess, url: str, path: Path) -> bool:
    if path.exists() and path.stat().st_size > 0:
        return True
    try:
        r = sess.get(url, timeout=60)
        if r.status_code != 200 or not r.headers.get("content-type", "").startswith("image"):
            return False
        path.write_bytes(r.content)
        return True
    except requests.RequestException:
        return False


def process_object(sess, oid, args, out: Path, on_view_hint):
    m = fetch_manifest(sess, oid, out / "manifests")
    if m is None:
        return None
    rec = parse_manifest(m, oid)
    if not args.no_dept_filter and args.department.lower() not in rec.get("department", "").lower():
        return None
    rec["on_view"] = on_view_hint
    if on_view_hint is None and not args.no_feed:
        feed = fetch_feed(sess, oid, out / "manifests")
        if feed:
            rec.update(parse_feed(feed))
    n_views = args.views_onview if rec["on_view"] else args.views_offview
    paths = []
    for k, svc in enumerate(rec["image_services"][:n_views]):
        rel = f"images/{oid}_{k}.jpg"
        if download(sess, iiif_image_url(svc, args.size), out / rel):
            paths.append(rel)
    rec["n_images_available"] = len(rec.pop("image_services"))
    rec["image_paths"] = ";".join(paths)
    time.sleep(args.delay)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids-csv", required=True, help="CSV with object_id [and on_view] columns")
    ap.add_argument("--out", default="data")
    ap.add_argument("--department", default="Asian Art")
    ap.add_argument("--no-dept-filter", action="store_true")
    ap.add_argument("--size", type=int, default=800, help="max image side in px")
    ap.add_argument("--views-onview", type=int, default=4)
    ap.add_argument("--views-offview", type=int, default=1)
    ap.add_argument("--no-feed", action="store_true",
                    help="don't read on-view status from YUAG's Linked Art records")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--delay", type=float, default=0.05, help="seconds to sleep per object per worker")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N ids (for testing)")
    ap.add_argument("--contact", default="", help="your email, added to the User-Agent (polite scraping)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    sess = make_session(args.contact)

    ids_df = pd.read_csv(args.ids_csv)
    oids = ids_df["object_id"].astype(int).tolist()
    hints = {}
    if "on_view" in ids_df.columns:
        from .utils import _to_bool
        hints = {int(o): _to_bool(v) for o, v in zip(ids_df["object_id"], ids_df["on_view"])}
    if args.limit:
        oids = oids[: args.limit]
    print(f"{len(oids)} candidate object ids")

    recs = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(process_object, sess, oid, args, out, hints.get(oid)): oid for oid in oids}
        for f in tqdm(as_completed(futs), total=len(futs), desc="objects"):
            try:
                rec = f.result()
            except Exception as e:  # keep going, report at the end
                print(f"  ! object {futs[f]}: {e}")
                continue
            if rec:
                recs.append(rec)

    if not recs:
        raise SystemExit("No objects saved. Check the errors above (no internet on this node? wrong ids? "
                         "--department filter too strict?). Try: --limit 5 --workers 1 to debug.")
    df = pd.DataFrame(recs).sort_values("object_id")
    cols = ["object_id", "title", "creators", "culture", "date", "medium", "classification",
            "coarse_class", "department", "object_number", "on_view", "dimensions", "creditline",
            "copyright", "rights", "url", "label", "access_statement", "collection_sets",
            "n_images_available", "image_paths"]
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(out / "metadata.csv", index=False)

    has_img = df["image_paths"].str.len() > 0
    print(f"\nSaved {len(df)} objects to {out/'metadata.csv'}")
    print(f"  with >=1 image : {has_img.sum()}")
    print(f"  on view        : {(df['on_view'] == True).sum()}")
    print(f"  not on view    : {(df['on_view'] == False).sum()}")
    print(f"  unknown status : {df['on_view'].isna().sum()}")
    print("  coarse classes :", df["coarse_class"].value_counts().to_dict())
    if "access_statement" in df.columns and df["access_statement"].fillna("").str.len().gt(0).any():
        print("  access statements (from YUAG records):",
              df["access_statement"].fillna("").replace("", "(none)").value_counts().head(8).to_dict())
    if df["on_view"].isna().mean() > 0.5 or (df["on_view"] == True).sum() == 0:
        print("\n  WARNING: on-view status is unknown for most objects. Check the access statements above;\n"
              "  if on-view objects use wording this script doesn't recognise, add an on_view column to\n"
              "  --ids-csv (e.g. from the website's 'On view' filter via yuagle.ids_from_html) and rerun.")
    return df


if __name__ == "__main__":
    main()
