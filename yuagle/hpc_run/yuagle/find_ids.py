"""Find every Asian Art object automatically - no manual page saving.

Goes through YUAG's public Linked Art object records
    https://media.art.yale.edu/content/lux/obj/<id>.json
(the feed Yale's own LUX system harvests) for object ids 1, 2, 3, ... and keeps every object
whose record says it belongs to the "Asian Art Collection". The same record gives the
on-view status ("Not on view" / gallery location), so the output already has on_view.

Saves progress after every chunk, so if it is interrupted just run it again and it resumes.
Stops by itself after a long stretch of ids with no objects at all (past the highest id).

  python -m yuagle.find_ids --out asian_art_ids.csv --progress scan_progress.json --workers 12
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from .scrape import FEED_URL, make_session, parse_feed


def check(sess, oid: int):
    """-> (oid, kind, on_view, access_statement); kind in asian/other/missing/error."""
    try:
        r = sess.get(FEED_URL.format(oid=oid), timeout=30)
    except requests.RequestException:
        return oid, "error", None, ""
    if r.status_code in (404, 410):
        return oid, "missing", None, ""
    if r.status_code != 200:
        return oid, "error", None, ""
    try:
        rec = r.json()
    except ValueError:
        return oid, "error", None, ""
    if rec.get("type") not in (None, "HumanMadeObject"):
        return oid, "other", None, ""
    info = parse_feed(rec)
    kind = "asian" if "asian art" in info["collection_sets"].lower() else "other"
    return oid, kind, info["on_view"], info["access_statement"]


def write_csv(state, out_csv):
    rows = [{"object_id": int(o), "on_view": "" if v[0] is None else bool(v[0]), "access_statement": v[1]}
            for o, v in state["found"].items()]
    df = pd.DataFrame(rows, columns=["object_id", "on_view", "access_statement"]).sort_values("object_id")
    df.to_csv(out_csv, index=False)
    return df


def scan(out_csv, progress_path, start=1, end=None, workers=12, chunk=5000, stop_after_empty=40000,
         session=None):
    progress_path = Path(progress_path)
    state = json.loads(progress_path.read_text()) if progress_path.exists() else \
        {"next_id": start, "found": {}, "errors": [], "last_hit": 0, "checked": 0}
    sess = session or make_session()
    t0, n0 = time.time(), state["checked"]
    if state["next_id"] > start:
        print(f"resuming at id {state['next_id']:,} ({len(state['found']):,} Asian Art objects so far)")

    def run(ids):
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda i: check(sess, i), ids))

    while True:
        lo = state["next_id"]
        hi = lo + chunk if end is None else min(lo + chunk, end + 1)
        if lo > (end or float("inf")):
            break
        for oid, kind, on, acc in run(range(lo, hi)):
            if kind in ("asian", "other"):
                state["last_hit"] = max(state["last_hit"], oid)
            if kind == "asian":
                state["found"][str(oid)] = [on, acc]
            elif kind == "error":
                state["errors"].append(oid)
        state["next_id"] = hi
        state["checked"] += hi - lo
        progress_path.write_text(json.dumps(state))
        write_csv(state, out_csv)
        rate = (state["checked"] - n0) / max(time.time() - t0, 1e-6)
        n_on = sum(1 for v in state["found"].values() if v[0] is True)
        print(f"checked ids up to {hi - 1:,} | Asian Art found: {len(state['found']):,} (on view {n_on}) | "
              f"highest object id seen: {state['last_hit']:,} | {rate:.0f} ids/s", flush=True)
        if end is None and state["last_hit"] and hi - state["last_hit"] > stop_after_empty:
            print(f"no objects in the last {stop_after_empty:,} ids - reached the end")
            break

    if state["errors"]:   # one retry pass for network errors
        errs = sorted(set(state["errors"]))
        print(f"retrying {len(errs)} ids that failed ...")
        state["errors"] = []
        for oid, kind, on, acc in run(errs):
            if kind == "asian":
                state["found"][str(oid)] = [on, acc]
            elif kind == "error":
                state["errors"].append(oid)
        progress_path.write_text(json.dumps(state))
    df = write_csv(state, out_csv)
    print(f"\nDONE: {len(df):,} Asian Art objects -> {out_csv}")
    print("  on view:", int((df.on_view == True).sum()), "| not on view:", int((df.on_view == False).sum()),
          "| unknown:", int((df.on_view == "").sum() + df.on_view.isna().sum()))
    print("  access statements:", df.access_statement.fillna("").replace("", "(none)").value_counts().head(8).to_dict())
    if state["errors"]:
        print(f"  {len(state['errors'])} ids still failed (network) - rerun to retry them")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="asian_art_ids.csv")
    ap.add_argument("--progress", default="scan_progress.json")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None, help="last id to check (default: stop automatically)")
    ap.add_argument("--workers", type=int, default=12, help="parallel requests (keep it modest)")
    ap.add_argument("--chunk", type=int, default=5000)
    a = ap.parse_args(argv)
    return scan(a.out, a.progress, start=a.start, end=a.end, workers=a.workers, chunk=a.chunk)


if __name__ == "__main__":
    main()
