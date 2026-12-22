"""Get YUAG object IDs (and on-view status) from saved search-result pages.

The gallery website's own filters (Department = Asian Art, On view) are the easiest way to get
the exact 230 on-view / ~8.5k off-view split from the proposal. In a browser:
  1. Search the collection with Department = Asian Art. Save each results page
     (Ctrl/Cmd+S, "Webpage, HTML only") into  pages_all/
  2. Add the "On view" filter and save those pages into  pages_onview/
     (or just copy-paste the result links into a .txt file - anything containing
      /collections/objects/<id> links works)
Then:
  python -m yuagle.ids_from_html --all pages_all/* --onview pages_onview/* --out asian_art_ids.csv
  python -m yuagle.scrape --ids-csv asian_art_ids.csv --out data

--all is optional: on-view pages alone give the ~230 on-view objects; add as many plain Asian Art
pages (or your team's CSV) as you like for the off-view pool used by the recommendations.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

PAT = re.compile(r"collections?/objects/(\d+)")


def ids_in(files) -> set[int]:
    out = set()
    for f in files:
        p = Path(f)
        if p.suffix.lower() == ".csv":
            out |= set(pd.read_csv(p)["object_id"].astype(int))
        else:
            out |= {int(m) for m in PAT.findall(p.read_text(errors="ignore"))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", nargs="*", default=[], help="saved pages / .txt / .csv with Asian Art ids")
    ap.add_argument("--onview", nargs="*", default=[], help="saved pages with the On-view filter applied")
    ap.add_argument("--out", default="asian_art_ids.csv")
    a = ap.parse_args(argv)
    all_ids, on = ids_in(a.all), ids_in(a.onview)
    all_ids |= on
    df = pd.DataFrame({"object_id": sorted(all_ids)})
    if a.onview:   # True for objects on the on-view pages; blank = let the scraper read YUAG's record
        df["on_view"] = ["True" if o in on else "" for o in df.object_id]
    df.to_csv(a.out, index=False)
    print(f"{len(df)} ids ({len(on)} on view) -> {a.out}")


if __name__ == "__main__":
    main()
