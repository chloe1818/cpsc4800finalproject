"""gets YUAG object ids (and on-view status) from saved search result pages.

the gallery website's own filters (department = asian art, on view) give the exact
230 on-view / ~8.5k off-view split from the proposal. the pages go in two folders:
  pages_all/     results pages for department = asian art (saved as "webpage, HTML only")
  pages_onview/  the same search with the "on view" filter added
(a .txt file with the result links pasted in works too, anything with /collections/objects/<id> links)

  python -m yuagle.ids_from_html --all pages_all/* --onview pages_onview/* --out asian_art_ids.csv
  python -m yuagle.scrape --ids-csv asian_art_ids.csv --out data

--all is optional: the on-view pages alone give the ~230 on-view objects, and any extra asian art
pages (or a team CSV) add to the off-view pool used for the recommendations.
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
    if a.onview:   # True for objects on the on-view pages, blank = let the scraper read YUAG's record
        df["on_view"] = ["True" if o in on else "" for o in df.object_id]
    df.to_csv(a.out, index=False)
    print(f"{len(df)} ids ({len(on)} on view) -> {a.out}")


if __name__ == "__main__":
    main()
