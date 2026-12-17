#!/usr/bin/env python3
"""Extract TimeCSL paper figures from local PDF for dashboard Overview."""
from __future__ import annotations

import io
import os
from pathlib import Path

from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
PDF = ROOT / ".tmp_figs" / "timecsl.pdf"
OUT_TMP = ROOT / ".tmp_figs"
OUT_STATIC = ROOT / "dashboard" / "static" / "figures"


def main() -> None:
    OUT_TMP.mkdir(parents=True, exist_ok=True)
    OUT_STATIC.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(str(PDF))
    print("pages", len(reader.pages))
    n = 0
    saved = []
    for pi, page in enumerate(reader.pages):
        resources = page.get("/Resources")
        if not resources:
            continue
        resources = resources.get_object()
        xobj = resources.get("/XObject")
        if not xobj:
            continue
        xobj = xobj.get_object()
        for name in xobj:
            obj = xobj[name].get_object()
            if obj.get("/Subtype") != "/Image":
                continue
            w, h = int(obj["/Width"]), int(obj["/Height"])
            data = obj.get_data()
            filt = obj.get("/Filter")
            print(f"page{pi+1} {name} {w}x{h} filter={filt} bytes={len(data)}")
            path = None
            try:
                filters = filt if isinstance(filt, list) else [filt]
                if "/DCTDecode" in filters:
                    img = Image.open(io.BytesIO(data))
                    path = OUT_TMP / f"p{pi+1}_{n}.jpg"
                    img.save(path)
                elif "/JPXDecode" in filters:
                    img = Image.open(io.BytesIO(data))
                    path = OUT_TMP / f"p{pi+1}_{n}.png"
                    img.save(path)
                elif w * h * 3 == len(data):
                    img = Image.frombytes("RGB", (w, h), data)
                    path = OUT_TMP / f"p{pi+1}_{n}.png"
                    img.save(path)
                elif w * h == len(data):
                    img = Image.frombytes("L", (w, h), data)
                    path = OUT_TMP / f"p{pi+1}_{n}.png"
                    img.save(path)
                else:
                    print("  skip decode")
                    continue
                print("  saved", path, img.size)
                saved.append((pi + 1, path, img.size))
                n += 1
            except Exception as e:
                print("  decode fail", e)

    # Heuristic: largest wide image on early pages = pipeline / radar
    if saved:
        by_area = sorted(saved, key=lambda t: t[2][0] * t[2][1], reverse=True)
        print("largest:", by_area[:5])
        # copy top candidates with readable names for manual pick
        for i, (pg, path, size) in enumerate(by_area[:6]):
            dest = OUT_STATIC / f"timecsl_cand_{i}_p{pg}_{size[0]}x{size[1]}{path.suffix}"
            Image.open(path).save(dest)
            print("cand", dest)


if __name__ == "__main__":
    main()
