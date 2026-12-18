#!/usr/bin/env python3
"""Build Bowie cutouts for the app.

Reads tools/sources.json, downloads each source image, removes the background
with rembg, crops to the subject, and writes:

    assets/bowie/<id>.webp      RGBA cutout
    assets/bowie/manifest.json  anchors + attribution for the app

Setup (once):
    python3 -m venv tools/.venv
    tools/.venv/bin/pip install "rembg[cpu]"
Run:
    tools/.venv/bin/python tools/prepare_cutouts.py [--model isnet-general-use] [--only id,id]
"""
import argparse
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from rembg import new_session, remove

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "tools" / "sources.json"
CACHE = ROOT / "tools" / "cache"
OUT = ROOT / "assets" / "bowie"
UA = {"User-Agent": "Mozilla/5.0 (bowify asset tool)"}
MAX_H = 640  # cutout height cap; the app downsizes further as needed


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def resolve_gallery_urls(page_url: str) -> dict:
    html = fetch(page_url).decode("utf-8", "replace")
    urls = set(re.findall(r'https://images\.squarespace-cdn\.com/[^"\'\s)]+\.(?:jpe?g|png)', html))
    return {u.rsplit("/", 1)[-1]: u for u in urls}


def bleed_edges(cut: Image.Image) -> Image.Image:
    """Replace RGB under (semi)transparent pixels with nearby subject colors, so
    texture filtering in the app never mixes in the old background."""
    from PIL import ImageFilter
    arr = np.asarray(cut).astype(np.float32) / 255.0
    rgb, a = arr[..., :3], arr[..., 3:4]
    solid = (a > 0.9).astype(np.float32)
    acc_rgb = np.zeros_like(rgb)
    acc_w = np.zeros_like(a)
    prem = Image.fromarray(np.uint8(np.clip(rgb * solid * 255, 0, 255)))
    wim = Image.fromarray(np.uint8(solid[..., 0] * 255))
    for radius in (1, 3, 8, 20):
        bl_rgb = np.asarray(prem.filter(ImageFilter.GaussianBlur(radius))).astype(np.float32) / 255
        bl_w = np.asarray(wim.filter(ImageFilter.GaussianBlur(radius))).astype(np.float32)[..., None] / 255
        take = (acc_w < 1e-3) & (bl_w > 1e-3)
        acc_rgb = np.where(take, bl_rgb / np.maximum(bl_w, 1e-6), acc_rgb)
        acc_w = np.where(take, 1.0, acc_w)
    fill = np.where(acc_w > 0, acc_rgb, rgb)
    out_rgb = np.where(a > 0.9, rgb, fill)
    out = np.concatenate([np.clip(out_rgb, 0, 1), a], axis=-1)
    return Image.fromarray(np.uint8(np.round(out * 255)), "RGBA")


def anchors(alpha: np.ndarray, pose: str) -> dict:
    """Anchor points in normalized cutout coordinates (0..1)."""
    h, w = alpha.shape
    solid = alpha > 128
    rows = np.where(solid.any(axis=1))[0]
    top = int(rows[0])
    # Head: centroid of the top 12% of the figure.
    head_band = solid[top: top + max(4, int(0.12 * h))]
    ys, xs = np.nonzero(head_band)
    head = (float(xs.mean()) / w, (top + float(ys.mean())) / h)
    # Feet / base: centroid of the lowest 4% of the figure.
    bot = int(rows[-1])
    base_band = solid[max(0, bot - max(3, int(0.04 * h))): bot + 1]
    ys, xs = np.nonzero(base_band)
    base = (float(xs.mean()) / w, 1.0)
    return {
        "head": [round(head[0], 4), round(head[1], 4)],
        "base": [round(base[0], 4), round(base[1], 4)],
        # A bust's bottom edge is a hard crop: the app hides it behind the frame edge.
        "cropped_bottom": pose == "bust",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="isnet-general-use",
                    help="rembg model (e.g. isnet-general-use, birefnet-portrait, u2net_human_seg)")
    ap.add_argument("--only", default="", help="comma-separated ids to rebuild")
    args = ap.parse_args()

    src = json.loads(SOURCES.read_text())
    only = set(filter(None, args.only.split(",")))
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"images": []}
    by_id = {m["id"]: m for m in manifest["images"]}

    gallery = None
    session = new_session(args.model)

    for item in src["images"]:
        if only and item["id"] not in only:
            continue
        url = item.get("url")
        if not url:
            if gallery is None:
                gallery = resolve_gallery_urls(src["gallery_page"])
            url = gallery.get(item["file"])
            if not url:
                print(f"!! {item['id']}: {item['file']} not found on gallery page", file=sys.stderr)
                continue

        raw_path = CACHE / f"{item['id']}{Path(url).suffix}"
        if not raw_path.exists():
            raw_path.write_bytes(fetch(url))
        img = Image.open(raw_path).convert("RGB")

        cut = remove(img, session=session, post_process_mask=True)
        a = np.asarray(cut.getchannel("A"))
        ys, xs = np.nonzero(a > 16)
        pad = 2
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad),
               min(img.width, xs.max() + pad + 1), min(img.height, ys.max() + pad + 1))
        cut = cut.crop(box)
        if cut.height > MAX_H:
            cut = cut.resize((round(cut.width * MAX_H / cut.height), MAX_H), Image.LANCZOS)

        cut = bleed_edges(cut)
        out_file = OUT / f"{item['id']}.webp"
        cut.save(out_file, "WEBP", quality=88, method=6)

        by_id[item["id"]] = {
            "id": item["id"],
            "src": f"assets/bowie/{out_file.name}",
            "width": cut.width,
            "height": cut.height,
            "pose": item["pose"],
            "year": item.get("year"),
            "anchors": anchors(np.asarray(cut.getchannel("A")), item["pose"]),
            "credit": {
                "photographer": item.get("photographer"),
                "source_url": url,
                "source_page": item.get("source_page", src["gallery_page"]),
                "license": item.get("license", src["default_license"]),
            },
        }
        print(f"ok {item['id']:18} {cut.width}x{cut.height}")

    order = [i["id"] for i in src["images"]]
    manifest["images"] = [by_id[i] for i in order if i in by_id]
    manifest["generated_with"] = f"rembg/{args.model}"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {manifest_path.relative_to(ROOT)} ({len(manifest['images'])} images)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
