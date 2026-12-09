"""Download the website's background photos into docs/img/ (run by the deploy workflow).

Every photo is in the public domain:
  - FEMA photos are works of the U.S. federal government (via Wikimedia Commons).
  - NASA photos (taken from the International Space Station) are not copyrighted.
Credits are shown on the website's Roadmap page and in the footer.

Usage:  python scripts/fetch_site_images.py
"""
import io
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "docs" / "img"
UA = "BanjirAI-site-builder/1.0 (https://github.com/hamzafarooq89/banjirai)"
MAX_W = 2400

COMMONS = "https://commons.wikimedia.org/wiki/Special:FilePath/{}?width=2560"
NASA = "https://images-assets.nasa.gov/image/{0}/{0}~{1}.jpg"

PHOTOS = {
    # file name             : list of source URLs to try, in order
    "flood-road.jpg": [COMMONS.format(urllib.parse.quote("FEMA - 34582 - Flooded road in rural Missouri.jpg"))],
    "rescue-team.jpg": [COMMONS.format(urllib.parse.quote(
        "FEMA - 14561 - Photograph by Jocelyn Augustino taken on 08-31-2005 in Louisiana.jpg"))],
    "search-rescue.jpg": [COMMONS.format(urllib.parse.quote("FEMA - 40395 - Search and Rescue volunteers in Minnesota.jpg"))],
    "airboat-rescue.jpg": [COMMONS.format(urllib.parse.quote(
        "FEMA - 17226 - Photograph by Jocelyn Augustino taken on 08-30-2005 in Louisiana.jpg"))],
    "kelantan-river.jpg": [NASA.format("iss073e0818426", "orig"), NASA.format("iss073e0818426", "large")],
    "typhoon.jpg": [NASA.format("iss073e0764640", "orig"), NASA.format("iss073e0764640", "large")],
    "kuala-lumpur.jpg": [NASA.format("iss073e0763824", "orig"), NASA.format("iss073e0763824", "large")],
    "city-lights.jpg": [NASA.format("iss071e604388", "orig"), NASA.format("iss071e604388", "large")],
}


def fetch(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            print(f"  attempt {i + 1} failed: {e}")
            time.sleep(2 * (i + 1))
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, urls in PHOTOS.items():
        dest = OUT / name
        if dest.exists() and dest.stat().st_size > 50_000:
            print(f"{name}: cached")
            continue
        for url in urls:
            print(f"{name}: {url}")
            data = fetch(url)
            if not data:
                continue
            try:
                img = Image.open(io.BytesIO(data)).convert("RGB")
            except Exception as e:  # noqa: BLE001
                print(f"  not an image: {e}")
                continue
            if img.width > MAX_W:
                img = img.resize((MAX_W, round(img.height * MAX_W / img.width)), Image.LANCZOS)
            img.save(dest, "JPEG", quality=80, optimize=True, progressive=True)
            print(f"  saved {img.width}x{img.height}, {dest.stat().st_size // 1024} KB")
            break
        else:
            missing.append(name)
    if missing:
        # The site still works without a photo (it falls back to a colour gradient).
        print("WARNING: could not download:", ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
