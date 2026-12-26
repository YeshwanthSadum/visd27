"""Download the model weights and test videos that are not stored in git.

Usage:
    python scripts/download_assets.py              # weights + CCTV clips + web sample clips
    python scripts/download_assets.py --only models
    python scripts/download_assets.py --only cctv --only web

Respects the usual https_proxy / http_proxy environment variables.
Already-downloaded files are skipped. Check each source's licence before using
the files for anything other than local testing (see README > Licensing).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HF = "https://huggingface.co"
VISIFIRE = "http://signal.ee.bilkent.edu.tr/VisiFire/Demo"

MODELS = {
    # YOLO11s fire/smoke (no stated licence or training data: demo only)
    "models/firedetect-11s.pt": f"{HF}/leeyunjai/yolo11-firedetect/resolve/main/firedetect-11s.pt",
    # RT-DETR-L fire/smoke trained on FASDD_CV (demo only)
    "models/fire_rtdetr.pt": f"{HF}/seawsurf/fire_rtdetr/resolve/main/fire_rtdetr.pt",
}

# Bilkent VisiFire sample clips (Toreyin et al.), fixed-camera CCTV.
_SMOKE = ["CarLights1", "CarLights2", "ShorterIsyamNight", "sBehindtheFence", "sBtFence2", "sEmptyR1",
          "sEmptyR2", "sMoky", "sParkingLot", "sWasteBasket", "sWindow"]
_FIRE = ["40m_PanFire_20060824", "ForestFire1", "barbeq", "controlled1", "controlled2", "controlled3",
         "fBackYardFire", "fire1", "forest1"]
CCTV = {f"data/cctv/visifire/{n}.avi": f"{VISIFIRE}/SmokeClips/{n}.avi" for n in _SMOKE}
CCTV |= {f"data/cctv/visifire/{n}.avi": f"{VISIFIRE}/FireClips/{n}.avi" for n in _FIRE}
CCTV["data/cctv/visifire/Pelco_Colakli.avi"] = f"{VISIFIRE}/ForestSmoke/Pelco_Colakli.avi"

# Web/stock clips from the HF dataset zwanderer/smolvlm2-fire-videos (pipeline smoke test only).
_DS = f"{HF}/datasets/zwanderer/smolvlm2-fire-videos/resolve/main/videos"
_WEB_FIRE = ["0c49baf8-38e711ad", "16714831-hd_1080_1920_30fps", "1838133792", "2202322837", "2392279700",
             "240_F_1243984490_0VnKlJGRR1o1RUgnFdQmENnp8xIPEMgT_ST"]
_WEB_NON = ["1816720483_clip_001", "1870284209_clip_003", "1885952980_clip_003", "1946578184_clip_003",
            "fire28_clip_007"]
WEB = {f"data/sample_videos/fire_{n}.mp4": f"{_DS}/fire/{n}.mp4" for n in _WEB_FIRE}
WEB |= {f"data/sample_videos/non_fire_{n}.mp4": f"{_DS}/non_fire/{n}.mp4" for n in _WEB_NON}

GROUPS = {"models": MODELS, "cctv": CCTV, "web": WEB}


def fetch(rel: str, url: str) -> bool:
    dest = ROOT / rel
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  skip  {rel} (exists)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "visd27-asset-downloader"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
        print(f"  ok    {rel} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    except Exception as e:  # noqa: BLE001 - report and continue with the rest
        tmp.unlink(missing_ok=True)
        print(f"  FAIL  {rel}: {e}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", choices=list(GROUPS), help="download only this group (repeatable)")
    args = ap.parse_args()
    failed = 0
    for name in args.only or list(GROUPS):
        print(f"[{name}]")
        failed += sum(not fetch(rel, url) for rel, url in GROUPS[name].items())
    if not args.only or "cctv" in args.only:
        print("note: TunnelAccident2.avi (in eval/manifest_cctv.csv) has no public download; "
              "the benchmark skips clips that are missing.")
    print("done" if not failed else f"done with {failed} failure(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
