"""Inputs of every study: the address of the WorldPop rasters, a resumable download and the check of ``additional_data``."""

from __future__ import annotations

from pathlib import Path

import requests

#: WorldPop 2025 constrained population, 100 m (R2025A), one GeoTIFF per country (ISO3 code).
WORLDPOP_URL = "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/2025/{ISO}/v1/100m/constrained/{iso}_pop_2025_CN_100m_R2025A_v1.tif"


def fetch_file(url: str, dest: Path) -> None:
    """Resumable download to `dest` (via `<dest>.part`, renamed only when complete)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 6):
        try:
            done = part.stat().st_size if part.exists() else 0
            with requests.get(url, stream=True, timeout=120, headers={"Range": f"bytes={done}-"} if done else {}) as r:
                if r.status_code == 416:
                    break
                r.raise_for_status()
                with open(part, "ab" if (done and r.status_code == 206) else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            break
        except requests.RequestException as exc:
            print(f"[inputs] attempt {attempt} of {url} failed ({exc})", flush=True)
            if attempt == 5:
                raise
    part.rename(dest)


def require_additional_data(study: Path) -> Path:
    """The study's ``additional_data`` folder: hand-made or manually obtained files that no code can download.

    Raises:
        SystemExit: The folder is missing or empty: the study can not be reproduced without it.
    """
    folder = Path(study) / "additional_data"
    if not folder.is_dir() or not any(folder.iterdir()):
        raise SystemExit(f"{folder} is missing. It holds data that can not be downloaded; the study does not run without it: ask its authors for a copy.")
    return folder
