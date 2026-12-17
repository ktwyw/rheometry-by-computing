"""Copy the curated README gallery figures out of the executed notebooks into docs/images (never redrawn).

Exports the exact 19 curated figures displayed in README.md (one flagship pick per
chapter plus the Chapter 1 verification figure heading the independent-checks table),
and removes any stale unreferenced chapter gallery PNGs from docs/images/.
"""

from __future__ import annotations

import base64
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"

# Curated 19-figure gallery referenced in README.md (chapter -> 1-based figure indices)
CURATED_GALLERY: dict[str, tuple[int, ...]] = {
    "01": (2, 3),
    "02": (2,),
    "03": (1,),
    "04": (1,),
    "05": (1,),
    "06": (1,),
    "07": (2,),
    "08": (2,),
    "09": (2,),
    "10": (3,),
    "11": (1,),
    "12": (1,),
    "13": (2,),
    "14": (2,),
    "15": (2,),
    "16": (1,),
    "17": (2,),
    "18": (2,),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    expected: set[str] = set()
    for nb_path in sorted((ROOT / "notebooks").glob("*/*.ipynb")):
        chapter = nb_path.stem.split("_")[0]
        wanted = set(CURATED_GALLERY.get(chapter, ()))
        nb = nbformat.read(nb_path, as_version=4)
        k = 0
        exported: list[str] = []
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            for out in cell.outputs:
                if out.output_type == "display_data" and "image/png" in out.data:
                    k += 1
                    if k in wanted:
                        raw = out.data["image/png"]
                        if isinstance(raw, list):
                            raw = "".join(raw)
                        fname = f"ch{chapter}_fig{k}.png"
                        (OUT / fname).write_bytes(base64.b64decode(raw))
                        expected.add(fname)
                        exported.append(fname)
        missing = sorted(wanted - {int(f.split("fig")[1].split(".")[0]) for f in exported})
        if missing:
            raise RuntimeError(f"{nb_path.name}: expected figure indices {missing} not found (total {k})")
        print(f"{nb_path.name}: {k} figures -> exported {', '.join(exported)}")

    # Remove stale unreferenced chapter PNGs so docs/images stays tightly curated
    removed = 0
    for png in sorted(OUT.glob("ch*_fig*.png")):
        if png.name not in expected:
            png.unlink()
            removed += 1
    print(f"Total curated gallery PNGs: {len(expected)} (removed {removed} unreferenced PNGs)")


if __name__ == "__main__":
    main()
