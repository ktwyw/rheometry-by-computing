"""Copy the figures that the README shows out of the executed notebooks into docs/images (never redrawn).

The first two figures of every chapter go to the gallery; the checks figure of Chapter 1 heads the checks table.
"""

from __future__ import annotations

import base64
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    for nb_path in sorted((ROOT / "notebooks").glob("*/*.ipynb")):
        chapter = nb_path.stem.split("_")[0]
        nb = nbformat.read(nb_path, as_version=4)
        k = 0
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue
            for out in cell.outputs:
                if out.output_type == "display_data" and "image/png" in out.data:
                    k += 1
                    if k <= 2 or chapter == "01":
                        raw = out.data["image/png"]
                        if isinstance(raw, list):
                            raw = "".join(raw)
                        (OUT / f"ch{chapter}_fig{k}.png").write_bytes(base64.b64decode(raw))
        print(nb_path.name, k, "figures")


if __name__ == "__main__":
    main()
