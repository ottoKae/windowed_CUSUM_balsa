"""Render the three final manuscript figures used by the README."""
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[2]
FIGURES = (
    ("fig02_workflow.pdf", "figure02_workflow.png"),
    # The paper's figure numbers differ from the older PDF filename prefixes.
    ("fig07_national_harvest_patterns.pdf", "figure06_national_harvest_patterns.png"),
    ("fig06_stand_harvest_histories.pdf", "figure07_stand_harvest_histories.png"),
)


def main() -> None:
    output = ROOT / "docs/assets"
    output.mkdir(parents=True, exist_ok=True)
    for source, destination in FIGURES:
        with fitz.open(ROOT / "manuscript_JAG/figures" / source) as document:
            page = document[0]
            scale = 2400 / page.rect.width
            image = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB, alpha=False
            )
            image.save(output / destination)
            print(f"{destination}: {image.width} x {image.height}")


if __name__ == "__main__":
    main()
