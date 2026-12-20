"""Generate a fictional workshop manual for the runnable example."""

import argparse
from pathlib import Path

import pymupdf

SECTIONS = (
    ("910-01", "Atlas Front Module", "Atlas front module fastener", "17 Nm"),
    ("910-02", "Atlas Rear Module", "Atlas rear module fastener", "23 Nm"),
    ("910-03", "Boreal Reservoir", "Boreal coolant reservoir capacity", "1.6 L"),
    ("910-04", "Cinder Coupling", "Cinder coupling clearance", "0.8 mm"),
    ("910-05", "Dune Latch", "Dune service latch fastener", "11 Nm"),
    ("910-06", "Ember Carrier", "Ember sensor carrier part number", "DEMO-EC-42"),
    ("910-07", "Frost Spacer", "Frost spacer thickness", "3.2 mm"),
    ("910-08", "Gale Transfer Tank", "Gale transfer tank capacity", "2.7 L"),
    ("910-09", "Harbor Link", "Harbor actuator link fastener", "29 Nm"),
    ("910-10", "Ivory Sleeve", "Ivory insulation sleeve material", "Silicone"),
    ("910-11", "Juniper Cover", "Juniper access cover fastener", "7 Nm"),
    ("910-12", "Kite Bracket", "Kite sensor bracket fastener", "13 Nm"),
)


def create_manual(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        document.set_metadata({"title": "Fable M1 synthetic workshop manual"})
        for section, title, component, specification in SECTIONS:
            page = document.new_page()
            page.insert_text(
                (54, 72),
                f"SECTION {section}: {title}\nSPECIFICATIONS",
            )
            page.insert_text((54, 126), f"{component}: {specification}")
            page.insert_text(
                (54, 760),
                "Fable M1 fictional demo. Values are invented for software testing.",
                fontsize=9,
            )
        document.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/demo/synthetic-workshop.pdf")
    )
    args = parser.parse_args()
    create_manual(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
