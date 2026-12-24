"""Offline tests for reading the care sheets. No embedding calls."""

from plantpal.ingestion.loader import load_plants, parse_front_matter


def test_parse_front_matter():
    assert parse_front_matter("---\nid: x\nlight: low\n---\nbody") == (
        {"id": "x", "light": "low"},
        "body",
    )
    assert parse_front_matter("no header") == ({}, "no header")


def test_load_plants():
    plants = load_plants()
    ids = [doc.metadata["id"] for doc in plants]
    assert len(plants) == 20
    assert len(set(ids)) == 20
    assert {"pothos", "snake_plant", "aloe_vera"} <= set(ids)


def test_sheet_text_starts_with_a_header_line():
    aloe = next(doc for doc in load_plants() if doc.metadata["id"] == "aloe_vera")
    assert (
        aloe.page_content.splitlines()[0]
        == "Aloe Vera (light: bright, some direct; toxicity: toxic to cats and dogs)"
    )
