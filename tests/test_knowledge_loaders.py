"""Extraction and chunking. No database, no model, no network."""

from __future__ import annotations

import io

import pytest
from docx import Document as DocxDocument
from openpyxl import Workbook

from knowledge.ingest.loaders import LoaderError, load, safe_filename
from knowledge.ingest.splitter import split


def test_markdown_uses_heading_breadcrumbs_as_locators():
    data = b"# Deploy\nIntro.\n\n## Rollback\nRun make rollback.\n\n### Urgent\nPage on-call.\n"
    extraction = load("notes.md", data)
    locations = [unit.location for unit in extraction.units]
    assert locations == ["Deploy", "Deploy > Rollback", "Deploy > Rollback > Urgent"]


def test_markdown_ignores_hashes_inside_code_fences():
    data = b"# Real\ntext\n\n```sh\n# not a heading\necho hi\n```\n\n## Also Real\nmore\n"
    extraction = load("notes.md", data)
    assert [unit.location for unit in extraction.units] == ["Real", "Real > Also Real"]


def test_markdown_without_headings_still_produces_a_unit():
    """Content before any heading is cited as 'introduction', which reads better
    than a bare ordinal: [plain.md, introduction]."""
    extraction = load("plain.md", b"Just some prose with no headings at all here.")
    assert len(extraction.units) == 1
    assert extraction.units[0].location == "introduction"


def test_csv_repeats_the_header_on_every_batch():
    rows = ["quarter,revenue"] + [f"Q{i},{i * 100}" for i in range(1, 120)]
    extraction = load("data.csv", "\n".join(rows).encode())
    assert len(extraction.units) > 1
    # Every batch must carry column names, or a chunk read alone is unlabelled numbers.
    for unit in extraction.units:
        assert unit.text.startswith("quarter | revenue")
    assert extraction.units[0].location == "rows 1-50"


def test_xlsx_locator_names_the_sheet():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Q3"
    sheet.append(["region", "revenue"])
    sheet.append(["APAC", 4200])
    buffer = io.BytesIO()
    workbook.save(buffer)

    extraction = load("budget.xlsx", buffer.getvalue())
    assert extraction.document_type == "xlsx"
    assert extraction.units[0].location.startswith('sheet "Q3", rows')


def test_docx_extracts_paragraphs_and_tables():
    document = DocxDocument()
    document.add_paragraph("Revenue grew strongly this quarter.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "APAC"
    table.rows[0].cells[1].text = "4200"
    buffer = io.BytesIO()
    document.save(buffer)

    extraction = load("report.docx", buffer.getvalue())
    body = " ".join(unit.text for unit in extraction.units)
    assert "Revenue grew strongly" in body
    assert "APAC | 4200" in body


def test_pdf_signature_is_enforced():
    with pytest.raises(LoaderError, match="not a valid PDF"):
        load("fake.pdf", b"this is plainly not a pdf file at all")


def test_office_signature_is_enforced():
    with pytest.raises(LoaderError, match="does not match its Office extension"):
        load("fake.xlsx", b"plain text pretending to be a spreadsheet")


def test_unsupported_extension_is_rejected():
    with pytest.raises(LoaderError, match="unsupported file type"):
        safe_filename("malware.exe")


def test_filename_path_traversal_is_stripped():
    assert safe_filename("../../../etc/passwd.md") == "passwd.md"


def test_empty_document_is_rejected():
    with pytest.raises(LoaderError, match="no extractable text"):
        load("empty.md", b"   \n\n  ")


def test_chunks_never_span_two_locators():
    """The core citation-integrity rule: a chunk inherits exactly one location."""
    data = (
        b"# Alpha\n" + b"alpha words here. " * 400 + b"\n\n# Beta\n" + b"beta words. " * 400
    )
    extraction = load("big.md", data)
    chunks = split(
        extraction, document_id="doc1", collection_id="col1", filename="big.md"
    )
    assert len(chunks) > 2
    for chunk in chunks:
        location = chunk.metadata["location"]
        body = chunk.page_content.lower()
        if location == "Alpha":
            assert "beta words" not in body
        if location == "Beta":
            assert "alpha words" not in body


def test_chunk_metadata_carries_everything_a_citation_needs():
    extraction = load("notes.md", b"# Title\nSome content that is long enough.\n")
    chunks = split(
        extraction,
        document_id="doc1",
        collection_id="col1",
        filename="notes.md",
        session_id="sess1",
    )
    metadata = chunks[0].metadata
    assert metadata["chunk_id"] == "doc1:c1"
    assert metadata["citation"] == "[notes.md, Title]"
    assert metadata["collection_id"] == "col1"
    assert metadata["session_id"] == "sess1"


def test_permanent_documents_get_an_empty_session_sentinel():
    """JSONB filters cannot match SQL NULL, so a permanent doc needs a matchable value."""
    extraction = load("notes.md", b"# Title\nSome content that is long enough.\n")
    chunks = split(extraction, document_id="d", collection_id="c", filename="notes.md")
    assert chunks[0].metadata["session_id"] == ""


# --- spreadsheet extraction: real-world pathologies ------------------------


def test_trailing_empty_cells_are_dropped():
    """Excel reports a *used range*, not a data range. Stray formatting routinely
    pushes that to column XFD (16,384), so a row holding 3 values arrives as 16,384
    cells. Joining those blindly emitted ~49 KB of ' | ' separators per row: one real
    302 KB workbook expanded to 10.8 MB, 99.2% padding, and tripped the safety limit.
    """
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Wide"
    sheet.append(["region", "revenue", "note"])
    row = ["APAC", 4200, "ok"] + [None] * 900
    sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)

    extraction = load("wide.xlsx", buffer.getvalue())
    body = extraction.units[0].text
    assert "APAC | 4200 | ok" in body
    # Padding would be ~2,700 characters of separators on that one row.
    assert extraction.extracted_chars < 200
    assert " |  |  | " not in body


def test_interior_empty_cells_are_preserved():
    """Trailing blanks carry nothing; interior blanks are positional. Dropping the
    middle one would shift every later value into the wrong column."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["region", "manager", "revenue"])
    sheet.append(["APAC", None, "4200000"])
    sheet.append(["EMEA", "Dana", "3100000"])
    buffer = io.BytesIO()
    workbook.save(buffer)

    body = load("gap.xlsx", buffer.getvalue()).units[0].text
    assert "APAC |  | 4200000" in body
    assert "EMEA | Dana | 3100000" in body


def test_title_banner_is_not_mistaken_for_the_header():
    """Real sheets open with a merged title above the column names. Taking row 1
    blindly made every chunk repeat the banner and lose the column names."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["CV STP - Broker New Grid"])
    sheet.append(["RTO State", "RTO Division", "0 to 2.3"])
    sheet.append(["ANDHRA PRADESH", "ANANTAPUR", "0.17"])
    buffer = io.BytesIO()
    workbook.save(buffer)

    body = load("banner.xlsx", buffer.getvalue()).units[0].text
    lines = body.splitlines()
    assert lines[0] == "CV STP - Broker New Grid"          # kept once, as context
    assert lines[1].startswith("RTO State | RTO Division")  # the real header
    assert "ANDHRA PRADESH | ANANTAPUR | 0.17" in body


def test_plain_sheet_still_uses_row_one_as_header():
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["team", "headcount"])
    sheet.append(["Platform", 12])
    buffer = io.BytesIO()
    workbook.save(buffer)

    lines = load("plain.xlsx", buffer.getvalue()).units[0].text.splitlines()
    assert lines[0] == "team | headcount"
    assert lines[1] == "Platform | 12"


def test_short_sheet_shorter_than_the_header_scan_window():
    """Sheets with fewer rows than the scan window must still emit their data."""
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["quarter", "revenue"])
    sheet.append(["Q3", "4200000"])
    buffer = io.BytesIO()
    workbook.save(buffer)

    body = load("short.xlsx", buffer.getvalue()).units[0].text
    assert "quarter | revenue" in body
    assert "Q3 | 4200000" in body
