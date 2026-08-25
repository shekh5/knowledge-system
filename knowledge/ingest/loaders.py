"""Per-format extraction into locator-bearing units.

Every loader returns ``Unit`` objects carrying a *human-readable* ``location`` such as
``page 4`` or ``sheet "Q3", rows 20-70``. That string is what the user eventually sees
as a citation and what they click to open the source, so it has to be correct here --
no later stage can reconstruct it.

We deliberately avoid the ``unstructured`` dependency (large, slow, and brittle across
versions) and read each format with the focused library that already ships with this
project: ``pypdf``, ``python-docx``, ``openpyxl``, ``python-pptx``.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader

# extension -> (document_type, unit_label)
SUPPORTED_TYPES: dict[str, tuple[str, str]] = {
    ".csv": ("csv", "row"),
    ".docx": ("docx", "block"),
    ".md": ("markdown", "section"),
    ".markdown": ("markdown", "section"),
    ".pdf": ("pdf", "page"),
    ".pptx": ("pptx", "slide"),
    ".tsv": ("tsv", "row"),
    ".txt": ("text", "section"),
    ".xlsx": ("xlsx", "sheet"),
}

# Rows/blocks batched into one unit before chunking. Keeps citations meaningful:
# "rows 1-50" is a useful locator, "row 37" on its own usually is not.
_ROW_BATCH = 50
_BLOCK_BATCH = 20


class LoaderError(ValueError):
    """A safe, user-facing extraction failure."""


@dataclass(frozen=True)
class Unit:
    """A locator-bearing span of extracted text, before chunking."""

    location: str
    text: str
    page: int | None = None


@dataclass(frozen=True)
class Extraction:
    document_type: str
    unit_label: str
    unit_count: int
    units: list[Unit]

    @property
    def extracted_chars(self) -> int:
        return sum(len(unit.text) for unit in self.units)


def _normalize(value: str) -> str:
    """Collapse intra-line whitespace and drop blank lines, preserving line structure."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in value.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise LoaderError("text documents must be UTF-8 encoded") from exc


def _cell(value) -> str:
    if value is None:
        return ""
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value)


def _load_pdf(data: bytes) -> Extraction:
    if not data.startswith(b"%PDF-"):
        raise LoaderError("file content is not a valid PDF")
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise LoaderError("password-protected PDFs are not supported")
        pages = reader.pages
    except LoaderError:
        raise
    except Exception as exc:
        raise LoaderError(f"unable to parse PDF: {exc}") from exc

    units = []
    for number, page in enumerate(pages, start=1):
        try:
            text = _normalize(page.extract_text() or "")
        except Exception:
            text = ""
        if text:
            units.append(Unit(location=f"page {number}", text=text, page=number))
    return Extraction("pdf", "page", len(pages), units)


def _load_markdown(data: bytes) -> Extraction:
    """Split on ATX headings, using the heading breadcrumb as the locator.

    A citation like ``[notes.md, Deployment > Rollback]`` is far more useful than
    ``[notes.md, section 7]``, and markdown is the one format that hands us real
    section names for free.
    """
    text = _decode(data)
    lines = text.splitlines()
    units: list[Unit] = []
    trail: list[str] = []
    buffer: list[str] = []
    current = "introduction"
    in_fence = False

    def flush() -> None:
        body = _normalize("\n".join(buffer))
        if body:
            units.append(Unit(location=current, text=body))
        buffer.clear()

    for line in lines:
        # Never treat a '#' inside a fenced code block as a heading.
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            buffer.append(line)
            continue
        heading = None if in_fence else re.match(r"^(#{1,6})\s+(.*\S)\s*$", line)
        if heading:
            flush()
            depth = len(heading.group(1))
            title = re.sub(r"\s+", " ", heading.group(2)).strip("#").strip()
            trail[:] = trail[: depth - 1]
            trail.append(title)
            current = " > ".join(trail)[:280]
        else:
            buffer.append(line)
    flush()

    if not units:
        body = _normalize(text)
        units = [Unit(location="section 1", text=body)] if body else []
    return Extraction("markdown", "section", len(units), units)


def _load_text(data: bytes) -> Extraction:
    body = _normalize(_decode(data))
    units = [Unit(location="section 1", text=body)] if body else []
    return Extraction("text", "section", len(units), units)


def _load_delimited(data: bytes, delimiter: str, document_type: str) -> Extraction:
    try:
        rows = list(csv.reader(io.StringIO(_decode(data)), delimiter=delimiter))
    except csv.Error as exc:
        raise LoaderError(f"unable to parse delimited file: {exc}") from exc

    # Repeat the header on every batch so a chunk read in isolation still has column
    # names. Without this, "rows 200-250" is a wall of unlabelled values.
    header = rows[0] if rows else []
    header_line = " | ".join(_cell(value).strip() for value in header)
    units = []
    for start in range(1, len(rows), _ROW_BATCH):
        batch = rows[start : start + _ROW_BATCH]
        if not batch:
            break
        body = "\n".join(" | ".join(_cell(value).strip() for value in row) for row in batch)
        end = start + len(batch) - 1
        rendered = f"{header_line}\n{body}" if header_line else body
        units.append(Unit(location=f"rows {start}-{end}", text=_normalize(rendered)))
    return Extraction(document_type, "row", max(0, len(rows) - 1), units)


def _load_docx(data: bytes) -> Extraction:
    try:
        document = DocxDocument(io.BytesIO(data))
    except Exception as exc:
        raise LoaderError(f"unable to parse DOCX: {exc}") from exc

    blocks: list[str] = []
    for paragraph in document.paragraphs:
        text = _normalize(paragraph.text)
        if not text:
            continue
        style = str(getattr(paragraph.style, "name", "") or "")
        blocks.append(f"{style}: {text}" if style.lower().startswith("heading") else text)
    for index, table in enumerate(document.tables, start=1):
        rows = [
            " | ".join(_normalize(cell.text) for cell in row.cells) for row in table.rows
        ]
        if rows:
            blocks.append(f"Table {index}\n" + "\n".join(rows))

    units = []
    for start in range(0, len(blocks), _BLOCK_BATCH):
        batch = blocks[start : start + _BLOCK_BATCH]
        units.append(
            Unit(
                location=f"blocks {start + 1}-{start + len(batch)}",
                text="\n".join(batch),
            )
        )
    return Extraction("docx", "block", len(blocks), units)


def _trim(values: list[str]) -> list[str]:
    """Drop trailing empty cells, keeping interior ones.

    Interior blanks are positional information -- in ``A |  | C`` the middle column
    really is empty for that row, and dropping it would silently shift every value
    after it into the wrong column. Trailing blanks carry nothing.
    """
    last = -1
    for index, value in enumerate(values):
        if value:
            last = index
    return values[: last + 1]


# Rows scanned when looking for the real header. Spreadsheets often open with a
# title banner, sometimes a subtitle, before the column names.
_HEADER_SCAN = 5


def _pick_header(rows: list[list[str]]) -> int:
    """Index of the most likely header row among the first few.

    Real files rarely put column names on row 1. This one opens with
    ``CV STP - Broker New Grid`` as a single merged banner, and the actual header
    ``RTO State | RTO Division | ...`` is on row 2. Taking row 1 blindly meant every
    chunk repeated the banner and lost the column names -- so a passage about a rate
    no longer said which column the number came from.

    Heuristic: among the first few rows, the header is the one filling the most
    columns; earliest wins ties. A banner spans one or two cells, a header spans all
    of them.
    """
    best_index, best_filled = 0, -1
    for index, row in enumerate(rows[:_HEADER_SCAN]):
        filled = sum(1 for value in row if value)
        if filled > best_filled:
            best_index, best_filled = index, filled
    return best_index


def _load_xlsx(data: bytes) -> Extraction:
    """Extract each sheet as batches of rows, trimmed to their real width.

    Excel reports a *used range*, not a data range, and stray formatting routinely
    pushes that to column XFD (16,384). ``iter_rows`` then yields 16,384 cells for a
    row holding eleven values. Joining those blindly emitted about 49 KB of ``" | "``
    separators per row: one real 302 KB workbook expanded to 10.8 MB of text, 99.2%
    of it padding, and tripped the extraction safety limit.

    So every row is trimmed to its last non-empty cell, and rows in a batch are
    aligned to the widest among them so columns still line up under the header.
    """
    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise LoaderError(f"unable to parse XLSX: {exc}") from exc

    units = []

    def render(header: list[str], rows: list[list[str]], title: str = "") -> str:
        width = max((len(row) for row in [header, *rows] if row), default=0)
        lines = [
            " | ".join((row + [""] * width)[:width]) for row in [header, *rows] if row
        ]
        return ("\n".join([title, *lines]) if title else "\n".join(lines))

    try:
        for sheet in workbook.worksheets:
            header: list[str] = []
            title = ""
            lead: list[tuple[int, list[str]]] = []   # rows seen before the header
            batch: list[list[str]] = []
            batch_start = 1
            for number, row in enumerate(sheet.iter_rows(values_only=True), start=1):
                values = _trim([_cell(value).strip() for value in row])
                if not values:
                    continue

                if not header:
                    lead.append((number, values))
                    if len(lead) < _HEADER_SCAN:
                        continue
                    chosen = _pick_header([values for _, values in lead])
                    # Anything above the header is a banner: keep it once as context
                    # rather than repeating it as though it were column names.
                    title = " ".join(
                        " ".join(v for v in vals if v) for _, vals in lead[:chosen]
                    ).strip()
                    header = lead[chosen][1]
                    for row_number, vals in lead[chosen + 1 :]:
                        if not batch:
                            batch_start = row_number
                        batch.append(vals)
                    lead = []
                    if len(batch) < _ROW_BATCH:
                        continue
                    number = batch_start + len(batch) - 1

                if not batch:
                    batch_start = number
                batch.append(values)
                if len(batch) == _ROW_BATCH:
                    units.append(
                        Unit(
                            location=f'sheet "{sheet.title}", rows {batch_start}-{number}',
                            text=render(header, batch, title),
                        )
                    )
                    batch = []
            # A short sheet can end before the header scan window filled up.
            if lead and not header:
                chosen = _pick_header([values for _, values in lead])
                title = " ".join(
                    " ".join(v for v in vals if v) for _, vals in lead[:chosen]
                ).strip()
                header = lead[chosen][1]
                for row_number, vals in lead[chosen + 1 :]:
                    if not batch:
                        batch_start = row_number
                    batch.append(vals)

            if batch:
                end = batch_start + len(batch) - 1
                units.append(
                    Unit(
                        location=f'sheet "{sheet.title}", rows {batch_start}-{end}',
                        text=render(header, batch, title),
                    )
                )
        return Extraction("xlsx", "sheet", len(workbook.sheetnames), units)
    finally:
        workbook.close()


def _load_pptx(data: bytes) -> Extraction:
    try:
        presentation = Presentation(io.BytesIO(data))
    except Exception as exc:
        raise LoaderError(f"unable to parse PPTX: {exc}") from exc

    units = []
    slides = list(presentation.slides)
    for number, slide in enumerate(slides, start=1):
        parts = []
        for shape in slide.shapes:
            text = _normalize(getattr(shape, "text", "") or "")
            if text:
                parts.append(text)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    parts.append(" | ".join(_normalize(cell.text) for cell in row.cells))
        if parts:
            units.append(Unit(location=f"slide {number}", text="\n".join(parts), page=number))
    return Extraction("pptx", "slide", len(slides), units)


_LOADERS = {
    ".pdf": _load_pdf,
    ".md": _load_markdown,
    ".markdown": _load_markdown,
    ".txt": _load_text,
    ".docx": _load_docx,
    ".xlsx": _load_xlsx,
    ".pptx": _load_pptx,
}


def safe_filename(filename: str | None) -> str:
    """Strip path components and control characters, and reject unknown extensions."""
    name = Path(filename or "").name.strip()
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)[:200]
    if not name:
        raise LoaderError("a filename is required")
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_TYPES:
        allowed = ", ".join(sorted(SUPPORTED_TYPES))
        raise LoaderError(f"unsupported file type {extension!r}; allowed: {allowed}")
    return name


def validate_signature(filename: str, data: bytes) -> None:
    """Reject files whose bytes contradict their extension."""
    extension = Path(filename).suffix.lower()
    if extension == ".pdf" and not data.startswith(b"%PDF-"):
        raise LoaderError("file content is not a valid PDF")
    if extension in {".docx", ".xlsx", ".pptx"} and not data.startswith(b"PK"):
        raise LoaderError("file content does not match its Office extension")
    if extension in {".txt", ".md", ".markdown", ".csv", ".tsv"} and b"\x00" in data[:4096]:
        raise LoaderError("text file contains binary content")


def load(filename: str, data: bytes) -> Extraction:
    """Extract a supported file into locator-bearing units."""
    name = safe_filename(filename)
    validate_signature(name, data)
    extension = Path(name).suffix.lower()

    if extension in {".csv", ".tsv"}:
        document_type = SUPPORTED_TYPES[extension][0]
        extraction = _load_delimited(data, "," if extension == ".csv" else "\t", document_type)
    else:
        extraction = _LOADERS[extension](data)

    if not extraction.units or extraction.extracted_chars < 20:
        raise LoaderError(
            "no extractable text found; scanned or image-only documents need OCR, "
            "which is not configured"
        )
    return extraction
