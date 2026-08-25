import re
from collections import Counter
from dataclasses import dataclass
from uuid import uuid4

from app.models.chunk import Chunk
from app.models.document import Document


CHUNKER_VERSION = 1


@dataclass
class _Segment:
    text: str
    page_number: int
    section: str | None = None


def chunk_document(
    document: Document,
    chunk_size: int = 2400,
    overlap: int = 300,
) -> list[Chunk]:
    """
    Split a document into semantically meaningful chunks.

    Strategy:
    - remove repeated headers/footers;
    - ignore table-of-contents pages;
    - detect section headings;
    - split paragraphs into sentences;
    - allow chunks to span multiple pages;
    - preserve page and section metadata;
    - apply sentence-aware overlap.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0:
        raise ValueError("overlap cannot be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    boilerplate_lines = _find_repeated_boilerplate(document)

    toc_pages = _find_table_of_contents_pages(
        document=document,
        boilerplate_lines=boilerplate_lines,
    )

    segments = _extract_segments(
        document=document,
        boilerplate_lines=boilerplate_lines,
        toc_pages=toc_pages,
        chunk_size=chunk_size,
    )


    return _build_chunks(
        document=document,
        segments=segments,
        chunk_size=chunk_size,
        overlap=overlap,
    )


# ---------------------------------------------------------------------------
# DOCUMENT PREPROCESSING
# ---------------------------------------------------------------------------


def _find_repeated_boilerplate(
    document: Document,
    threshold: float = 0.30,
) -> set[str]:
    """
    Detect repeated short lines appearing near the top or bottom
    of many pages.

    Examples:
        B.I.P. - Base Ideologica e Programmatica
        Futuro Nazionale
    """

    occurrences: Counter[str] = Counter()

    for page in document.pages:
        lines = [
            _normalize_inline_whitespace(line)
            for line in page.text.splitlines()
            if line.strip()
        ]

        if not lines:
            continue

        # Only inspect likely header/footer zones.
        candidates = lines[:4] + lines[-3:]

        # Count a line at most once per page.
        candidates = set(candidates)

        for line in candidates:
            if not line:
                continue

            # Don't consider long textual passages boilerplate.
            if len(line) > 120:
                continue

            # Pure page numbers are handled separately.
            if re.fullmatch(r"\d{1,4}", line):
                continue

            occurrences[line] += 1

    minimum_occurrences = max(
        3,
        int(len(document.pages) * threshold),
    )

    return {
        line
        for line, count in occurrences.items()
        if count >= minimum_occurrences
    }


def _clean_page_text(
    text: str,
    boilerplate_lines: set[str],
) -> str:
    """
    Remove repeated headers/footer lines while preserving paragraph
    boundaries where possible.
    """

    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    non_empty_positions = [
        index
        for index, line in enumerate(raw_lines)
        if line.strip()
    ]

    top_positions = set(non_empty_positions[:4])
    bottom_positions = set(non_empty_positions[-3:])

    cleaned_lines: list[str] = []

    for index, line in enumerate(raw_lines):
        normalized = _normalize_inline_whitespace(line)

        if not normalized:
            cleaned_lines.append("")
            continue

        # Remove repeated headers / footers.
        if normalized in boilerplate_lines:
            cleaned_lines.append("")
            continue

        # Remove standalone page numbers only when located
        # near the top or bottom of the page.
        if (
            re.fullmatch(r"\d{1,4}", normalized)
            and (index in top_positions or index in bottom_positions)
        ):
            cleaned_lines.append("")
            continue

        cleaned_lines.append(line.strip())

    cleaned = "\n".join(cleaned_lines)

    # Reconnect words split by PDF line wrapping:
    #
    #   programma-
    #   tico
    #
    # becomes:
    #
    #   programmatico
    cleaned = re.sub(
        r"(?<=\w)-\n(?=\w)",
        "",
        cleaned,
    )

    # Avoid excessive empty lines.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


# ---------------------------------------------------------------------------
# TABLE OF CONTENTS
# ---------------------------------------------------------------------------


def _is_table_of_contents(text: str) -> bool:
    """
    Detect pages that mostly contain a table of contents.

    We don't want TOC pages in the vector index because they contain
    large amounts of topic keywords without actual political content.
    """

    lower = text.lower()

    has_toc_title = bool(
        re.search(
            r"\b(sommario|indice|contenuti)\b",
            lower[:1000],
        )
    )

    dotted_entries = len(
        re.findall(
            r"\.{4,}\s*\d+\s*$",
            text,
            flags=re.MULTILINE,
        )
    )

    # A page explicitly containing "Sommario" plus a few entries.
    if has_toc_title and dotted_entries >= 2:
        return True

    # Continuation pages of a long TOC may not repeat the title.
    if dotted_entries >= 6:
        return True

    return False

def _find_table_of_contents_pages(
    document: Document,
    boilerplate_lines: set[str],
) -> set[int]:
    toc_pages: set[int] = set()
    inside_toc = False

    for page in document.pages:
        text = _clean_page_text(
            text=page.text,
            boilerplate_lines=boilerplate_lines,
        )

        if not text:
            continue

        lower = text.lower()

        has_toc_title = bool(
            re.search(
                r"(?m)^\s*(sommario|indice|contenuti)\s*$",
                lower,
            )
        )

        dotted_entries = len(
            re.findall(
                r"\.{3,}\s*\d+\s*$",
                text,
                flags=re.MULTILINE,
            )
        )

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        toc_like_lines = sum(
            1
            for line in lines
            if re.search(r"\.{3,}\s*\d+\s*$", line)
        )

        toc_ratio = (
            toc_like_lines / len(lines)
            if lines
            else 0
        )

        # Start of TOC
        if has_toc_title and dotted_entries >= 2:
            inside_toc = True
            toc_pages.add(page.page_number)
            continue

        # Continuation of TOC
        if inside_toc and (
            dotted_entries >= 2
            or toc_ratio >= 0.20
        ):
            toc_pages.add(page.page_number)
            continue

        # First real page after TOC
        if inside_toc:
            inside_toc = False

    return toc_pages


# ---------------------------------------------------------------------------
# SEGMENT EXTRACTION
# ---------------------------------------------------------------------------


def _extract_segments(
    document: Document,
    boilerplate_lines: set[str],
    toc_pages: set[int],
    chunk_size: int,
) -> list[_Segment]:
    segments: list[_Segment] = []

    current_section: str | None = None

    for page in document.pages:
        if page.page_number in toc_pages:
            current_section = None
            continue

        cleaned_text = _clean_page_text(
            text=page.text,
            boilerplate_lines=boilerplate_lines,
        )

        if not cleaned_text:
            continue

        if _is_table_of_contents(cleaned_text):
            continue

        blocks = _split_into_blocks(cleaned_text)

        for block in blocks:
            block = block.strip()

            if not block:
                continue

            # Ignore isolated numbering such as:
            #
            # 1
            # 2
            #
            # generated by PDF extraction.
            if re.fullmatch(r"\d+[.)]?", block):
                continue

            if _looks_like_heading(block):
                if page.page_number == 1:
                    continue

                current_section = _normalize_heading(block)
                continue

            sentences = _split_into_sentences(
                block,
                max_size=chunk_size,
            )

            for sentence in sentences:
                sentence = sentence.strip()

                if not sentence:
                    continue

                segments.append(
                    _Segment(
                        text=sentence,
                        page_number=page.page_number,
                        section=current_section,
                    )
                )

    return segments


def _split_into_blocks(text: str) -> list[str]:
    """
    Split using blank lines first.

    Individual line wraps inside a paragraph are joined back together.
    """

    raw_blocks = re.split(
        r"\n\s*\n",
        text,
    )

    blocks: list[str] = []

    for block in raw_blocks:
        lines = [
            _normalize_inline_whitespace(line)
            for line in block.splitlines()
            if line.strip()
        ]

        if not lines:
            continue

        normalized = " ".join(lines).strip()

        if normalized:
            blocks.append(normalized)

    return blocks


# ---------------------------------------------------------------------------
# HEADING DETECTION
# ---------------------------------------------------------------------------


def _looks_like_heading(text: str) -> bool:
    text = _normalize_inline_whitespace(text)

    if not text:
        return False

    if len(text) > 160:
        return False

    words = text.split()

    if len(words) > 20:
        return False

    # Quotes / citations are not headings.
    if text.startswith(
        (
            '"',
            "'",
            "“",
            "”",
            "«",
            "»",
            "‘",
        )
    ):
        return False

    lower = text.lower()

    if re.search(
        r"https?://|www\.|doi\.org|doi:",
        text,
        flags=re.IGNORECASE,
    ):
        return False

    special_headings = (
        "introduzione",
        "premessa",
        "conclusione",
        "conclusioni",
    )

    lower = text.lower()

    if any(
        lower.startswith(prefix)
        for prefix in special_headings
    ):
        return True

    # Numbered headings:
    #
    # 1. Economia
    # 4. Credito
    # 3.2 Politica energetica
    numbered_heading = re.match(
        r"^(?:\d+|[IVXLCDM]+)"
        r"(?:\.\d+)*"
        r"[.)]?\s+\S+",
        text,
        flags=re.IGNORECASE,
    )

    if numbered_heading:
        return True

    letters = [
        char
        for char in text
        if char.isalpha()
    ]

    if letters:
        uppercase_ratio = (
            sum(char.isupper() for char in letters)
            / len(letters)
        )

        if (
            uppercase_ratio >= 0.75
            and len(words) <= 15
        ):
            return True

    # Explicit section introducing a list.
    if (
        text.endswith(":")
        and len(words) <= 15
    ):
        return True

    return False


def _normalize_heading(text: str) -> str:
    return _normalize_inline_whitespace(text).strip(" -–—")


# ---------------------------------------------------------------------------
# SENTENCE SPLITTING
# ---------------------------------------------------------------------------


def _split_into_sentences(
    text: str,
    max_size: int,
) -> list[str]:
    """
    Split text on sentence boundaries.

    If a single sentence is larger than max_size, progressively
    fall back to punctuation-aware and finally hard splitting.
    """

    text = _normalize_inline_whitespace(text)

    if len(text) <= max_size:
        return [text]

    sentences = re.split(
        r'(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Ý0-9«“"])',
        text,
    )

    result: list[str] = []

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        if len(sentence) <= max_size:
            result.append(sentence)
            continue

        result.extend(
            _split_long_sentence(
                sentence,
                max_size=max_size,
            )
        )

    return result


def _split_long_sentence(
    text: str,
    max_size: int,
) -> list[str]:
    """
    Split exceptionally long sentences using semantic punctuation
    before resorting to a hard character split.
    """

    clauses = re.split(
        r"(?<=[;:])\s+|(?<=,)\s+",
        text,
    )

    parts: list[str] = []
    current = ""

    for clause in clauses:
        clause = clause.strip()

        if not clause:
            continue

        candidate = (
            f"{current} {clause}".strip()
            if current
            else clause
        )

        if len(candidate) <= max_size:
            current = candidate
            continue

        if current:
            parts.append(current)

        if len(clause) <= max_size:
            current = clause
        else:
            parts.extend(
                _hard_split(
                    clause,
                    max_size=max_size,
                )
            )
            current = ""

    if current:
        parts.append(current)

    return parts


def _hard_split(
    text: str,
    max_size: int,
) -> list[str]:
    return [
        text[start:start + max_size].strip()
        for start in range(0, len(text), max_size)
        if text[start:start + max_size].strip()
    ]


# ---------------------------------------------------------------------------
# CHUNK BUILDING
# ---------------------------------------------------------------------------


def _build_chunks(
    document: Document,
    segments: list[_Segment],
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    chunks: list[Chunk] = []

    current_segments: list[_Segment] = []
    current_section: str | None = None

    for segment in segments:
        # Don't mix independent sections in the same chunk.
        if (
            current_segments
            and segment.section != current_section
        ):
            _append_chunk(
                chunks=chunks,
                document=document,
                segments=current_segments,
            )

            current_segments = []
            current_section = segment.section

        if not current_segments:
            current_section = segment.section

        candidate_length = _segments_length(
            current_segments + [segment]
        )

        if candidate_length <= chunk_size:
            current_segments.append(segment)
            continue

        # Current chunk is full.
        if current_segments:
            previous_segments = current_segments.copy()

            _append_chunk(
                chunks=chunks,
                document=document,
                segments=current_segments,
            )

            available_overlap = max(
                0,
                chunk_size - len(segment.text) - 1,
            )

            current_segments = _overlap_segments(
                previous_segments,
                overlap=min(overlap, available_overlap),
                max_size=available_overlap,
            )

            current_segments.append(segment)

    if current_segments:
        _append_chunk(
            chunks=chunks,
            document=document,
            segments=current_segments,
        )

    return chunks


def _append_chunk(
    chunks: list[Chunk],
    document: Document,
    segments: list[_Segment],
) -> None:
    if not segments:
        return

    text = " ".join(
        segment.text.strip()
        for segment in segments
        if segment.text.strip()
    ).strip()

    if not text:
        return

    pages = [
        segment.page_number
        for segment in segments
    ]

    chunks.append(
        Chunk(
            id=str(uuid4()),
            document_id=document.id,
            index=len(chunks),
            text=text,
            page_start=min(pages),
            page_end=max(pages),
            section=segments[0].section,
        )
    )


def _overlap_segments(
    segments: list[_Segment],
    overlap: int,
    max_size: int,
) -> list[_Segment]:
    if overlap <= 0 or max_size <= 0:
        return []

    selected: list[_Segment] = []
    total_length = 0

    for segment in reversed(segments):
        segment_length = len(segment.text)

        if segment_length > overlap * 2:
            continue

        if total_length + segment_length > max_size:
            continue

        selected.append(segment)
        total_length += segment_length

        if total_length >= overlap:
            break

    return list(reversed(selected))


def _segments_length(segments: list[_Segment]) -> int:
    if not segments:
        return 0

    return sum(len(segment.text) for segment in segments) + (
        len(segments) - 1
    )


def _normalize_inline_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
