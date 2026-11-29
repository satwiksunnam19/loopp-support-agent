"""Turn the markdown policy docs into chunks ready for embedding.

Kept free of any model / DB imports so it can be tested on its own.
"""
from dataclasses import dataclass
from pathlib import Path

# A section is the natural unit of a policy ("Refunds on Pro", "Escrow refunds").
# We only split a section further when it runs past this, so a retrieved chunk
# is almost always one complete rule instead of half a sentence.
MAX_CHARS = 800

TIERS = ("starter", "pro", "enterprise")


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    title: str
    section: str
    tier: str  # "starter" | "pro" | "enterprise" | "all"
    text: str  # what we embed AND what the model reads


def tier_from_heading(heading: str) -> str:
    h = heading.lower()
    for tier in TIERS:
        if h.startswith(tier):
            return tier
    return "all"


def split_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    title = "Untitled"
    sections: list[tuple[str, list[str]]] = [("Overview", [])]

    for line in markdown.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        else:
            sections[-1][1].append(line)

    out = [(name, "\n".join(body).strip()) for name, body in sections]
    return title, [(n, b) for n, b in out if b]


def pack_paragraphs(body: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Greedily pack paragraphs up to max_chars. Never cuts mid-paragraph."""
    packed: list[str] = []
    current = ""
    for para in (p.strip() for p in body.split("\n\n")):
        if not para:
            continue
        if current and len(current) + len(para) + 2 > max_chars:
            packed.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        packed.append(current)
    return packed


def chunk_document(path: Path) -> list[Chunk]:
    title, sections = split_sections(path.read_text(encoding="utf-8"))
    chunks: list[Chunk] = []
    for section, body in sections:
        for i, piece in enumerate(pack_paragraphs(body)):
            # Prefix the heading path into the text. A bare paragraph like
            # "Fees are not refundable." embeds poorly; with its title and
            # section it carries enough context to be found.
            text = f"{title} - {section}\n{piece}"
            chunks.append(
                Chunk(
                    chunk_id=f"{path.stem}:{section}:{i}",
                    doc=path.stem,
                    title=title,
                    section=section,
                    tier=tier_from_heading(section),
                    text=text,
                )
            )
    return chunks


def load_policies(directory: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        chunks.extend(chunk_document(path))
    return chunks
