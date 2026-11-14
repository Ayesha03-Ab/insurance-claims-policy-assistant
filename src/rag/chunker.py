"""
Splits each policy .txt file into one chunk per numbered section and attaches
metadata, so retrieval can filter by product and cite the section.
"""
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from ..config import POLICY_DOCS_DIR

SECTION_RE = re.compile(r"^(\d{1,2})\.\s+([A-Z][A-Z /&\-]+)$", re.MULTILINE)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    product_name: str
    policy_type: str
    section_no: int
    section_title: str
    source: str

    def metadata(self) -> dict:
        d = asdict(self)
        d.pop("text")
        return d

    @property
    def citation(self) -> str:
        return f"{self.product_name}, section {self.section_no} ({self.section_title.title()})"


def chunk_policy_file(path: Path) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    lines = [l for l in text.splitlines() if l.strip()]
    product_name = lines[0].strip()
    policy_type = next((l.split(":", 1)[1].strip() for l in lines[:3]
                        if l.lower().startswith("policy type")), "Unknown")
    matches = list(SECTION_RE.finditer(text))
    chunks = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        if not body:
            continue
        no, title = int(m.group(1)), m.group(2).strip()
        # The product name is repeated inside the chunk text so that search
        # on its own can tell which policy a passage belongs to.
        chunks.append(Chunk(
            chunk_id=f"{path.stem}-s{no}",
            text=f"{product_name} - {title.title()}\n{body}",
            product_name=product_name, policy_type=policy_type,
            section_no=no, section_title=title, source=path.name))
    return chunks


def load_all_chunks(folder: Path = POLICY_DOCS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.txt")):
        chunks.extend(chunk_policy_file(path))
    return chunks


if __name__ == "__main__":
    allc = load_all_chunks()
    print(f"{len(allc)} chunks from {len({c.source for c in allc})} files")
    for c in allc[:3]:
        print("-", c.citation, "|", c.text[:70].replace("\n", " "))
