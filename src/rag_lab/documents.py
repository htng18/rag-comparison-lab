"""Build reproducible passages without changing original source text."""

import hashlib
import io
import json
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rag_lab.settings import DEFAULT_CHUNKS, ChunkSettings
from rag_lab.tokenizers import VOCABULARY_SHA256

CHUNK_TOKENS = DEFAULT_CHUNKS.size
OVERLAP_TOKENS = DEFAULT_CHUNKS.overlap
PARSER_VERSION = "source-v1"
CHUNKER_VERSION = "token-offset-v1"
MARKDOWN_HEADING = re.compile(r"^##[ \t]+([^\r\n]+)", re.MULTILINE)
IDENTIFIER = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}"
SHA256 = r"[a-f0-9]{64}"
EVALUATOR_FIELDS = re.compile(
    r"""(?im)(?:["']|^\s*)(?:question_id|required_evidence_groups|"""
    r"""reference_answer|required_answer_components|scoring_guidance)["']?\s*:"""
)


class Tokenizer(Protocol):
    """Define the encoding and character-offset operations needed for source chunking."""

    name: str

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode ordinary source text without interpreting special-token markers."""
        ...

    def decode_with_offsets(self, tokens: list[int]) -> tuple[str, list[int]]:
        """Decode token IDs and return each token's character start offset."""
        ...


def stable_digest(value):
    """Hash a value using the lab's canonical JSON encoding."""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Source:
    """An immutable parsed document with its original digest, text and optional page offsets."""

    document_id: str
    filename: str
    sha256: str
    text: str
    pages: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Passage:
    """An immutable slice of an original document with coordinates and a stable ID."""

    passage_id: str
    document_id: str
    source_sha256: str
    start: int
    end: int
    text: str
    page: int | None
    sections: tuple[str, ...]

    @property
    def span(self):
        """Identify the original interval used to deduplicate retrieved passages."""
        return self.document_id, self.source_sha256, self.start, self.end


@dataclass(frozen=True)
class Corpus:
    """Bind verified sources and passage layouts to a reproducible corpus identity."""

    version: str
    fingerprint: str
    sources: tuple[Source, ...]
    passages: tuple[Passage, ...]
    corpus_id: str | None = None
    manifest_sha256: str | None = None

    source_fingerprint: str | None = None
    graph_layout: ChunkSettings = DEFAULT_CHUNKS

    def span_key(self, passage: Passage):
        """Describe a passage using stable original coordinates and the corpus identity."""
        return self.corpus_id or self.version, self.version, *passage.span


def local_path(path: Path) -> Path:
    """Reject symlinks in the entire supplied path before reading local inputs."""
    absolute = path.absolute()
    if ".." in absolute.parts or any(
        part.is_symlink() for part in (*absolute.parents, absolute)
    ):
        raise ValueError(f"Local input path contains traversal or a symlink: {path}")
    return absolute


def relative_file(parent: Path, value: str) -> Path:
    """Resolve a relative input path within its declared parent or reject an escape."""
    target = Path(value)
    if (
        not target.parts
        or target.is_absolute()
        or "\\" in value
        or ".." in target.parts
    ):
        raise ValueError("Expected a relative path under the declaring input")
    return local_path(parent / target)


def verified_bytes(path: Path, expected: str | None, *, description: str) -> bytes:
    """Read a regular input file and enforce its expected digest when provided."""
    path = local_path(path)
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"Expected a regular {description} file")
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{description} differs from the approved hash")
    return raw


class DuplicateJSONKeyError(ValueError):
    """A JSON object repeats a key."""


def json_object(raw):
    """Decode JSON while rejecting duplicate keys at any object nesting level."""

    def unique_keys(pairs):
        """Build one object from ordered pairs and reject the first duplicate key."""
        result = dict(pairs)
        if len(result) != len(pairs):
            raise DuplicateJSONKeyError("Duplicate key in JSON input")
        return result

    return json.loads(raw, object_pairs_hook=unique_keys)


def matches(value, pattern):
    """Return whether a string matches the complete supplied validation pattern."""
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def parse_source(document_id: str, filename: str, raw: bytes) -> Source:
    """Extract supported original text, sections and offsets from a source file.

    Use the original bytes for the digest. Reject unsupported formats or inputs
    that cannot provide usable original text.
    """
    source_hash = hashlib.sha256(raw).hexdigest()
    extension = Path(filename).suffix.lower()
    if extension in {".txt", ".md"}:
        return Source(document_id, filename, source_hash, raw.decode("utf-8"))
    if extension != ".pdf":
        raise ValueError(f"Unsupported source type: {filename}")

    from pypdf import PdfReader

    pages = [page.extract_text() for page in PdfReader(io.BytesIO(raw)).pages]
    if not any(page.strip() for page in pages):
        raise ValueError(f"PDF has no extractable text: {filename}")
    spans = []
    start = 0
    for page in pages:
        end = start + len(page)
        spans.append((start, end))
        start = end + 2
    return Source(document_id, filename, source_hash, "\n\n".join(pages), tuple(spans))


def _chunks(text: str, tokenizer: Tokenizer, layout):
    """Yield character offsets inside a single text region."""
    start = 0
    tokens = tokenizer.encode_ordinary(text)
    _, offsets = tokenizer.decode_with_offsets(tokens)
    offsets.append(len(text))
    start_token = 0
    while start_token < len(tokens):
        end_token = min(start_token + layout.size, len(tokens))
        while end_token > start_token:
            end = offsets[end_token]
            if (
                end > start
                and len(tokenizer.encode_ordinary(text[start:end])) <= layout.size
            ):
                break
            end_token -= 1
        else:
            raise ValueError("Cannot fit a source character in the chunk token budget")
        yield start, end
        if end_token == len(tokens):
            break

        next_token = max(start_token + 1, end_token - layout.overlap)
        while next_token < end_token and offsets[next_token] <= start:
            next_token += 1
        start_token = next_token
        start = offsets[start_token]


def _section_ranges(source: Source) -> list[tuple[int, int, str]]:
    """Yield original intervals between source section boundaries."""
    headings = []
    if Path(source.filename).suffix.lower() == ".md":
        headings = list(MARKDOWN_HEADING.finditer(source.text))
    return [
        (
            match.start(),
            headings[index + 1].start()
            if index + 1 < len(headings)
            else len(source.text),
            match[1].strip(),
        )
        for index, match in enumerate(headings)
    ]


def _passage(source, start, end, page, sections) -> Passage:
    """Build a passage ID and preserve the supplied original text, offsets and location metadata."""
    span = source.document_id, source.sha256, start, end
    return Passage(
        stable_digest(span),
        *span,
        source.text[start:end],
        page,
        tuple(name for first, last, name in sections if first < end and last > start),
    )


def passage_from_span(source: Source, start: int, end: int) -> Passage:
    """Use canonical identity and metadata for verified, non-chunker boundaries."""
    if not 0 <= start < end <= len(source.text):
        raise ValueError("Invalid original source span")
    page = next(
        (
            number
            for number, (left, right) in enumerate(source.pages, 1)
            if left <= start and end <= right
        ),
        None,
    )
    return _passage(source, start, end, page, _section_ranges(source))


def chunk_source(
    source: Source, tokenizer: Tokenizer, layout=DEFAULT_CHUNKS
) -> tuple[Passage, ...]:
    """Split original text into overlapping token windows while preserving source offsets."""
    if not source.text.strip():
        raise ValueError(f"Source has no text: {source.filename}")
    sections = _section_ranges(source)
    passages = []
    regions = source.pages or ((0, len(source.text)),)
    for page, (region_start, region_end) in enumerate(regions, 1):
        region = source.text[region_start:region_end]
        if not region.strip():
            continue
        for left, right in _chunks(region, tokenizer, layout):
            start, end = region_start + left, region_start + right
            text = source.text[start:end]
            if not text.strip():
                continue
            passages.append(
                _passage(source, start, end, page if source.pages else None, sections)
            )
    return tuple(passages)


def load_corpus(
    manifest_path: Path,
    tokenizer: Tokenizer,
    *,
    tokenizer_version: str,
    expected_sha256: str | None = None,
    require_identity: bool = False,
    layout=DEFAULT_CHUNKS,
    graph_layout=DEFAULT_CHUNKS,
) -> Corpus:
    """Load exactly the source files declared by a local manifest."""
    if require_identity and not matches(expected_sha256, SHA256):
        raise ValueError("An explicit corpus requires an approved SHA-256")
    manifest_bytes = verified_bytes(
        manifest_path, expected_sha256, description="Corpus manifest"
    )
    manifest = json_object(manifest_bytes)
    if not isinstance(manifest, dict) or not matches(
        manifest.get("corpus_version"), IDENTIFIER
    ):
        raise ValueError("Invalid corpus manifest version")
    corpus_id = manifest.get("corpus_id")
    versioned = (
        require_identity or "corpus_id" in manifest or "schema_version" in manifest
    )
    if versioned and (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or not matches(corpus_id, IDENTIFIER)
        or set(manifest)
        != {
            "schema_version",
            "corpus_id",
            "corpus_version",
            "documents_root",
            "documents",
        }
    ):
        raise ValueError("Invalid versioned corpus manifest or corpus ID")
    parent = local_path(manifest_path).parent
    root_name = manifest.get("documents_root")
    if not isinstance(root_name, str) or not root_name.strip():
        raise ValueError("Expected a dedicated source directory")
    root = relative_file(parent, root_name)
    if not root.is_dir():
        raise ValueError("Expected a dedicated source directory")
    records = manifest.get("documents")
    if not isinstance(records, list) or any(
        not isinstance(record, dict)
        or not matches(record.get("document_id"), IDENTIFIER)
        or not matches(record.get("sha256"), SHA256)
        or not isinstance(record.get("filename"), str)
        or not record["filename"]
        or (corpus_id and set(record) != {"document_id", "filename", "sha256"})
        for record in records
    ):
        raise ValueError("Invalid source record in corpus manifest")
    records = sorted(records, key=lambda record: record["document_id"])
    names = {record["filename"] for record in records}
    ids = {record["document_id"] for record in records}
    if not records or len(records) != len(names) or len(records) != len(ids):
        raise ValueError(
            "Manifest must contain unique source filenames and document IDs"
        )
    if any(Path(name).name != name or "\\" in name for name in names):
        raise ValueError("Manifest source filenames must be basenames")
    if names != {file.name for file in root.iterdir()}:
        raise ValueError("Corpus directory differs from the manifest")

    sources = []
    for record in records:
        filename = record["filename"]
        path = root / filename
        raw = verified_bytes(path, record["sha256"], description=f"Source {filename}")
        source = parse_source(record["document_id"], filename, raw)
        if "\x00" in source.text:
            raise ValueError(f"Source contains a NUL character: {filename}")
        if EVALUATOR_FIELDS.search(source.text):
            raise ValueError(f"Evaluator records cannot be indexed: {filename}")
        sources.append(source)

    version = manifest["corpus_version"]
    encoding = [tokenizer.name, tokenizer_version]
    if corpus_id is not None and tokenizer.name in VOCABULARY_SHA256:
        encoding.append(VOCABULARY_SHA256[tokenizer.name])
    fingerprint = stable_digest(
        {
            "corpus": version,
            **({"corpus_id": corpus_id} if corpus_id is not None else {}),
            "parser": PARSER_VERSION,
            "chunker": CHUNKER_VERSION,
            "tokenizer": encoding,
            "chunk_tokens": layout.size,
            "overlap_tokens": layout.overlap,
            "sources": [[s.document_id, s.filename, s.sha256] for s in sources],
            "parsed": [stable_digest([s.text, s.pages]) for s in sources],
        }
    )
    passages = tuple(
        passage
        for source in sources
        for passage in chunk_source(source, tokenizer, layout)
    )
    return Corpus(
        version,
        fingerprint,
        tuple(sources),
        passages,
        corpus_id,
        hashlib.sha256(manifest_bytes).hexdigest(),
        stable_digest(
            {
                "manifest": hashlib.sha256(manifest_bytes).hexdigest(),
                "parser": PARSER_VERSION,
                "tokenizer": encoding,
                "parsed": [stable_digest([s.text, s.pages]) for s in sources],
            }
        ),
        graph_layout,
    )
