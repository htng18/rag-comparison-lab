"""Load and validate evaluator inputs without exposing annotations to retrieval."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from rag_lab.diagnostics import resolve_excerpt
from rag_lab.documents import (
    IDENTIFIER,
    SHA256,
    json_object,
    passage_from_span,
    relative_file,
    verified_bytes,
)
from rag_lab.settings import _preserve_schema_without_class_docs

Label = Annotated[str, StringConstraints(pattern=f"^{IDENTIFIER}$")]
Digest = Annotated[str, StringConstraints(pattern=f"^{SHA256}$")]
Text = Annotated[str, StringConstraints(pattern=r"\S")]
Split = Literal["dev", "eval"]


class Record(BaseModel):
    """Base for strict, immutable evaluator records that reject unknown fields."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        json_schema_extra=_preserve_schema_without_class_docs,
    )


class VersionedRecord(Record):
    """Add the fixed schema version used by legacy evaluator records."""

    schema_version: int = Field(ge=1, le=1)


class FileRef(Record):
    """Reference a relative input path together with its expected digest."""

    path: Text
    sha256: Digest

    def resolve(self, parent: Path) -> Path:
        """Resolve the declared path beneath the supplied parent directory."""
        return relative_file(parent, self.path)


class Offset(Record):
    """Identify an exact original document interval and bind its source digest."""

    document_id: Label
    source_sha256: Digest
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class Excerpt(Record):
    """Identify an original quotation by document, section and literal text."""

    document_id: Label
    section: Text
    excerpt: Text


class Alternative(Record):
    """Group spans that must all be present for one evidence alternative."""

    spans: list[Offset | Excerpt] = Field(min_length=1)


class EvidenceGroup(Record):
    """Declare the interchangeable alternatives for one required piece of evidence."""

    group_id: Label
    description: Text | None = None
    alternatives: list[Alternative] = Field(min_length=1)


class Case(Record):
    """Store an evaluation question, its answerability and its private judging references."""

    question_id: Label
    family_id: Label
    question: Text
    category: Literal[
        "simple_factual",
        "exact_identifier",
        "context_temporal",
        "multi_hop",
        "unanswerable",
    ]
    answerable: bool
    reference_answer: Text
    required_answer_components: list[Text]
    required_evidence_groups: list[EvidenceGroup]
    scoring_guidance: Text | None = None
    missing_information: Text | None = None
    abstention_context: list[Offset | Excerpt] = Field(default_factory=list)


class Dataset(VersionedRecord):
    """Bind a dataset version and its split files to one corpus manifest digest."""

    dataset_id: Label
    dataset_version: Label
    corpus_manifest_sha256: Digest
    splits: dict[Split, FileRef] = Field(min_length=1)


def read_record(model, raw, label):
    """Parse strict JSON into the requested model and report schema error counts safely."""
    try:
        return model.model_validate(json_object(raw))
    except ValidationError as error:
        raise ValueError(
            f"Invalid {label}: {error.error_count()} schema violation(s)"
        ) from None


def question_key(question: str) -> str:
    """Normalize question casing and whitespace for duplicate detection."""
    return " ".join(question.casefold().split())


def resolve_anchor(sources, span):
    """Resolve a reference span or excerpt into a verified nonblank original passage."""
    source = sources.get(span.document_id)
    if source is None:
        raise ValueError("Evidence refers to an unknown original document")
    if isinstance(span, Excerpt):
        return resolve_excerpt(sources, span.model_dump())
    if span.source_sha256 != source.sha256:
        raise ValueError("Evidence source SHA-256 differs from the original")
    passage = passage_from_span(source, span.start, span.end)
    if not passage.text.strip():
        raise ValueError("Evidence span has no original text")
    return passage


def validate_case(case, corpus, sources):
    """Reject inconsistent answerability, duplicate evidence or references outside the corpus."""
    groups = case.required_evidence_groups
    components = case.required_answer_components
    if (
        case.answerable != (case.category != "unanswerable")
        or case.answerable != bool(groups)
        or (case.answerable and not components)
        or case.answerable == bool(case.missing_information)
        or (case.answerable and case.abstention_context)
        or len(components) != len(set(components))
        or len(groups) != len({group.group_id for group in groups})
    ):
        raise ValueError("Inconsistent answerability, components or evidence groups")
    for group in groups:
        for alternative in group.alternatives:
            spans = {
                corpus.span_key(resolve_anchor(sources, span))
                for span in alternative.spans
            }
            if len(spans) != len(alternative.spans):
                raise ValueError("Repeated original span in evidence alternative")
    for span in case.abstention_context:
        resolve_anchor(sources, span)


def load_dataset(path, expected_sha256, corpus, *, development_only=False):
    """Load digest-verified splits and validate their cases against the original corpus.

    When development_only is true, require the manifest to declare only the dev split.
    """
    raw = verified_bytes(path, expected_sha256, description="dataset manifest")
    dataset = read_record(Dataset, raw, "dataset manifest")
    if development_only and dataset.splits.keys() != {"dev"}:
        raise ValueError(
            "Expected a development-only dataset manifest with only the dev split"
        )
    if dataset.corpus_manifest_sha256 != corpus.manifest_sha256:
        raise ValueError("Dataset is bound to a different source manifest")
    cases = {}
    all_ids = set()
    all_questions = set()
    families = set()
    sources = {source.document_id: source for source in corpus.sources}
    for split, ref in dataset.splits.items():
        payload = verified_bytes(
            ref.resolve(path.parent), ref.sha256, description="dataset split"
        )
        records = [
            read_record(Case, line, "evaluation case") for line in payload.splitlines()
        ]
        if not records or any(case.family_id in families for case in records):
            raise ValueError("Empty dataset split or family overlap across splits")
        cases[split] = {}
        for case in records:
            key = question_key(case.question)
            if case.question_id in all_ids or key in all_questions:
                raise ValueError("Repeated case ID or question across dataset entries")
            validate_case(case, corpus, sources)
            cases[split][case.question_id] = case
            all_ids.add(case.question_id)
            all_questions.add(key)
        families.update(case.family_id for case in records)
    return dataset, cases
