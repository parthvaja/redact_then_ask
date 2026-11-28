"""spaCy NER backend for PII detection.

Uses ``en_core_web_trf`` (GPU/fast CPU) or ``en_core_web_lg`` (CPU
fallback).  For documents longer than ``window_tokens``, applies a
sliding window with overlap and deduplicates resulting spans.
"""

from __future__ import annotations

import logging

import spacy
from spacy.tokens import Doc as SpacyDoc

from rta.config import get_config
from rta.schema import Document, Span
from rta.taxonomy import SPACY_TO_LABEL, normalize_label

logger = logging.getLogger(__name__)

_nlp_cache: spacy.language.Language | None = None


def _get_nlp() -> spacy.language.Language:
    """Load the spaCy model (cached after first call)."""
    global _nlp_cache
    if _nlp_cache is not None:
        return _nlp_cache

    cfg = get_config()
    model_name = cfg.detect.ner.spacy_model

    try:
        _nlp_cache = spacy.load(model_name)
        logger.info("Loaded spaCy model: %s", model_name)
    except OSError:
        fallback = cfg.detect.ner.spacy_model_cpu
        logger.warning(
            "spaCy model %s not found, falling back to %s",
            model_name,
            fallback,
        )
        _nlp_cache = spacy.load(fallback)
        logger.info("Loaded spaCy fallback model: %s", fallback)

    return _nlp_cache


def reset_nlp_cache() -> None:
    """Clear the cached NLP model (for tests)."""
    global _nlp_cache
    _nlp_cache = None


def _estimate_confidence(ent, label: str, spacy_doc: SpacyDoc) -> float:
    """Estimate entity-level confidence from spaCy context signals.

    spaCy NER doesn't expose per-entity confidence directly, so we
    derive a score from multiple heuristics:
    - Base score per entity type (PERSON/ORG tend to be more reliable)
    - Length bonus: multi-token entities are more likely correct
    - Capitalisation signal: properly capitalised entities score higher
    - Context signal: entities near determiners/prepositions score higher
    """
    # Base scores by label — PERSON/ORG are typically higher-quality from NER
    base_scores = {
        "PERSON": 0.88,
        "ORG": 0.82,
        "LOCATION": 0.80,
        "ADDRESS": 0.78,
        "DATE": 0.75,
    }
    score = base_scores.get(label, 0.80)

    # Length bonus: multi-token entities are more reliable
    n_tokens = len(ent)
    if n_tokens >= 3:
        score += 0.05
    elif n_tokens >= 2:
        score += 0.03

    # Capitalisation: if most tokens are title-case or upper, boost
    tokens = [t for t in ent if not t.is_punct and not t.is_space]
    if tokens:
        cap_ratio = sum(1 for t in tokens if t.text[0].isupper()) / len(tokens)
        if cap_ratio >= 0.8:
            score += 0.03

    # Context: entity preceded by a determiner, preposition, or title
    # (e.g. "Mr.", "Dr.", "the", "of", "at") — signals genuine entity
    if ent.start > 0:
        prev_token = spacy_doc[ent.start - 1]
        if prev_token.pos_ in ("DET", "ADP") or prev_token.text.rstrip(".").lower() in (
            "mr",
            "mrs",
            "ms",
            "dr",
            "prof",
            "judge",
            "hon",
        ):
            score += 0.02

    return min(score, 0.98)  # Cap below 1.0 (reserve for validated spans)


def _entities_from_doc(spacy_doc: SpacyDoc, offset: int = 0) -> list[Span]:
    """Extract taxonomy-mapped spans from a spaCy Doc object."""
    cfg = get_config()
    min_score = cfg.detect.ner.min_score
    spans: list[Span] = []

    for ent in spacy_doc.ents:
        try:
            label = normalize_label(ent.label_, SPACY_TO_LABEL)
        except KeyError:
            logger.debug("Unknown spaCy entity type: %s", ent.label_)
            continue

        if label is None:
            continue

        start = ent.start_char + offset
        end = ent.end_char + offset
        text = ent.text

        # Derive confidence from entity context rather than a flat default
        score = _estimate_confidence(ent, label, spacy_doc)

        if score < min_score:
            continue

        spans.append(
            Span(
                start=start,
                end=end,
                label=label,
                text=text,
                score=score,
                detector="ner:spacy",
            )
        )

    return spans


def _dedupe_spans(spans: list[Span]) -> list[Span]:
    """Remove duplicate spans (same start, end, label)."""
    seen: set[tuple[int, int, str]] = set()
    unique: list[Span] = []
    for s in spans:
        key = (s.start, s.end, s.label)
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def detect(doc: Document) -> list[Span]:
    """Run spaCy NER on *doc* with sliding window for long documents."""
    nlp = _get_nlp()
    cfg = get_config()
    text = doc.text

    window_tokens = cfg.detect.ner.window_tokens
    stride = cfg.detect.ner.stride

    # For short documents, process in one go
    spacy_doc = nlp(text)
    n_tokens = len(spacy_doc)

    if n_tokens <= window_tokens:
        return _entities_from_doc(spacy_doc)

    # Sliding window for long documents
    logger.debug(
        "Document has %d tokens, using sliding window (window=%d, stride=%d)",
        n_tokens,
        window_tokens,
        stride,
    )

    all_spans: list[Span] = []
    token_starts = [token.idx for token in spacy_doc]
    token_ends = [token.idx + len(token.text) for token in spacy_doc]

    pos = 0
    while pos < n_tokens:
        end_tok = min(pos + window_tokens, n_tokens)
        char_start = token_starts[pos]
        char_end = token_ends[end_tok - 1]

        window_text = text[char_start:char_end]
        window_doc = nlp(window_text)
        window_spans = _entities_from_doc(window_doc, offset=char_start)
        all_spans.extend(window_spans)

        if end_tok >= n_tokens:
            break
        pos += stride

    return _dedupe_spans(all_spans)
