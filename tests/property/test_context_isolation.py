"""Property test for context isolation of the classification prompt.

Feature: rdtii-aegis, Property 24

Property 24: Context isolation of the classification prompt.
*For any* clause submitted to the Classifier, the assembled LLM context contains
exactly the extracted clause text and the isolation system prompt that forbids
prior knowledge -- and no other document or external data.

**Validates: Requirements 8.1**

Layer 1 (:mod:`aegis.antihallucination.context_isolation`) assembles the
classifier prompt with the **pure** function :func:`build_context`, which takes
exactly one argument (the clause) and returns an :class:`IsolatedContext`
carrying only the verbatim clause text and the fixed, version-controlled
:data:`ISOLATION_SYSTEM_PROMPT`. The function performs no I/O and consults no
other document, so contamination is structurally impossible. This property
proves, for arbitrary clauses, that the built context is composed of *only*
those two parts and nothing else -- no dependence on document id, path, offsets,
or any other clause's content.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aegis.antihallucination.context_isolation import (
    ISOLATION_SYSTEM_PROMPT,
    IsolatedContext,
    build_context,
)
from aegis.models.document import Clause

# All correctness properties run a minimum of 100 examples (design convention).
_MIN_EXAMPLES = 100

# Arbitrary, possibly-empty clause text spanning unicode (multilingual corpora,
# R14.1). The text is the only legitimate clause-derived component of the
# context, so it is generated freely.
_CLAUSE_TEXT = st.text(max_size=400)

# A path segment for the legal hierarchy ("Act" > "Part IX" > "S.26" > "(1)").
_PATH_SEGMENT = st.text(min_size=1, max_size=12)


@st.composite
def clauses(draw: st.DrawFn) -> Clause:
    """Generate an arbitrary, well-formed :class:`Clause`.

    The clause varies across every field the classifier might be tempted to
    leak -- document id, hierarchy path, character offsets, language, and the
    text itself -- so the property exercises that none of these (beyond the
    verbatim ``text``) ever surface in the isolated context.
    """
    start = draw(st.integers(min_value=0, max_value=10_000))
    span = draw(st.integers(min_value=0, max_value=500))
    return Clause.create(
        document_id=draw(st.text(min_size=1, max_size=20)),
        path=draw(st.lists(_PATH_SEGMENT, min_size=0, max_size=5)),
        text=draw(_CLAUSE_TEXT),
        char_offset_start=start,
        char_offset_end=start + span,
        language=draw(st.sampled_from(["en", "th", "pt", "hi"])),
    )


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(clause=clauses())
def test_context_contains_only_clause_text_and_isolation_prompt(clause: Clause) -> None:
    """The built context is exactly the clause text plus the isolation prompt.

    Feature: rdtii-aegis, Property 24
    **Validates: Requirements 8.1**
    """
    context = build_context(clause)
    assert isinstance(context, IsolatedContext)

    # The context carries exactly two content parts: the fixed isolation system
    # prompt and the clause's verbatim text -- and nothing else (R8.1).
    assert context.parts == (ISOLATION_SYSTEM_PROMPT, clause.text)
    assert context.system_prompt == ISOLATION_SYSTEM_PROMPT
    assert context.clause_text == clause.text

    # The clause text is reproduced verbatim, not paraphrased or regenerated.
    assert context.clause_text == clause.text

    # The rendered prompt the model actually sees is composed solely of the
    # system prompt and the verbatim passage joined by a fixed separator. Any
    # extra material would make this exact-equality assertion fail.
    rendered = context.render()
    assert rendered == f"{ISOLATION_SYSTEM_PROMPT}\n\nPASSAGE:\n{clause.text}"

    # Removing the fixed scaffolding (system prompt + the constant "PASSAGE:"
    # framing) leaves precisely the clause text -- no other document leaked in.
    remainder = rendered.replace(ISOLATION_SYSTEM_PROMPT, "", 1)
    remainder = remainder.replace("\n\nPASSAGE:\n", "", 1)
    assert remainder == clause.text


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(clause=clauses())
def test_context_is_a_pure_function_of_the_single_clause(clause: Clause) -> None:
    """``build_context`` is pure: identical clauses yield identical contexts.

    Determinism with no hidden state is what makes contamination structurally
    impossible -- the model can only ever see the supplied passage and the fixed
    instruction.

    Feature: rdtii-aegis, Property 24
    **Validates: Requirements 8.1**
    """
    first = build_context(clause)
    second = build_context(clause)

    # Same input -> identical context (no I/O, no accumulated state).
    assert first == second
    assert first.parts == second.parts

    # The system prompt is the single fixed instruction, independent of the
    # clause's id, path, offsets or language.
    assert first.system_prompt == ISOLATION_SYSTEM_PROMPT


@pytest.mark.property
@settings(max_examples=_MIN_EXAMPLES)
@given(clause_a=clauses(), clause_b=clauses())
def test_other_clauses_never_leak_into_a_clauses_context(
    clause_a: Clause, clause_b: Clause
) -> None:
    """A clause's context never carries another clause's distinct content.

    Submitting clause B alongside (before/after) clause A must not change the
    context built for A: the function only ever sees its single argument, so a
    second document's text cannot leak into the isolated prompt (R8.1).

    Feature: rdtii-aegis, Property 24
    **Validates: Requirements 8.1**
    """
    context_a = build_context(clause_a)

    # Build other contexts around it -- order and presence of B are irrelevant.
    build_context(clause_b)
    context_a_again = build_context(clause_a)
    assert context_a == context_a_again

    # The document-content channel of A's context is exactly A's clause text, so
    # B's content cannot enter it. (The fixed isolation prompt is constant,
    # version-controlled instruction text carrying no document data, so a
    # coincidental substring match there is not a content leak -- the leak check
    # is therefore made against the clause-text channel, not the whole prompt.)
    assert context_a.clause_text == clause_a.text
    if clause_b.text and clause_b.text not in clause_a.text:
        assert clause_b.text not in context_a.clause_text
