"""Layer 1 — Context Isolation (R8.1).

The first anti-hallucination gate makes contamination *structurally* impossible.
The classifier prompt for a clause is assembled by the **pure** function
:func:`build_context`, which takes exactly one argument — the clause — and
returns exactly two parts:

1. the verbatim extracted clause text, and
2. a fixed, version-controlled system prompt that forbids the use of prior
   knowledge and instructs the model to emit ``NO_EVIDENCE`` when the passage
   carries no evidence.

The function has no access to other documents, no I/O, and no hidden state, so
the LLM can only ever see the supplied passage plus the fixed instruction. This
is what Property 24 asserts: for any clause, the built context contains the
clause text and the isolation prompt and *nothing else* (design §"Layer 1 —
Context Isolation").

The fixed system prompt is the single source of truth shared with the Indicator
Engine's compiled prompts: it is re-exported here as
:data:`ISOLATION_SYSTEM_PROMPT` from :mod:`aegis.indicators.compiler` so the
isolation instruction never drifts between the two call sites.
"""

from __future__ import annotations

from dataclasses import dataclass

from aegis.indicators.compiler import ISOLATION_SYSTEM_PROMPT
from aegis.models.document import Clause

__all__ = [
    "ISOLATION_SYSTEM_PROMPT",
    "IsolatedContext",
    "build_context",
]


@dataclass(frozen=True)
class IsolatedContext:
    """The complete, isolated context handed to the classifier for one clause.

    Holds **only** two pieces of information (R8.1): the fixed
    ``system_prompt`` (the isolation instruction) and the verbatim
    ``clause_text``. ``clause_id`` is retained purely for traceability of the
    finding back to its source clause and is *not* additional model context —
    :meth:`render` emits only the system prompt and the clause text.

    The object is frozen so an assembled context cannot be mutated to smuggle in
    extra material after construction, keeping Property 24 verifiable on the
    returned value itself.
    """

    system_prompt: str
    clause_text: str
    clause_id: str

    def render(self) -> str:
        """Return the full prompt: isolation instruction then the clause text.

        This is the exact string the model sees. It is composed solely of the
        fixed system prompt and the clause's verbatim text, with no other
        document content (R8.1).
        """
        return f"{self.system_prompt}\n\nPASSAGE:\n{self.clause_text}"

    @property
    def parts(self) -> tuple[str, str]:
        """The two — and only two — context parts: ``(system_prompt, clause_text)``."""
        return (self.system_prompt, self.clause_text)


def build_context(clause: Clause) -> IsolatedContext:
    """Assemble the isolated classifier context for ``clause`` (R8.1).

    Pure function of its single argument: given a :class:`Clause`, it returns an
    :class:`IsolatedContext` carrying only the clause's verbatim text and the
    fixed :data:`ISOLATION_SYSTEM_PROMPT`. It performs no I/O, consults no other
    document, and holds no state, so the classifier can never be shown anything
    beyond the supplied passage and the isolation instruction. This structural
    guarantee is the substance of Property 24.
    """
    return IsolatedContext(
        system_prompt=ISOLATION_SYSTEM_PROMPT,
        clause_text=clause.text,
        clause_id=clause.clause_id,
    )
