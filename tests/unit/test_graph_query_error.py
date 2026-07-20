"""Unit test for the Evidence Graph comparative query-error path (task 8.6).

Requirement 7.5: IF a comparative query fails due to a query execution error,
THEN THE Evidence_Graph SHALL return an error response containing the failure
detail.

These tests inject a fake :class:`~aegis.graph.schema.CypherRunner` session whose
``run`` (or whose result iteration) raises, and assert that
:meth:`Neo4jEvidenceGraph.compare` catches the failure and returns a structured
``{error, detail}`` :class:`ComparativeResult` instead of propagating the
exception.
"""

from __future__ import annotations

import pytest

from aegis.graph import ComparativeResult, Neo4jEvidenceGraph


class RaisingSession:
    """CypherRunner double whose ``run`` always raises a query-execution error."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls: list[tuple[str, dict[str, object]]] = []

    def run(self, query: str, /, **parameters: object) -> object:
        self.calls.append((query, dict(parameters)))
        raise self._exc


class RaisingOnIterationSession:
    """CypherRunner double whose ``run`` returns a result that raises on iteration.

    Mirrors the Neo4j behaviour where a query is dispatched successfully but the
    error surfaces only while streaming/consuming the result records.
    """

    class _RaisingResult:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def __iter__(self):  # noqa: ANN204 - iterator protocol
            raise self._exc

    def __init__(self, exc: Exception) -> None:
        self._exc = exc
        self.calls: list[tuple[str, dict[str, object]]] = []

    def run(self, query: str, /, **parameters: object) -> object:
        self.calls.append((query, dict(parameters)))
        return self._RaisingResult(self._exc)


def test_compare_returns_structured_error_when_run_raises() -> None:
    """A query execution error is surfaced as a structured {error, detail} result."""
    exc = RuntimeError("Neo.ClientError.Statement.SyntaxError: bad cypher")
    session = RaisingSession(exc)
    graph = Neo4jEvidenceGraph(session)

    result = graph.compare("6.4", ["Singapore", "India"])

    # No exception propagated; a ComparativeResult is returned instead.
    assert isinstance(result, ComparativeResult)
    assert result.is_error is True
    # The structured response carries the failure detail (R7.5).
    assert result.error == "RuntimeError"
    assert result.detail == "Neo.ClientError.Statement.SyntaxError: bad cypher"
    # The error result carries no fabricated findings.
    assert result.results == []
    # Request echo is preserved for traceability.
    assert result.indicator == "6.4"
    assert result.jurisdictions == ["Singapore", "India"]
    # The query was actually attempted.
    assert len(session.calls) == 1


def test_compare_returns_structured_error_when_iteration_raises() -> None:
    """Errors raised while consuming result records are also caught (R7.5)."""
    exc = ValueError("connection reset while streaming records")
    session = RaisingOnIterationSession(exc)
    graph = Neo4jEvidenceGraph(session)

    result = graph.compare("7.1", ["Brazil"])

    assert result.is_error is True
    assert result.error == "ValueError"
    assert result.detail == "connection reset while streaming records"
    assert result.results == []
    assert result.jurisdictions == ["Brazil"]


def test_compare_error_dedups_requested_jurisdictions() -> None:
    """The echoed jurisdiction list is de-duplicated even on the error path."""
    session = RaisingSession(RuntimeError("boom"))
    graph = Neo4jEvidenceGraph(session)

    result = graph.compare("6.4", ["Singapore", "India", "Singapore"])

    assert result.is_error is True
    assert result.jurisdictions == ["Singapore", "India"]


def test_compare_error_response_serializes_with_error_fields() -> None:
    """The structured error round-trips through model serialization."""
    session = RaisingSession(RuntimeError("query timed out"))
    graph = Neo4jEvidenceGraph(session)

    payload = graph.compare("6.4", ["Kenya"]).model_dump()

    assert payload["error"] == "RuntimeError"
    assert payload["detail"] == "query timed out"
    assert payload["results"] == []


@pytest.mark.parametrize(
    ("exc", "expected_name"),
    [
        (RuntimeError("cypher syntax error"), "RuntimeError"),
        (ValueError("invalid parameter"), "ValueError"),
        (KeyError("missing key"), "KeyError"),
    ],
)
def test_compare_error_names_the_exception_type(
    exc: Exception, expected_name: str
) -> None:
    """The error field names the underlying exception type for any failure."""
    graph = Neo4jEvidenceGraph(RaisingSession(exc))

    result = graph.compare("6.4", ["Thailand"])

    assert result.error == expected_name
    assert result.detail == str(exc)
    assert result.is_error is True
