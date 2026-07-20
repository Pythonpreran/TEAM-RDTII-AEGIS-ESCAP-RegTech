"""Validation Service.

Compares system findings to ESCAP published RDTII country profiles; reports
agreement/disagreement counts; and names the indicator and differing finding for
each disagreement, with an unresolved-indicator note when the indicator cannot
be identified. (Requirement 16)
"""

from aegis.validation.ground_truth import (
    ComparisonVerdict,
    GroundTruthValidator,
    IndicatorComparison,
    InMemoryProfileRegistry,
    ProfileNotFoundError,
    ProfileRegistry,
    ProfileScore,
    PublishedProfile,
    SystemStance,
    ValidationReport,
    natural_indicator_key,
)

__all__ = [
    "ProfileScore",
    "PublishedProfile",
    "SystemStance",
    "ComparisonVerdict",
    "IndicatorComparison",
    "ValidationReport",
    "ProfileRegistry",
    "InMemoryProfileRegistry",
    "ProfileNotFoundError",
    "GroundTruthValidator",
    "natural_indicator_key",
]
