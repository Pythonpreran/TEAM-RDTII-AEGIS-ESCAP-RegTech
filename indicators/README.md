# Indicator Definitions

This directory holds the framework-agnostic indicator definitions consumed by
the Indicator Engine (`src/aegis/indicators`). Each YAML file describes one
pillar of an RDTII (or other) framework and is compiled at load time into an
embedding query, keyword/regex matchers, and an LLM classification prompt — with
zero code changes (Requirement 9).

## Schema

Every file must provide the following required fields. A missing required field
causes the file to be rejected with a `MissingFieldError(field_name)`
(Requirement 9.6).

| Field | Required | Description |
|-------|----------|-------------|
| `framework` | yes | Framework name, e.g. `"RDTII 2.1"`. |
| `pillar` | yes | Pillar number. |
| `name` | yes | Pillar display name. |
| `indicators` | yes (non-empty) | List of indicator definitions. |
| `indicators[].id` | yes | Indicator identifier, e.g. `"P6-I2"`. |
| `indicators[].name` | yes | Indicator display name. |
| `indicators[].definition` | yes | Prose definition of the indicator. |
| `indicators[].keywords` | yes (non-empty) | Seed keywords for matchers + crawl. |
| `indicators[].deontic_signals` | yes | `mandatory` / `advisory` signal phrases. |
| `indicators[].few_shot_examples` | yes (>=1) | Labeled examples for the LLM prompt. |

## Files

- `pillar_6.yaml` — Cross-Border Data Policies (mandatory). Pillar 6, 4
  indicators (`P6-I1`..`P6-I4`).
- `pillar_7.yaml` — Domestic Data Protection & Privacy (mandatory). Pillar 7, 5
  indicators (`P7-I1`..`P7-I5`).
- Bonus pillars (8, 9, 12) can be dropped in as additional files (e.g.
  `pillar_8.yaml`) using the same schema and the same `P<pillar>-I<n>` id
  convention; they run through the identical two-pass + anti-hallucination path
  with zero code changes.

## Indicator id convention

Indicator ids follow `P<pillar>-I<n>`, where `<n>` is the indicator's position
within the pillar (1-based). For RDTII 2.1 this maps the official decimal
indicator numbers onto engine ids: `6.1` → `P6-I1`, `6.2` → `P6-I2`, …,
`7.5` → `P7-I5`.
