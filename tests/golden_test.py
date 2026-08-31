"""End-to-end characterisation of the pipeline.

Each scenario is run twice: once on its original log, and once on the log the
first run simulated.  The second pass is what catches a model that can only
consume real data, and it is nearly free — a simulated log is far smaller than
the log it was learned from.
"""

import pathlib
import typing as t

import golden
import pipeline
import pytest
import scenarios

GOLDEN_ROOT = pathlib.Path(__file__).parent / "golden"

_TIER_MARKS = {
    scenarios.Tier.SLOW: pytest.mark.slow,
}


def _cases() -> list[t.Any]:
    return [
        pytest.param(
            scenario,
            id=scenario.name,
            marks=[_TIER_MARKS[scenario.tier]]
            if scenario.tier in _TIER_MARKS
            else [],
        )
        for scenario in scenarios.SCENARIOS
    ]


def _check_pass(
    scenario: scenarios.Scenario,
    label: str,
    project_dir: pathlib.Path,
    regenerate: bool,
) -> None:
    golden_dir = GOLDEN_ROOT / scenario.name / label
    for datafile in golden.PINNED:
        golden.check(
            golden_dir,
            golden.golden_name(datafile),
            golden.artifact_content(project_dir, datafile),
            regenerate=regenerate,
        )
    golden.check(
        golden_dir,
        "digests",
        golden.digests(project_dir),
        regenerate=regenerate,
    )
    golden.assert_every_generated_object_reaches_sink(project_dir)


@pytest.mark.parametrize("scenario", _cases())
def test_pipeline_output_is_unchanged(
    scenario: scenarios.Scenario,
    tmp_path: pathlib.Path,
    regenerate: bool,
    announce: t.Callable[[str], None],
) -> None:
    announce(f"{scenario.name}: writing to {tmp_path}")

    first_pass_dir = pipeline.first_pass(scenario, tmp_path)
    _check_pass(scenario, "first-pass", first_pass_dir, regenerate)

    if scenario.second_pass is None:
        pytest.skip(f"{scenario.name} has no second pass configured")

    second_pass_dir = pipeline.second_pass(scenario, first_pass_dir, tmp_path)
    _check_pass(scenario, "second-pass", second_pass_dir, regenerate)
