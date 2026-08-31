import typing as t

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--regen-golden",
        action="store_true",
        default=False,
        help="Rewrite the golden files from this run instead of comparing.",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Keep the default run fast; slower tiers are opted into with ``-m``."""
    if config.getoption("-m"):
        return
    skip = pytest.mark.skip(
        reason="slower tier; select it explicitly, e.g. pytest -m slow"
    )
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def regenerate(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--regen-golden"))


@pytest.fixture
def announce(request: pytest.FixtureRequest) -> t.Callable[[str], None]:
    """Report a line to the terminal, pass or fail.

    Goes through the terminal reporter rather than ``print`` so that it is not
    swallowed by output capture, and shows up while the run is still going.
    """
    reporter = request.config.pluginmanager.get_plugin("terminalreporter")

    def report(message: str) -> None:
        if reporter is None:  # -p no:terminal
            return
        reporter.write_line(message)

    return report
