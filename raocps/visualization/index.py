# Built after the reports have been written rather than during, so that they
# describe what is on disk: a run can legitimately skip a report, and neither
# the index nor the navigation should link to a page that was never produced.

import dataclasses
import html
import importlib.resources
import logging
import pathlib
import re

from raocps.core import artifacts
from raocps.visualization import render

logger = logging.getLogger(__name__)

# The bar is written between the markers rather than replacing them, because
# ``build`` runs again once the simulation has added its reports and has to be
# able to widen a bar it wrote earlier.
_NAV_OPEN = "<!-- nav -->"
_NAV_CLOSE = "<!-- /nav -->"
_NAV_REGION = re.compile(
    re.escape(_NAV_OPEN) + ".*?" + re.escape(_NAV_CLOSE) + "|" + _NAV_OPEN,
    re.DOTALL,
)


@dataclasses.dataclass(frozen=True)
class Report:
    datafile: artifacts.DataFile
    name: str
    what: str
    group: str


REPORTS: tuple[Report, ...] = (
    Report(
        artifacts.DataFile.REPORT_OCPN,
        "Process model",
        "The discovered object-centric Petri net",
        "Discovered from the log",
    ),
    Report(
        artifacts.DataFile.REPORT_OBJECTS_ORIGINAL,
        "Objects in the log",
        "How the real objects reference one another",
        "Discovered from the log",
    ),
    Report(
        artifacts.DataFile.REPORT_RESOURCES,
        "Resources",
        "Each resource's calendar, capabilities and partners",
        "Discovered from the log",
    ),
    Report(
        artifacts.DataFile.REPORT_SCHEMA_DISTRIBUTIONS,
        "Schema distributions",
        "How often each object relationship occurs",
        "Discovered from the log",
    ),
    Report(
        artifacts.DataFile.REPORT_OBJECTS_GENERATED,
        "Generated objects",
        "How the simulated objects reference one another",
        "Produced by the simulation",
    ),
    Report(
        artifacts.DataFile.REPORT_SCHEMA_COMPARISON,
        "Schema comparison",
        "Generated distributions against the ones learned from the log",
        "Produced by the simulation",
    ),
    Report(
        artifacts.DataFile.REPORT_SIMULATION,
        "Simulation replay",
        "Token movement through the net, step by step",
        "Produced by the simulation",
    ),
)


def _filename(report: Report) -> str:
    return pathlib.PurePosixPath(report.datafile.value).name


def _nav(present: tuple[Report, ...], current: Report | None) -> str:
    links = ['<a href="index.html">Index</a>']
    for report in present:
        label = html.escape(report.name)
        if report is current:
            links.append(f'<span class="here">{label}</span>')
        else:
            links.append(f'<a href="{_filename(report)}">{label}</a>')
    return (
        '<nav class="report-nav" style="display:flex;gap:14px;flex-wrap:wrap;'
        "align-items:center;padding:8px 16px;background:#1c2530;"
        'font:13px -apple-system,BlinkMacSystemFont,sans-serif;">'
        + "".join(links)
        + "</nav>"
        + "<style>.report-nav a{color:#9dc0e8;text-decoration:none}"
        ".report-nav a:hover{text-decoration:underline}"
        ".report-nav .here{color:#fff;font-weight:600}</style>"
    )


def _cards(present: tuple[Report, ...]) -> str:
    blocks, group = [], None
    for report in REPORTS:
        if report.group != group:
            group = report.group
            blocks.append(f'<div class="group">{html.escape(group)}</div>')
        missing = "" if report in present else " missing"
        href = (
            f' href="{_filename(report)}"'
            if report in present
            else ' href="#" onclick="return false"'
        )
        blocks.append(
            f'<a class="card{missing}"{href}>'
            f'<div class="name">{html.escape(report.name)}</div>'
            f'<div class="what">{html.escape(report.what)}</div></a>'
        )
    return "\n".join(blocks)


def _with_nav(text: str, bar: str) -> str:
    return _NAV_REGION.sub(lambda _: bar, text, count=1)


def build(project: artifacts.Project) -> pathlib.Path | None:
    """``None`` when the run produced no reports at all."""
    logger.info("Writing the report index")
    present = tuple(
        report for report in REPORTS if project.path(report.datafile).exists()
    )
    if not present:
        return None

    d3 = project.path(artifacts.DataFile.REPORT_D3)
    d3.parent.mkdir(parents=True, exist_ok=True)
    d3.write_bytes(
        importlib.resources.files("raocps.visualization")
        .joinpath("assets", "d3.v7.min.js")
        .read_bytes()
    )

    for report in present:
        page = project.path(report.datafile)
        text = page.read_text(encoding="utf-8")
        bar = _NAV_OPEN + _nav(present, report) + _NAV_CLOSE
        page.write_text(_with_nav(text, bar), encoding="utf-8")

    return render.render(
        "index.html",
        project.path(artifacts.DataFile.REPORT_INDEX),
        project_name=html.escape(str(project.directory)),
        cards=_cards(present),
    )
