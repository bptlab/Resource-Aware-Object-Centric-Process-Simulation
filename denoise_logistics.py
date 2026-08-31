"""Drop the containers and transport documents that never depart.

`data/container_logistics.sqlite` holds objects that are handled all the way
through the process and then never leave the terminal: containers and
transport documents that take part in no `Depart` event. They are noise — an
unfinished tail of the log rather than behaviour worth mining — and they drag
their activities along with them. Transport documents also tag along on the
departure and on the reschedule without being what those activities are about,
so once the noise is gone they are detached from both: `Depart` and
`Reschedule Container` track containers only, everywhere else the two stay
together.

This script strips them out, and then strips out whatever they leave dangling:
a customer order whose only transport document was noise is registered and then
points at nothing. Resources are lifted out of the log first, so that whether an
event survives is decided by the objects flowing through the process alone, and
put back afterwards onto the events that survived.
"""

import logging
import logging.config
import pathlib

import pandas as pd
import pm4py

import log_config
from raocps.core import artifacts

logging.config.dictConfig(log_config.log_config())
logger = logging.getLogger(__name__)

OCEL_PATH = pathlib.Path("data/container_logistics.sqlite")
OUTPUT_PATH = pathlib.Path("data/container_logistics-denoised.sqlite")

# The same resource types main.py mines the log with.
RESOURCE_OBJECT_TYPES = ["Forklift", "Truck", "Vehicle"]
# Types that are only meaningful if they make it out of the terminal.
NOISE_OBJECT_TYPES = ["Container", "Transport Document"]
# The activity they have to reach to count as finished.
ANCHOR_ACTIVITY = "Depart"
# Activities that are about the container alone; the transport document
# tags along on them without being what they are about.
CONTAINER_ONLY_ACTIVITIES = [ANCHOR_ACTIVITY, "Reschedule Container"]
# Objects of the first type are meaningless without one of the second, so they
# go the same way as whatever noise removal took their counterpart away.
REQUIRED_LINKS = [
    ("Customer Order", "Transport Document"),
    ("Container", "Handling Unit"),
    ("Handling Unit", "Container"),
]


def load_ocel(ocel_path: pathlib.Path) -> pm4py.OCEL:
    """Read the log the way the pipeline does, without any filtering."""
    if ocel_path.suffix == ".sqlite":
        pm4py.objects.ocel.validation.ocel20_rel_validation.apply(
            ocel_path.as_posix()
        )
    return artifacts.read_source_ocel(ocel_path)


def split_off_resources(
    relations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate the event-to-object relations of the resources."""
    is_resource = relations["ocel:type"].isin(RESOURCE_OBJECT_TYPES)
    return relations[~is_resource], relations[is_resource]


def partners(ocel: pm4py.OCEL) -> dict[str, set[str]]:
    """Which object types every object shares an event or an O2O link with."""
    type_of = dict(
        zip(ocel.objects["ocel:oid"], ocel.objects["ocel:type"], strict=True)
    )
    found: dict[str, set[str]] = {oid: set() for oid in type_of}
    for _, participants in ocel.relations.groupby("ocel:eid")["ocel:oid"]:
        for oid in participants:
            found[oid].update(
                type_of[other] for other in participants if other != oid
            )
    for left, right in zip(
        ocel.o2o["ocel:oid"], ocel.o2o["ocel:oid_2"], strict=True
    ):
        found[left].add(type_of[right])
        found[right].add(type_of[left])
    return found


def find_stranded_objects(ocel: pm4py.OCEL) -> set[str]:
    """Objects of a noise type that never take part in the anchor activity."""
    process_relations, _ = split_off_resources(ocel.relations)
    anchored = set(
        process_relations.loc[
            process_relations["ocel:activity"] == ANCHOR_ACTIVITY, "ocel:oid"
        ]
    )
    candidates = set(
        ocel.objects.loc[
            ocel.objects["ocel:type"].isin(NOISE_OBJECT_TYPES), "ocel:oid"
        ]
    )
    return candidates - anchored


def find_unlinked_objects(
    ocel: pm4py.OCEL, source: str, target: str
) -> set[str]:
    """Objects of `source` left with no object of `target` to belong to."""
    linked_to = partners(ocel)
    return {
        oid
        for oid in ocel.objects.loc[
            ocel.objects["ocel:type"] == source, "ocel:oid"
        ]
        if target not in linked_to[oid]
    }


def remove_objects(ocel: pm4py.OCEL, doomed: set[str]) -> pm4py.OCEL:
    """Delete `doomed` from the log, along with the events left empty by it."""
    if not doomed:
        return ocel
    process_relations, resource_relations = split_off_resources(ocel.relations)
    kept = process_relations[~process_relations["ocel:oid"].isin(doomed)]

    # An event whose every remaining participant was doomed is gone; its
    # resources go with it, since there is nothing left for them to work on.
    surviving_events = set(kept["ocel:eid"])
    dropped_events = ocel.events[
        ~ocel.events["ocel:eid"].isin(surviving_events)
    ]
    logger.info(
        "Removing %d objects and the %d events left with no objects of their"
        " own:\n%s",
        len(doomed),
        len(dropped_events),
        dropped_events["ocel:activity"].value_counts().to_string(),
    )

    resources_back = resource_relations[
        resource_relations["ocel:eid"].isin(surviving_events)
    ]
    # Both halves keep the row index they were split on, so sorting on it
    # restores the original order of the relations.
    ocel.relations = (
        pd.concat([kept, resources_back]).sort_index().reset_index(drop=True)
    )
    ocel.events = ocel.events[
        ocel.events["ocel:eid"].isin(surviving_events)
    ].reset_index(drop=True)
    ocel.objects = ocel.objects[
        ~ocel.objects["ocel:oid"].isin(doomed)
    ].reset_index(drop=True)

    ocel.o2o = ocel.o2o[
        ~ocel.o2o["ocel:oid"].isin(doomed)
        & ~ocel.o2o["ocel:oid_2"].isin(doomed)
    ].reset_index(drop=True)
    if len(ocel.e2e):
        ocel.e2e = ocel.e2e[
            ocel.e2e["ocel:eid"].isin(surviving_events)
            & ocel.e2e["ocel:eid_2"].isin(surviving_events)
        ].reset_index(drop=True)
    ocel.object_changes = ocel.object_changes[
        ~ocel.object_changes["ocel:oid"].isin(doomed)
    ].reset_index(drop=True)
    return ocel


def detach_type_from_activity(
    ocel: pm4py.OCEL, activity: str, object_type: str
) -> pm4py.OCEL:
    """Detach `object_type` from `activity`, which is not about it."""
    matches = (ocel.relations["ocel:activity"] == activity) & (
        ocel.relations["ocel:type"] == object_type
    )
    logger.info(
        "Detaching %d %s from %d %s events",
        matches.sum(),
        object_type,
        ocel.relations["ocel:eid"][matches].nunique(),
        activity,
    )
    ocel.relations = ocel.relations[~matches].reset_index(drop=True)
    return ocel


def remove_noise(ocel: pm4py.OCEL) -> pm4py.OCEL:
    ocel = remove_objects(ocel, find_stranded_objects(ocel))
    for source, target in REQUIRED_LINKS:
        ocel = remove_objects(ocel, find_unlinked_objects(ocel, source, target))
    return ocel


def check(ocel: pm4py.OCEL) -> None:
    """Report on the invariants the cleaned log is supposed to hold."""
    counts = ocel.objects["ocel:type"].value_counts()
    for source, target in REQUIRED_LINKS:
        unlinked = find_unlinked_objects(ocel, source, target)
        logger.log(
            logging.WARNING if unlinked else logging.INFO,
            "%d of %d %s objects are linked to no %s",
            len(unlinked),
            counts[source],
            source,
            target,
        )

    stranded = find_stranded_objects(ocel)
    stranded_types = ocel.objects[ocel.objects["ocel:oid"].isin(stranded)]
    for object_type in NOISE_OBJECT_TYPES:
        count = (stranded_types["ocel:type"] == object_type).sum()
        logger.log(
            logging.WARNING if count else logging.INFO,
            "%d of %d %s objects never reach %r",
            count,
            counts[object_type],
            object_type,
            ANCHOR_ACTIVITY,
        )

    orphans = set(ocel.objects["ocel:oid"]) - set(ocel.relations["ocel:oid"])
    if orphans:
        logger.warning(
            "%d objects are left without any event:\n%s",
            len(orphans),
            ocel.objects[ocel.objects["ocel:oid"].isin(orphans)]["ocel:type"]
            .value_counts()
            .to_string(),
        )


if __name__ == "__main__":
    ocel = load_ocel(OCEL_PATH)
    logger.info("Before: %s", ocel)
    check(ocel)

    ocel = remove_noise(ocel)
    logger.info("After noise removal: %s", ocel)
    check(ocel)

    for activity in CONTAINER_ONLY_ACTIVITIES:
        ocel = detach_type_from_activity(ocel, activity, "Transport Document")
    logger.info("After detaching: %s", ocel)

    OUTPUT_PATH.unlink(missing_ok=True)
    pm4py.write_ocel2_sqlite(ocel, OUTPUT_PATH.as_posix())
    logger.info("Wrote the cleaned log to %s", OUTPUT_PATH)
