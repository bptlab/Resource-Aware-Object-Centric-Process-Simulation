# pm4py defines ``__hash__`` as ``id(self)`` on ``Place``, ``Transition`` and
# ``Arc``, so any ``set`` of them iterates in heap allocation order: different
# in every process, and unaffected by ``PYTHONHASHSEED``.

import typing as t

import pm4py.objects.petri_net.obj

Place = pm4py.objects.petri_net.obj.PetriNet.Place


def transition_key(
    transition: t.Any,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    # pm4py names transitions with ``uuid4()``, random per process, so the
    # name cannot be used for ordering. Place names are stable.
    return (
        transition.label or "",
        tuple(sorted(arc.source.name for arc in transition.in_arcs)),
        tuple(sorted(arc.target.name for arc in transition.out_arcs)),
    )


def node_key(node: t.Any) -> tuple[t.Any, ...]:
    if isinstance(node, Place):
        return (0, node.name, (), ())
    return (1, *transition_key(node))


def places(net: t.Any) -> tuple[t.Any, ...]:
    return tuple(sorted(net.places, key=lambda place: place.name))


def transitions(net: t.Any) -> tuple[t.Any, ...]:
    return tuple(sorted(net.transitions, key=transition_key))


def in_arcs(node: t.Any) -> tuple[t.Any, ...]:
    return tuple(sorted(node.in_arcs, key=lambda arc: node_key(arc.source)))


def out_arcs(node: t.Any) -> tuple[t.Any, ...]:
    return tuple(sorted(node.out_arcs, key=lambda arc: node_key(arc.target)))
