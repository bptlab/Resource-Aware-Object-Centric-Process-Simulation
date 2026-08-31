import enum


class Reports(enum.Enum):
    NONE = "none"
    #: Everything but the step-by-step replay, which is by far the largest
    #: thing a run writes: it records the marking after every step.
    WITHOUT_SIMULATION_STEPS = "without-simulation-steps"
    ALL = "all"

    @property
    def any_reports(self) -> bool:
        return self is not Reports.NONE

    @property
    def simulation_steps(self) -> bool:
        return self is Reports.ALL


__all__ = ["Reports"]
