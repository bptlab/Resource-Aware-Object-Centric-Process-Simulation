import abc
import collections
import collections.abc
import enum

import numpy as np
import scipy

from raocps.generation import cumulative_distribution, support_distribution
from raocps.model import distributions, object_type_graph

#: A value a fitted distribution is given, and can produce again. Cardinalities
#: are integers, durations floats, and object attributes are often categorical.
type Sample = str | int | float

#: Samples to fit a distribution to.  A sequence rather than a list so that
#: the narrower ``list[int]`` and ``list[float]`` the artifacts hold fit too.
type SampleSequence = collections.abc.Sequence[Sample]

#: Object type -> label -> the samples observed for it.
type Distributions = dict[str, dict[str, list[Sample]]]


class DistributionKind(enum.Enum):
    CUSTOM = "CUSTOM"
    NORMAL = "NORMAL"
    EXPONENTIAL = "EXPONENTIAL"


class DataType(enum.Enum):
    INTEGER = "INTEGER"
    CONTINUOUS = "CONTINUOUS"
    CATEGORICAL = "CATEGORICAL"


class Predictor(abc.ABC):
    @abc.abstractmethod
    def sample(self) -> Sample: ...

    def frequency_distribution(self) -> dict[Sample, float]:
        return {}


class CustomPredictor(Predictor):
    def __init__(self, weighted_items: dict[Sample, float]) -> None:
        self.probability_mass_function = (
            cumulative_distribution.CumulativeDistribution(weighted_items)
        )

    def sample(self) -> Sample:
        return self.probability_mass_function.sample()

    def frequency_distribution(self) -> dict[Sample, float]:
        return dict(self.probability_mass_function.probabilities)


class NormalPredictor(Predictor):
    def __init__(
        self, mean: float, standard_deviation: float, data_type: DataType
    ) -> None:
        self.mean = mean
        self.standard_deviation = standard_deviation
        self.data_type = data_type

    def sample(self) -> Sample:
        sample_value = -1.0
        attempt = 0
        while sample_value < 0:
            if attempt > 100000:
                raise ValueError(
                    "Gave up drawing a non-negative integer sample after"
                    f" {attempt} attempts"
                )
            sample_value = np.random.normal(
                self.mean, self.standard_deviation, 1
            )[0]
            if self.data_type != DataType.INTEGER:
                break
            attempt += 1
        return sample_value


class ExponentialPredictor(Predictor):
    def __init__(self, scale: float, loc: float) -> None:
        self.scale = scale
        self.loc = loc

    def sample(self) -> Sample:
        return np.random.exponential(self.scale) + self.loc


class DistributionFitter:
    def __init__(
        self,
        kind: DistributionKind,
        data_type: DataType,
        data: SampleSequence,
    ) -> None:
        self.kind = kind
        self.data_type = data_type
        self.parameters: str = ""
        self.default_axis: list[Sample] = []
        self.predictor = self._fit(data)

    def _fit(self, data: SampleSequence) -> Predictor:
        if self.kind == DistributionKind.CUSTOM:
            return self._fit_custom(data)
        if self.kind == DistributionKind.NORMAL:
            return self._fit_normal(data)
        if self.kind == DistributionKind.EXPONENTIAL:
            return self._fit_exponential(data)
        raise ValueError(f"Unknown distribution kind: {self.kind}")

    def _fit_custom(self, data: SampleSequence) -> Predictor:
        parameters = ""
        value_count = len(data)

        weighted_values: dict[Sample, float] = {}

        if self.data_type == DataType.CONTINUOUS:
            if value_count == 0:
                return CustomPredictor({})
            parameters = "bins=50; "
            bins = 50
            data_sorted = sorted(data)
            maxvalue = max(data_sorted)
            minvalue = min(data_sorted)
            bin_width = (
                (float(maxvalue) - float(minvalue)) / bins if bins > 0 else 1
            )
            weighted_values = {
                float(minvalue)
                + round((bin_index + 1) * bin_width * 100) / 100: 0
                for bin_index in range(bins)
            }
            bin_centers = sorted(weighted_values.keys())
            data_index = 0
            bin_index = 0
            bin_max = float(minvalue) + bin_width
            while data_index < value_count:
                current_value = float(data_sorted[data_index])
                while bin_max < current_value - 0.001 and bin_index < bins - 1:
                    bin_max += bin_width
                    bin_index += 1
                bin_center = (
                    bin_centers[bin_index]
                    if bin_index < len(bin_centers)
                    else bin_centers[-1]
                )
                weighted_values[bin_center] = (
                    weighted_values.get(bin_center, 0) + 1
                )
                data_index += 1
            for value, frequency in weighted_values.items():
                if frequency > 0:
                    ratio = float(frequency) / value_count
                    parameters += f"{float(value)}: {round(ratio, 2)}; "
        else:
            for value in sorted(set(data)):
                ratio = float(data.count(value)) / value_count
                rounded_ratio = round(ratio * 100) / 100
                parameters += f"{value}: {rounded_ratio}; "
                weighted_values[value] = ratio

        self.default_axis = (
            sorted(weighted_values.keys()) if weighted_values else []
        )
        self.parameters = parameters[:-2] if parameters else ""
        return CustomPredictor(
            {
                value: float(count)
                for value, count in collections.Counter(data).items()
            }
        )

    def _fit_normal(self, data: SampleSequence) -> Predictor:
        mean, standard_deviation = scipy.stats.norm.fit(
            [float(value) for value in data]
        )
        self.parameters = f"mu: {mean}; std: {standard_deviation}"
        return NormalPredictor(mean, standard_deviation, self.data_type)

    def _fit_exponential(self, data: SampleSequence) -> Predictor:
        scale, loc = scipy.stats.expon.fit([float(value) for value in data])
        self.parameters = f"scale: {scale}; loc: {loc}"
        return ExponentialPredictor(scale, loc)

    def draw(self) -> Sample:
        return self.predictor.sample()


class AttributeParameterization:
    def __init__(
        self,
        label: str,
        data: SampleSequence,
        data_type: DataType | None = None,
    ) -> None:
        self.label = label
        self.data = data

        if data_type is None:
            data_type = self._fit_data_type()
        self.data_type = data_type

        self._fit_distribution()

    def _fit_data_type(self) -> DataType:
        if not self.data:
            return DataType.CATEGORICAL
        if all(isinstance(value, int) for value in self.data):
            return DataType.INTEGER
        try:
            for value in self.data:
                float(value)
            return DataType.CONTINUOUS
        except (ValueError, TypeError):
            return DataType.CATEGORICAL

    def _fit_distribution(self) -> None:
        self.fitter = (
            DistributionFitter(
                DistributionKind.CUSTOM, self.data_type, self.data
            )
            if self.data
            else None
        )

    def draw(self) -> Sample:
        if self.fitter is None:
            raise ValueError(
                f"Nothing was fitted for '{self.label}': no data. "
                "Check that the seed type is not just one object "
                "in the original log"
            )
        return self.fitter.draw()

    def fitted_frequency_distribution(self) -> dict[Sample, float]:
        if self.fitter is None:
            return {}
        frequencies = self.fitter.predictor.frequency_distribution()
        return {
            axis: frequencies.get(axis, 0) for axis in self.fitter.default_axis
        }


class GeneratorParametrization:
    """Cardinality is keyed by type path, the rest by attribute name, so the
    two are held apart rather than sharing one heterogeneous mapping."""

    def __init__(
        self,
        object_types: list[str],
        schema_distributions: distributions.SchemaDistributions,
        object_attribute_distributions: Distributions,
        timing_distributions: distributions.TimingDistributions,
    ) -> None:
        self.object_types = object_types
        self.component_arrival_rate = (
            timing_distributions.component_arrival_rate
        )

        self.cardinality_parameters: dict[
            str, dict[object_type_graph.TypePath, AttributeParameterization]
        ] = {
            object_type: {
                path: AttributeParameterization(
                    label=" → ".join(path),
                    data=cardinalities,
                    data_type=DataType.INTEGER,
                )
                for path, cardinalities in schema_distributions.paths_for(
                    object_type
                ).items()
            }
            for object_type in object_types
        }

        self.attribute_parameters: dict[
            str, dict[str, AttributeParameterization]
        ] = {
            object_type: {
                attribute: AttributeParameterization(label=attribute, data=data)
                for attribute, data in object_attribute_distributions.get(
                    object_type, {}
                ).items()
            }
            for object_type in object_types
        }

        self.timing_parameters: dict[
            str, dict[str, AttributeParameterization]
        ] = {
            object_type: {
                attribute: AttributeParameterization(
                    label=attribute,
                    data=times,
                    data_type=DataType.CONTINUOUS,
                )
                for attribute, times in (
                    timing_distributions.by_object_type.get(object_type, {})
                ).items()
            }
            for object_type in object_types
        }

        self.independent_arrival_parameters: dict[
            str, AttributeParameterization
        ] = {
            object_type: AttributeParameterization(
                label="Arrival Rates (independent)",
                data=gaps,
                data_type=DataType.CONTINUOUS,
            )
            for object_type, gaps in (
                timing_distributions.independent_arrival_rates.items()
            )
        }

    def support_distributions(
        self,
    ) -> dict[
        str,
        dict[
            object_type_graph.TypePath,
            support_distribution.SupportDistribution,
        ],
    ]:
        by_object_type: dict[
            str,
            dict[
                object_type_graph.TypePath,
                support_distribution.SupportDistribution,
            ],
        ] = {}
        for object_type in self.object_types:
            object_type_distributions = {}
            for path, parameterization in self.cardinality_parameters[
                object_type
            ].items():
                distribution = parameterization.fitted_frequency_distribution()
                if distribution:
                    object_type_distributions[path] = (
                        support_distribution.SupportDistribution(
                            parameterization.label, distribution
                        )
                    )
            by_object_type[object_type] = object_type_distributions
        return by_object_type


def object_arrival_rate(
    component_arrival_rate: float,
    component_count: int,
    component_population: int,
) -> float:
    """Objects per second, or ``0.0`` when the log does not pin one.

    The mined rate is a gap between *component* arrivals, so it means
    something only alongside the number of components it was measured over.
    Applied to a different number of them -- a graph the generator cut into
    more pieces, or a population a tenth the size of the log's -- it
    stretches the simulated log by that very ratio, and the next pass mines
    the stretch back as the rate. How fast objects arrive is a property of
    the process rather than of how its graph happened to be partitioned, so
    it is computed from the log's own mined component count and population --
    :class:`~raocps.model.distributions.ConnectedComponentsStats` -- rather
    than from whatever component sizes this run happens to generate.
    """
    gaps = component_count - 1
    if gaps < 1 or not component_population or component_arrival_rate <= 0:
        return 0.0
    return component_population * component_arrival_rate / gaps
