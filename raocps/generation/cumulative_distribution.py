import random
import typing as t


class CumulativeDistribution[KT]:
    def __init__(self, weighted_items: dict[KT, t.Any]) -> None:
        self._make_probabilities(weighted_items)
        self._make_cumulative_distribution()

    def _make_probabilities(self, weighted_items: dict[KT, t.Any]) -> None:
        items_weights_list = list(weighted_items.items())
        total = sum(count for _, count in items_weights_list)
        probabilities: list[tuple[KT, float]] = [
            (key, float(count) / float(total))
            for key, count in items_weights_list
        ]
        probabilities.sort(key=lambda item: -item[1])
        self.probabilities = probabilities

    def _make_cumulative_distribution(self) -> None:
        probabilities = self.probabilities
        cumulative_probability = 0.0
        cumulative: list[tuple[KT, float]] = []
        for key, probability in probabilities:
            cumulative.append((key, cumulative_probability + probability))
            cumulative_probability += probability
        cumulative[-1] = (cumulative[-1][0], 1.0)
        self.cumulative_distribution = cumulative

    def sample(self) -> KT:
        random_value = random.random()
        return next(
            entry[0]
            for entry in self.cumulative_distribution
            if entry[1] >= random_value
        )
