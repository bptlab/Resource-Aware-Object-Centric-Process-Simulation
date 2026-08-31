import typing as t

import pandas as pd


class SupportDistribution:
    def __init__(
        self, path: str, object_type_schemata: dict[t.Any, float]
    ) -> None:
        self.path = path
        self.object_type_schemata = object_type_schemata
        self._make_prior_distribution()

    def _make_prior_distribution(self) -> None:
        items = [
            (card, frequency)
            for card, frequency in self.object_type_schemata.items()
        ]
        if not items:
            self.variance = 0
            self.support_steps = [1.0]
            return

        card_frequencies = pd.DataFrame(
            items, columns=["cardinality", "frequency"]
        )
        total = sum(card_frequencies["frequency"])
        mean = (
            sum(card_frequencies["cardinality"] * card_frequencies["frequency"])
            / total
        )
        card_frequencies["p"] = card_frequencies["frequency"] / total
        variance = sum(
            (card_frequencies["cardinality"] - mean).pow(2)
            * card_frequencies["p"]
        )
        self.variance = variance

        if variance < 0.1:
            self.support_steps = self._make_support_steps_for_single_value(mean)
        else:
            self.support_steps = self._make_support_steps_by_schema_frequencies(
                card_frequencies
            )

    def _make_support_steps_for_single_value(self, mean: float) -> list[float]:
        steps = dict.fromkeys(range(round(mean - 0.1) + 1), 1.0)
        steps[round(mean) + 1] = 0.0
        return list(steps.values())

    def _make_support_steps_by_schema_frequencies(
        self, schema_frequencies: pd.DataFrame
    ) -> list[float]:
        schemata = schema_frequencies["cardinality"]
        max_cardinality = int(schemata.max()) if not schemata.empty else 0
        support_steps = [1.0] + [0.0] * (max_cardinality + 1)
        support_product = 1.0

        for cardinality in range(len(support_steps) - 1):
            matching = schema_frequencies[
                schema_frequencies["cardinality"] == cardinality
            ]
            probability = (
                0.0 if matching.empty else float(matching["p"].iloc[0])
            )

            # The ratio can creep just past 1 on rounding, which would make a
            # saturated step mildly negative and let it cancel a positive
            # sibling out of a sum of supports.
            next_support = (
                max(0.0, 1 - probability / support_product)
                if support_product > 0
                else 0.0
            )
            support_product = next_support * support_product
            support_steps[cardinality + 1] = next_support

            if next_support < 0.00001:
                break

        return support_steps

    def get_support(self, cardinality: int) -> float:
        if cardinality >= len(self.support_steps):
            return 0.0
        return self.support_steps[cardinality]
