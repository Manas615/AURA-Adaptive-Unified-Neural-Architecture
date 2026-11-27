"""Schedules progressively smaller supernetwork configurations."""

from typing import Iterable, Sequence


class ProgressiveShrinking:
    def __init__(self, stages: Sequence[dict]):
        self.stages = list(stages)

    def stage_for_epoch(self, epoch: int) -> dict:
        if not self.stages:
            raise ValueError("progressive shrinking requires at least one stage")
        for stage in self.stages:
            if epoch < int(stage["epoch_end"]):
                return stage
        return self.stages[-1]

