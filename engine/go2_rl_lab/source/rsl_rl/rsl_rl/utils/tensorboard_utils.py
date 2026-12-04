from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch.utils.tensorboard import SummaryWriter


class TensorboardSummaryWriter(SummaryWriter):


    def add_custom_scalars(
        self,
        tag_scalar_dict: Mapping[str, Any],
        *,
        step_metric: str,
    ) -> None:


        if step_metric not in tag_scalar_dict:
            raise KeyError(f"Custom scalar data does not contain step metric {step_metric!r}.")

        global_step = int(tag_scalar_dict[step_metric])
        for tag, scalar_value in tag_scalar_dict.items():
            if tag == step_metric:
                continue
            SummaryWriter.add_scalar(self, tag, scalar_value, global_step=global_step)


__all__ = ["TensorboardSummaryWriter"]
