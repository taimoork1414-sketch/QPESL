from copy import deepcopy
from typing import Callable, Iterable, Sequence, Tuple

import torch
from torch import nn


Batch = Tuple[torch.Tensor, torch.Tensor]
ClientTask = Tuple[Sequence[Batch], Batch]


def first_order_meta_update(
    model: nn.Module,
    client_tasks: Iterable[ClientTask],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inner_lr: float,
    meta_lr: float,
) -> float:
    if inner_lr <= 0 or meta_lr <= 0:
        raise ValueError("inner_lr and meta_lr must be positive.")

    tasks = list(client_tasks)
    if not tasks:
        raise ValueError("At least one client task is required.")
    if any(not support_batches for support_batches, _ in tasks):
        raise ValueError("Every client task must contain a support batch.")

    adapted_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not adapted_parameters:
        raise ValueError("The model must have trainable parameters.")

    accumulated_gradients = [torch.zeros_like(parameter) for parameter in adapted_parameters]
    query_loss_total = 0.0

    for support_batches, query_batch in tasks:
        adapted_model = deepcopy(model)
        adapted_model.train()
        task_parameters = [
            parameter for parameter in adapted_model.parameters() if parameter.requires_grad
        ]
        optimizer = torch.optim.SGD(task_parameters, lr=inner_lr)

        for features, targets in support_batches:
            optimizer.zero_grad(set_to_none=True)
            support_loss = loss_fn(adapted_model(features), targets)
            support_loss.backward()
            optimizer.step()

        query_features, query_targets = query_batch
        query_loss = loss_fn(adapted_model(query_features), query_targets)
        query_gradients = torch.autograd.grad(query_loss, tuple(task_parameters))
        query_loss_total += query_loss.detach().item()

        for accumulated, gradient in zip(accumulated_gradients, query_gradients):
            accumulated.add_(gradient.detach())

    with torch.no_grad():
        for parameter, gradient in zip(adapted_parameters, accumulated_gradients):
            parameter.add_(gradient / len(tasks), alpha=-meta_lr)

    return query_loss_total / len(tasks)
