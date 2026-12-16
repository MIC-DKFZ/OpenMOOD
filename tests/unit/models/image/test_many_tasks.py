# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Many-Tasks-Make-Light-Work port: fold data, one training step, fold ensemble.

Equivalence to the original code is checked against the original repository in
``results/mood3d/scripts/mtmtlw/verify_port.py``.
"""

from types import SimpleNamespace

import numpy as np
import torch

from anomalib.models.image.many_tasks import ManyTasks, ManyTasksModel, fold_datasets


def _volumes(n: int, size: int = 48) -> list[SimpleNamespace]:
    """Noisy balls ("brains") on an exactly-zero background, as anomalib dataset items."""
    grid = np.stack(np.meshgrid(*[np.arange(size)] * 3, indexing="ij"))
    ball = ((grid - size / 2) ** 2).sum(0) < (0.4 * size) ** 2
    rng = np.random.default_rng(0)
    return [SimpleNamespace(image=torch.from_numpy(ball * (0.5 + 0.1 * rng.random(ball.shape)))[None].float())
            for _ in range(n)]


def test_fold_data_training_step_and_ensemble() -> None:
    """Fold split and task items, a training step with gradients, and the ensemble's averaged map."""
    np.random.seed(0)  # noqa: NPY002 - the original tasks draw from the global generator
    train, val = fold_datasets(_volumes(10), fold=0)
    # fold 0 trains on tasks 0-3 with the first 8 volumes and validates on smooth intensity changes with the last 2
    assert train.volumes.indices == list(range(8))
    assert val.volumes.indices == [8, 9]
    assert [type(t).__name__ for t in val.tasks] == ["SmoothIntensityChangeTask"]

    normal, augmented, label = val[0]
    assert normal.shape == augmented.shape == label.shape == (1, 48, 48, 48)
    assert label.min() >= 0
    assert 0 < label.max() <= 1
    assert normal[normal != 0].mean().abs() < 1e-4  # z-normalised inside the foreground

    model = ManyTasks()
    loss = model.training_step([torch.stack(t) for t in zip(train[0], train[1], strict=True)])
    loss.backward()
    assert torch.isfinite(loss)
    assert model.model.networks[0].seg_outputs[-1].weight.grad.abs().sum() > 0

    # the paper's model averages the raw maps of the fold networks
    ensemble = ManyTasksModel(num_networks=2).eval()
    singles = [ManyTasksModel().eval() for _ in ensemble.networks]
    for single, network in zip(singles, ensemble.networks, strict=True):
        single.networks[0] = network
    with torch.no_grad():
        mean = torch.stack([single.raw_map(normal[None]) for single in singles]).mean(0)
        assert torch.allclose(ensemble.raw_map(normal[None]), mean, atol=1e-6)
        out = ensemble(_volumes(1)[0].image[None])
    assert out.anomaly_map.shape == (1, 1, 48, 48, 48)
    assert out.pred_score.shape == (1,)
    assert 0 <= out.anomaly_map.min() <= out.anomaly_map.max() <= 1
