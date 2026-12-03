import random
from collections import defaultdict, namedtuple
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from diffuser.datasets import object_rearrangement


DemoSetBatch = namedtuple(
    "DemoSetBatch",
    ["concept_ids", "demos", "targets", "demo_indices", "target_indices", "concept_texts"],
)


class DemoSetSampler:
    """
    Utility to draw few-shot demo sets grouped by concept/task.

    Given a concept id c, it samples a set X = {x_j}_{j=1..M} with x_j ∈ R^{21},
    optionally with an extra target x_target from the same concept.
    """

    # Mirror the order used in object_rearrangement.get_task for deterministic ids.
    _COND_TEXTS = [
        "circle right of triangle",
        "circle right of square",
        "triangle right of circle",
        "triangle right of square",
        "square right of circle",
        "square right of triangle",
        "circle above triangle",
        "circle above square",
        "triangle above circle",
        "triangle above square",
        "square above circle",
        "square above triangle",
    ]

    def __init__(self, dataset, device: Optional[torch.device] = None):
        self.dataset = dataset
        self.device = device or torch.device("cpu")
        self.obs_dim = getattr(dataset, "observation_dim", 21)
        self._label_to_indices = self._build_label_index()

    def _task_id_from_cond(self, cond: Sequence[float]) -> int:
        cond_text = object_rearrangement.get_task(cond)
        return self._COND_TEXTS.index(cond_text)

    def _build_label_index(self):
        label_to_indices = defaultdict(list)
        for idx, cond in enumerate(self.dataset.conditions):
            label = self._task_id_from_cond(cond)
            label_to_indices[label].append(idx)
        # Ensure every known label has at least one entry for sampling with replacement.
        for label in range(len(self._COND_TEXTS)):
            if not label_to_indices[label]:
                raise ValueError(f"No samples found for concept id {label} ({self._COND_TEXTS[label]})")
        return label_to_indices

    def sample(
        self,
        batch_size: int = 1,
        demos_per_task: int = 2,
        return_target: bool = False,
    ) -> DemoSetBatch:
        concept_ids: List[int] = []
        concept_texts: List[str] = []
        demo_sets: List[np.ndarray] = []
        demo_indices: List[List[int]] = []
        target_samples: List[np.ndarray] = []
        target_indices: List[int] = []

        for _ in range(batch_size):
            concept_id = random.randrange(len(self._COND_TEXTS))
            concept_ids.append(concept_id)
            concept_texts.append(self._COND_TEXTS[concept_id])
            pool = self._label_to_indices[concept_id]
            chosen = random.choices(pool, k=demos_per_task)
            demo_indices.append(chosen)
            demo_sets.append(self.dataset.observations[chosen])
            if return_target:
                target_idx = random.choice(pool)
                target_indices.append(target_idx)
                target_samples.append(self.dataset.observations[target_idx])

        demos = torch.tensor(np.stack(demo_sets), device=self.device, dtype=torch.float32)
        targets = (
            torch.tensor(np.stack(target_samples), device=self.device, dtype=torch.float32)
            if return_target
            else None
        )
        return DemoSetBatch(
            concept_ids=torch.tensor(concept_ids, device=self.device),
            demos=demos,
            targets=targets,
            demo_indices=demo_indices,
            target_indices=target_indices if return_target else None,
            concept_texts=concept_texts,
        )
