"""Single-relation tasks of the object-rearrangement domain.

A state holds three shapes (circle, triangle, square), 7 numbers each:
x, y, size, angle and a one-hot shape type. A training task is one pairwise
relation "<shape1> right of|above <shape2>"; a held-out composition requires two
relations that share their reference shape (e.g. "circle right of triangle" and
"square above triangle") to hold in the same state.
"""
import numpy as np

from diffuser.datasets import object_rearrangement as OR

# The 12 training relations, in the order used by object_rearrangement.get_task
# and diffuser.utils.DemoSetSampler.
RELATIONS = [
    "circle right of triangle", "circle right of square",
    "triangle right of circle", "triangle right of square",
    "square right of circle", "square right of triangle",
    "circle above triangle", "circle above square",
    "triangle above circle", "triangle above square",
    "square above circle", "square above triangle",
]

# First entry of each relation's conditioning vector in training_dataset.pkl;
# object_rearrangement.get_task maps a conditioning vector to its relation with it.
RELATION_KEYS = np.array([
    -0.06979119, -0.06053966, -0.06120787, -0.05390831, -0.04821796,
    -0.06482547, -0.07765396, -0.06771035, -0.06354303, -0.06717855,
    -0.05195947, -0.0559589])

# Held-out compositions (pairs of relation indices sharing their reference shape).
HELD_OUT_COMPOSITIONS = [
    (0, 11),  # circle right of triangle  and  square above triangle
    (3, 7),   # triangle right of square  and  circle above square
    (4, 8),   # square right of circle    and  triangle above circle
]


def parse_relation(text):
    rel = 'right of' if ' right of ' in text else 'above'
    shape1, shape2 = text.split(f' {rel} ')
    return shape1, rel, shape2


def sample_relation_state(relation_idx):
    """Sample one (unnormalized) state satisfying a training relation.

    The third shape is placed so that it has no relation with the other two.
    Uses numpy's global random state.
    """
    shape1, rel, shape2 = parse_relation(RELATIONS[relation_idx])
    while True:
        state = OR.create_shape_from_cond(shape1, shape2, rel)
        if state is not None:
            return state


def relation_holds(state, text):
    """Evaluation predicate (the relaxed _eval variant) on an unnormalized state."""
    shape1, rel, shape2 = parse_relation(text)
    a, b = OR.get_shape(state, shape1), OR.get_shape(state, shape2)
    if a is None or b is None:
        return False
    return bool(OR.isRightOf_eval(a, b) if rel == 'right of' else OR.isAbove_eval(a, b))


def normalize_states(dataset, states):
    """Map unnormalized states to [-1, 1] with the training set's statistics."""
    x = (np.asarray(states) - dataset.mins) / (dataset.maxs - dataset.mins + 1e-5)
    return (x * 2 - 1).astype(np.float32)
