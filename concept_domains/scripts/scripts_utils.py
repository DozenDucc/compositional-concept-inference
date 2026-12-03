import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import diffuser.utils as utils


class Parser(utils.Parser):
    """Command-line parser shared by train.py, eval_train.py and learn_concepts.py.

    The domain is ``--dataset object_rearrangement`` (default); the matching
    ``config/<dataset>.py`` is loaded unless ``--config`` is given. Any key of that config can be overridden on the
    command line, e.g. ``--n_primitives 2 --latent_dim 32``.
    """
    dataset: str = 'object_rearrangement'
    config: str = None

    def process_args(self):
        if self.config is None:
            self.config = f'config.{self.dataset}'
