"""Training and evaluation tools for m2vconceal.

The package builds the training data (damage injection, tsfixer trimming,
bitstream features via m2vcdata, decoder labels, exclusion masks), evaluates
baselines and trains the models. Recordings and everything derived from them
live outside the repository under the data directory (see ``common.DATA``).

Run modules from the ``training`` directory, for example::

    python -m m2vconceal_train.pipeline --dry-run
"""
