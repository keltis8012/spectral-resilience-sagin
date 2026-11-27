"""Location of the MATPOWER case files used by the transmission experiments.

The four cases are shipped under ``datasets/matpower`` at the repository root, so
a clone runs where it is unpacked.  Set ``MATPOWER_ROOT`` to point somewhere else.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

ROOT = os.environ.get(
    "MATPOWER_ROOT",
    os.path.abspath(os.path.join(HERE, os.pardir, "datasets", "matpower")),
)
