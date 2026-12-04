"""Tiny helper so scripts can import the `dtta` package without installing it.

Each script starts with:

    import _path  # noqa: F401  (adds ../src to sys.path)

which is the simplest thing that works in a course repo run from notebooks or
the command line. If you prefer, `pip install -e .` from the project root also
makes `dtta` importable and you can delete these two lines.
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
