"""Run a full co-review of a target paper. The same as ``scholarpeer review``."""

from __future__ import annotations

import sys

from scholarpeer.cli import app

if __name__ == "__main__":
    app(["review", *sys.argv[1:]])
