"""Webots launcher for the LLaVA-memory controller copy."""

import runpy
from pathlib import Path


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).with_name("multiscale_grid_controller.py")), run_name="__main__")