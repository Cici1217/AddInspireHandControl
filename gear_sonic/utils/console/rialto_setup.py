"""Compatibility entry point; implementation lives in gear_sonic.scene_modeling."""
from gear_sonic.scene_modeling.editor.setup import *  # noqa: F403

if __name__ == "__main__":
    from gear_sonic.utils.console.config import ROOT
    setup(ROOT)
