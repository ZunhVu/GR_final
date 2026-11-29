"""Start TensorBoard even when setuptools no longer ships pkg_resources (setuptools >= 81).

TensorBoard 2.20 imports pkg_resources only to list its plugins; this supplies that one function from
importlib.metadata, then runs TensorBoard with the given arguments:

    python rl/tensorboard_launch.py --logdir rl/runs
"""
import importlib.metadata as md
import sys
import types

try:
    import pkg_resources  # noqa: F401
except ImportError:
    class _EntryPoint:
        def __init__(self, ep):
            self._ep = ep
            self.name = ep.name

        def resolve(self):
            return self._ep.load()

        load = resolve

    def iter_entry_points(group, name=None):
        for ep in md.entry_points(group=group):
            if name is None or ep.name == name:
                yield _EntryPoint(ep)

    shim = types.ModuleType("pkg_resources")
    shim.iter_entry_points = iter_entry_points
    sys.modules["pkg_resources"] = shim

from tensorboard.main import run_main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "tensorboard"
    run_main()
