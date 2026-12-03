import importlib
import sys

import pytest


def test_wilor_utils_load_without_the_pyrender_renderers(tmp_path, monkeypatch):
    from robohand.recon.wilor import skip_renderers

    # A stand-in for WiLoR's package layout whose renderer modules fail on import, as pyrender does
    # without an OpenGL platform.
    utils = tmp_path / "wilor" / "utils"
    utils.mkdir(parents=True)
    (tmp_path / "wilor" / "__init__.py").write_text("")
    (utils / "__init__.py").write_text("from .renderer import Renderer\nfrom .mesh_renderer import MeshRenderer\n")
    for name in ("renderer", "mesh_renderer"):
        (utils / f"{name}.py").write_text("raise ImportError('Unable to load EGL library')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    previous = {name: module for name, module in sys.modules.items() if name == "wilor" or name.startswith("wilor.")}
    for name in previous:
        del sys.modules[name]
    try:
        skip_renderers()
        loaded = importlib.import_module("wilor.utils")
        with pytest.raises(RuntimeError, match="without rendering"):
            loaded.MeshRenderer(None, faces=None)
    finally:
        for name in [n for n in sys.modules if n == "wilor" or n.startswith("wilor.")]:
            del sys.modules[name]
        sys.modules.update(previous)
