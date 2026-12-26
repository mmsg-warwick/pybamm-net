import ast
import importlib
from pathlib import Path

import pytest

import pybamm_net

# Bottom to top: each layer may import only from the layers before it. The
# definition of a model is data and depends on none of them.
LAYERS = [
    "definition",
    "geometry",
    "species",
    "constitutive",
    "reactions",
    "parameters",
    "builder",
    "prebuilt",
]
SRC = Path(pybamm_net.__file__).parent


def test_version():
    assert isinstance(pybamm_net.__version__, str)


@pytest.mark.parametrize("layer", LAYERS)
def test_layers_import(layer):
    importlib.import_module(f"pybamm_net.{layer}")


@pytest.mark.parametrize("group", ["models", "parameter_sets"])
def test_entry_points(group):
    entries = getattr(pybamm_net, group)
    assert entries.group == group
    for name in entries:
        assert entries[name] is not None
    with pytest.raises(KeyError):
        entries["not registered"]


def test_registered_entry_points():
    from pybamm_net.parameters import lgm50_net, lgm50_net_sei

    assert pybamm_net.models["FullCell"] is pybamm_net.FullCell
    assert pybamm_net.models["FullCellWithSEI"] is pybamm_net.FullCellWithSEI
    assert pybamm_net.parameter_sets["LGM50_NET"] is lgm50_net.get_parameter_values
    assert (
        pybamm_net.parameter_sets["LGM50_NET_SEI"] is lgm50_net_sei.get_parameter_values
    )


def _imported_layers(path: Path) -> set[str]:
    """Layers of this package imported by the module at ``path``."""
    package = ["pybamm_net", *path.relative_to(SRC).parts[:-1]]
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *filter(None, [node.module])])
            modules = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        else:
            continue
        for module in modules:
            parts = module.split(".")
            if parts[0] == "pybamm_net" and len(parts) > 1 and parts[1] in LAYERS:
                found.add(parts[1])
    return found


@pytest.mark.parametrize("layer", LAYERS)
def test_layers_depend_downward_only(layer):
    allowed = set(LAYERS[: LAYERS.index(layer) + 1])
    for path in (SRC / layer).rglob("*.py"):
        upward = _imported_layers(path) - allowed
        assert not upward, f"{path.relative_to(SRC)} imports from {sorted(upward)}"


def test_layer_check_sees_relative_imports(tmp_path, monkeypatch):
    module = tmp_path / "species" / "bad.py"
    module.parent.mkdir()
    module.write_text("from ..builder import x\nfrom .. import reactions\n")
    monkeypatch.setattr(f"{__name__}.SRC", tmp_path)
    assert _imported_layers(module) == {"builder", "reactions"}
