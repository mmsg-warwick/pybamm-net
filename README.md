# homogenised-sei

Battery models on [PyBaMM](https://pybamm.org) assembled from declared species,
phases and reactions, implementing the homogenised non-equilibrium-thermodynamics
model of Manmi, Pohl, Landstorfer and Brosa Planella, *A Homogenised Model for SEI
Growth in Porous Electrodes*.

Phase 1 is the SEI-free full cell. The design and scope are in
[docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

## Install

```bash
uv sync
```

Requires Python 3.11 to 3.15 and PyBaMM 26.12 or later.

## Develop

```bash
uv run pytest        # tests
uv run ruff check .  # lint
```

## Layout

The package is layered, and each layer imports only from the layers below it:

| Layer | Package | Responsibility |
| --- | --- | --- |
| 5 | `homogenised_sei.assembly` | submodels, cell boundary conditions, PyBaMM models |
| 4 | `homogenised_sei.reactions` | stoichiometry, kinetics, interface conditions |
| 3 | `homogenised_sei.constitutive` | thermodynamics, transport closures, effective properties |
| 2 | `homogenised_sei.species` | species and phase declarations, generic conservation |
| 1 | `homogenised_sei.geometry` | domains, meshes, transport scales |

## Licence

BSD-3-Clause, see [LICENSE](LICENSE).
