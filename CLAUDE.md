# pybamm-net

Standalone Python library on PyBaMM (26.12+) for battery models built from
non-equilibrium thermodynamics (NET), assembled from declared species, phases
and reactions. The long-run aim is for NET models to replace the DFN family.
The first target is the homogenised SEI model of Manmi, Pohl, Landstorfer and
Brosa Planella. Licence: BSD-3. Repo: mmsg-warwick/pybamm-net.

## Route
- The paper code lives in docs/refs/full_system_sei: a working, monolithic
  PyBaMM model of the full system with the growing SEI. It is the source of
  truth for the paper and is developed there, not here.
- This library is built against it: full_system_sei is the specification and
  the test reference. When the library reproduces the paper's figures to a
  stated tolerance, the paper repository installs the library instead.
- State: the full cell is assembled without an SEI (FullCell) and with a
  growing one (FullCellWithSEI), runs experiments and takes measured
  properties, and is checked against full_system_sei with its SEI off and on
  (steps 1 to 11 of the brief). The three figures of the paper are reproduced
  to the tolerances stated under step 12, with GrowthLimitedSEI as model B.
  That state is tagged v0.1.0.
- Under way, on branch api-redesign: the redesign of the API (step 14 of the
  brief, section "API design"). The formulation of a model is data, in
  pybamm_net.definition (regions, species, phases, reactions, laws by slot)
  and pybamm_net.representation, and must not import PyBaMM. net.Model takes
  it and is a PyBaMM model, built when it is made (pybamm_net.builder). The
  new API builds the cell without an SEI and with a growing one, and
  reproduces the three figures (steps 14a to 14e). The old API stays
  alongside until step 14f.

## Read first
- docs/PROJECT_BRIEF.md is the spec: goals, design principles, layers,
  conventions, scope, validation, next steps. Follow its steps in order and
  stop for review after each one.
- docs/refs/ holds the papers: "SEI 2.pdf" (homogenisation and reduced
  models), "SEI 1.pdf" (planar model, generalised mixing functions), and
  full_system_sei/main.tex (the full system for spherical particles, the
  paper this code serves).

## Reference code (read only)
- docs/refs/ holds full_system_sei (primary), parametrisation-NET (branch
  kawa_clean) and fixed_sei. Read them for equations, ideas and numerics.
  Never edit them and do not copy files from them: this is a rewrite.
- Known bug in fixed_sei: Gamma_e is missing the factor y. The correct
  form is Gamma_e = 1 + 2*kappa*y/(1 - 2*y) (SEI 2 Eq. 14).
- Known bug in parametrisation-NET: the entropy term of Gamma_electrode has
  the wrong sign, +(omega-1)^2/(omega D) for -(1-omega)^2/(omega D). Its
  fitted particle diffusivities were obtained with that Gamma.

## Conventions
- Sign: anodic-positive, normal from active material to electrolyte
  (as in SEI 2). The NET repo is reduction-positive: any sign wrapper
  goes at the model boundary, never inside the model.
- Electrolyte potential is the electrostatic one; translate to PyBaMM's
  Newman convention only for validation and for "vs Li" outputs.
- SI units; dimensional equations, dimensionless groups as diagnostics.
- NET parameter names (delta_g_A, y_n0, c_max, kappa, t_plus, D_e, lambda_e)
  are the names of this library. full_system_sei uses other names and
  PyBaMM's measured property functions: translate at the boundary.
- Layers depend downward only: assembly > reactions > constitutive >
  species/phases > geometry. Thermodynamic functions are defined once.
- Write maths with NumPy functions (np.log, np.exp); PyBaMM symbols accept
  them. Reductions (min, max) still need the pybamm functions.
- Solver: IDAKLUSolver (CasadiSolver is deprecated in PyBaMM 26.12).
- Experiments (constant current, constant voltage, rest) are a requirement
  of every model.
- Numerics: no clipping or flooring. No PyBaMM solver enforces variable
  bounds, so events stop the solve a margin (1e-6 by default) inside the
  domain of each mixing function, including at extrapolated surface values.
  All of this sits behind constitutive/variables.py.
- A flux boundary condition divides by the coefficient extrapolated to the
  boundary (pybamm.surf(D)), not the coefficient at the extrapolated unknown;
  only the former conserves the species.

## Commands
- uv sync            install
- uv run pytest      tests (-m "not slow" leaves out the month of cycling)
- uv run ruff check . lint
- uv run pytest --nbmake examples   run the example notebooks

## Working rules
- Every new function in the constitutive layer gets a unit test.
- Do not run long simulations without saying so first.
- Ask before adding dependencies.
- A new feature gets an example in a notebook under examples/, saved with
  its outputs.
