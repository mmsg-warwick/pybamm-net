# How models are built in pybamm-net: API summary

Written Dec 11, 2026, for review of the API before it is built on further. It
describes branch `package-skeleton-and-thermodynamics`, so it does not include
the phase-separating additions of PR #1 (listed at the end). Both examples
were run when this was written.

## The idea

A model is built in five steps, one per layer. Each step only produces PyBaMM
expressions.

| Step | Layer | You write | You get |
| --- | --- | --- | --- |
| 1. Declare | `species`, `reactions` | `Species`, `Phase`, `Reaction` | data, no equations |
| 2. Place | `geometry`, `constitutive` | `Domain`, `occupancy(...)` | unknowns on domains |
| 3. Close | `constitutive`, `reactions` | a mixing function, a transport closure, kinetics | coefficients, potentials, current densities |
| 4. Balance | `species` | `Balance`, `ChargeBalance`, `Exchange`, collected in `Conservation` | `rhs`, `algebraic`, `boundary_conditions` |
| 5. Assemble | `assembly`, or by hand | a `pybamm.BaseModel` | a model PyBaMM can solve |

One rule replaces separate micro and macro models: an `Exchange` through an
interface becomes a boundary condition if the phase is microscale, and a
volumetric source if it is macroscale.

## Example 1: one particle, built by hand

A particle that exchanges lithium with an electrolyte of fixed composition and
potential, through an intercalation reaction.

```python
import pybamm

from pybamm_net.constitutive import LatticeDiffusion, LatticeGas, bound_events, occupancy
from pybamm_net.geometry import Domain, Scale
from pybamm_net.reactions import Reaction, butler_volmer
from pybamm_net.species import Balance, Conservation, Exchange, Phase, Species

# 1. Declare: species, phases, a reaction
li, electron, lattice = Species("Li"), Species("e-", charge=-1), Species("lattice")
li_ion, anion, solvent = Species("Li+", charge=1), Species("anion", charge=-1), Species("solvent")
solid = Phase("solid", (lattice, electron, li), mobile=li, scale=Scale.MICRO)
liquid = Phase("liquid", (solvent, li_ion, anion), mobile=li_ion, neutralised_by=(anion,))
intercalation = Reaction.from_sides(
    "intercalation",
    left=[(li_ion, liquid), (electron, solid)],
    right=[(li, solid)],
    current=(solid, liquid),  # j is positive from solid to liquid
)

# 2. Place: a domain and the unknown on it
particle = Domain.particle("negative particle", "r_n")
mixing = LatticeGas(beta=1.5)
y = occupancy("y", mixing, particle)  # bounded by the domain of the mixing function

# 3. Close: thermodynamics, transport and kinetics give expressions
T, c_max = 298.15, 3e4
diffusion = LatticeDiffusion(mixing, c_max, D0=1e-14)
U = intercalation.equilibrium_potential(
    delta_g=-5.0, f={"solid": mixing.f(pybamm.surf(y)), "liquid": 0.0}, T=T
)
eta = intercalation.overpotential({"solid": 0.15, "liquid": 0.0}, U)
j = butler_volmer(2.0, eta, T)  # anodic-positive [A.m-2]

# 4. Balance: generated; the exchange becomes the surface condition
conservation = Conservation()
balance = conservation.add(
    Balance(
        solid,
        particle,
        y,
        diffusion.gradient_coefficient(y),
        site_concentration=c_max,
        exchanges=[Exchange(intercalation.outward_flux(solid, j))],
    )
)

# 5. Assemble a PyBaMM model
model = pybamm.BaseModel()
model.rhs = conservation.rhs
model.boundary_conditions = conservation.boundary_conditions
model.initial_conditions = {y: pybamm.Scalar(0.8)}
model.events = bound_events("y", y, mixing)
model.variables = {"y": y, "Mean y": balance.density / c_max, "j [A.m-2]": j}

# From here on it is ordinary PyBaMM
geometry = pybamm.Geometry(particle.geometry(0, 5e-6))
mesh = pybamm.Mesh(
    geometry,
    {particle.name: pybamm.Uniform1DSubMesh},
    {particle.spatial_variable: 20},
)
pybamm.Discretisation(mesh, {particle.name: pybamm.FiniteVolume()}).process_model(model)
solution = pybamm.IDAKLUSolver().solve(model, [0, 3600])
```

Over the hour the mean filling goes from 0.8 to 0.38, and the current density
from 9.1 A/m² to 0.008 A/m²: the reaction comes to rest.

## Example 2: the ready-made cells

```python
import pybamm
import pybamm_net
from pybamm_net.assembly import FullCell

values = pybamm.ParameterValues(pybamm_net.parameter_sets["Chen2020_NET"]())
experiment = pybamm.Experiment(["Discharge at 1C for 10 minutes", "Rest for 5 minutes"])
solution = pybamm.Simulation(
    FullCell(properties="measured"), parameter_values=values, experiment=experiment
).solve()
```

`FullCell` does steps 1 to 5 internally, with the same pieces. Its options:

- `properties`: "specific" or "measured", for the whole cell or per component
  ("negative", "positive", "electrolyte").
- `mixing`: mixing functions per component.
- `electrolyte_efficiency`, `solid_efficiency`: effective-property rules per
  region.
- `kinetics`: "arcsinh" (the current density is an algebraic unknown) or
  "explicit".
- `sei`: a growing SEI on the negative particles. `FullCellWithSEI` is the
  same with measured properties by default.

Parameter sets: `LGM50_NET` (specific properties, the default of `FullCell`),
`Chen2020_NET` (measured), `Chen2020_NET_SEI` (the default of
`FullCellWithSEI`).

## The pieces, by layer

**geometry**

- `Domain(name, coordinate)`, `Domain.particle(..., parent=)`,
  `Domain.union(...)`.
- `domain.variable(name)`, `domain.piecewise(...)`,
  `domain.geometry(lower, upper)`, `domain.spatial_variable`.
- `Shell`: a growing layer on a particle, on a fixed coordinate.
- `sphere_specific_area(volume_fraction, radius)`.

**species**

- `Species(name, charge)`.
- `Phase(name, species, mobile, neutralised_by, scale, charge_scale)`: one
  occupancy per phase, that of its mobile species.
- `Balance(phase, domain, occupancy, gradient_coefficient, site_concentration,
  volume_fraction, exchanges, boundary_fluxes, source, drift, ...)`: gives
  `rhs`, `boundary_conditions`, `flux`, `density`, `amount`.
- `ChargeBalance(phase, domain, potential, conductivity, exchanges,
  boundary_currents, boundary_potentials, drift, ...)`: gives `algebraic`,
  `boundary_conditions`, `current`.
- `Exchange(outward_flux, specific_area, side)`.
- `Deposit`: the immobile species a growing layer is made of.
- `Conservation`: collects them; gives `rhs`, `algebraic`,
  `boundary_conditions` and `total(*phases)`, the lithium inventory.
- Ready declarations in `species.sei2`: `ACTIVE_MATERIAL`, `ELECTROLYTE`,
  `SEI`.

**constitutive**

- Mixing functions, each with `f(y)` and `Gamma(y)`: `LatticeGas`,
  `SolvationMixture`, `RedlichKister`, and `from_ocp(U, T)` for a measured
  open-circuit potential.
- Transport closures: `LatticeDiffusion`, `MeasuredDiffusion` (particles);
  `TwoCarrierTransport`, `MeasuredTwoCarrierTransport` (electrolyte and SEI),
  with `gradient_coefficient`, `conductivity`, `current`, `drift`,
  `diffusion_current`.
- Effective-property rules: `bruggeman`, `tortuosity_factor`, `tensor`.
- Unknowns and events: `occupancy`, `bound_events`, `closure_event`.

**reactions**

- `Reaction(name, stoichiometry, current)` or `Reaction.from_sides(...)`, with
  `equilibrium_potential`, `overpotential`, `potential_across`,
  `outward_flux`, `outward_current`, `rate`, `production`.
- `log_activities(phase, mixing, y)`, `gibbs_energy_from_ocp`.
- Kinetics: `butler_volmer`, `overpotential` (the arcsinh form),
  `cathodic_gate`.
- Ready reactions in `reactions.sei2`: `INTERCALATION` and the four of the
  SEI.

**assembly**

- `FullCell`, `FullCellWithSEI`, `GrowthLimitedSEI` (reduced model B).

## Places where the API is awkward

Observations from using it, as candidates for change.

1. **Phases are linked to their physics by name strings.**
   `equilibrium_potential` and `overpotential` take dicts keyed by
   `phase.name`. A phase does not carry its mixing function, its unknown or
   its potential, so every call site rebuilds those dicts.
2. **`Balance` takes a raw coefficient, not a closure.** You call
   `closure.gradient_coefficient(y)` yourself, and for the electrolyte also
   pass `drift=closure.drift(i_e)` separately. Nothing checks that the
   coefficient, the drift and the charge balance come from the same closure.
3. **Step 5 is all manual.** Initial conditions, events on surface values,
   output variables and the mesh are written by hand each time; `Conservation`
   only gives `rhs`, `algebraic` and `boundary_conditions`.
4. **`FullCell` is one 1000-line class with options,** not a composition of
   electrode objects. Adding the SEI meant a second electrode method that
   repeats much of the first.
5. **Parameters are looked up by name inside the assembly.** The pieces take
   numbers or symbols, which is flexible, but the mapping from parameter names
   to closures lives only in `FullCell`.

## What PR #1 adds

Not on this branch; see https://github.com/mmsg-warwick/pybamm-net/pull/1.

- `PotentialBalance`: a `Balance` whose flux follows the gradient of a
  potential that is an algebraic unknown.
- `GradientEnergy`, `LatticeMobility`, `flat_boundary_value`,
  `MixingFunction.g`, `LatticeGas.spinodal` and `binodal`.
- `log_activities(..., chemical_potential=)`.
- `FullCell(phase_separating="positive")` and the parameter set
  `LFP_like_NET`.

## Longer examples

- `examples/02-building-a-model.ipynb`: a generated balance, step by step.
- `examples/07-building-the-dfn.ipynb`: the DFN-equivalent cell built by hand,
  about 150 lines.
- `examples/08-a-layer-on-a-particle.ipynb`: `Shell`, a layer that grows.
