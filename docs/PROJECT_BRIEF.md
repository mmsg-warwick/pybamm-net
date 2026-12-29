# Project brief: composable thermodynamic DFN library on PyBaMM (SEI-ready)

Dec 9, 2026 · @Someone

## Purpose

Build a standalone Python library on PyBaMM in which battery models are assembled from declared species, phases and reactions. Conservation laws are generated automatically, and transport and kinetics come from a constitutive layer whose parameters are physically specific (diffusivity, mobility, transference number, exchange current). Phase 1 implements the homogenised non-equilibrium-thermodynamics DFN of SEI 2 (Manmi et al.) as a full cell **without** the SEI. Every structure the SEI model needs, including the moving-boundary shell, must already have a place in the design, so that adding the SEI is an extension and not a refactor.

The long-run aim is for non-equilibrium-thermodynamics (NET) models to replace the DFN family, with this library as the place they are built.

## Route (decided Dec 26, 2026; replaces the route of Dec 10, 2026)

There are two codes, and they are now independent.

- **The paper code**, `full_system_sei` (in `docs/refs/full_system_sei`), is a working, monolithic PyBaMM model of the full system with the growing SEI, with its tests and the scripts for the paper's figures. It is the source of truth for the paper *A Homogenised Model for SEI Growth in Porous Electrodes: the Full System for Spherical Particles, its Parameters, and its Implementation in PyBaMM* and is developed in its own repository. The paper keeps its own code, including the reduced model B.
- **This library** was built against it up to the tag `v0.1.0`, which reproduces the three figures of the paper (tolerances under step 12) and is the record of that. Since step 14f the paper code is no longer the specification or the test reference of the library, and the library does not support the figures of the paper: the cell of the paper has measured transport properties, which the library does not take (step 14e, part 1), and model B is not a model of this library.
- **No swap.** The paper repository does not install the library (step 13 is cancelled).
- **What the library is checked against now:** conservation; PyBaMM's DFN, through the parameters of the DFN that is the same model (`dfn_parameter_values`); and solutions of `v0.1.0` stored in `tests/data/reference.npz`. `docs/refs` stays as reading material for equations, ideas and numerics.

The route of Dec 10, 2026, for the record: the library was to be built against `full_system_sei` as its specification, and when it reproduced the paper's three figures the paper repository was to become a thin wrapper over a pinned version of the library. The steps below up to 14e were made on that route, and are left as written.

## Source material and audit findings

**Specs.** SEI 2 (Manmi, Pohl, Landstorfer, Brosa Planella) is the primary spec: closed system (G1)–(G11), 14 unknowns and 14 equations per point, with Tables 1–2 and Eq. 26 for species production. SEI 1 (Pohl et al.) is secondary: a 1D planar OCV model that motivates the generalised mixing functions.

**Repos audited (read only, nothing run).**

- `full_system_sei` (added Dec 10, 2026): the paper code, and now the primary reference. One model class, `HomogenisedSEIDFN`, on `pybamm.lithium_ion.BaseModel`, so that experiments work. The SEI shell is mapped to a fixed coordinate ξ = s/L in [0, 1] and written in conservative form; its potential drop is an exact quadrature, with one algebraic unknown u = ϕ_SEI|L − ϕ_e per macroscale point; formation is one-sided through a smooth gate; the porosity falls as the layer grows. It is parametrised with PyBaMM's measured property functions (Chen2020 open-circuit potentials, electrolyte conductivity and diffusivity with Γ_e inside them) and reference Gibbs energies, under its own parameter names. Its sign convention is anodic-positive and its electrolyte potential electrostatic, as here.
- `mmsg-warwick/parametrisation-NET`, branch `kawa_clean`: monolithic full-cell NET model (`noSEI_fullCell_NMC.py`) plus a fitted LG M50 parameter set and a PSO fitting notebook. Keep its parameter names (`delta_g_A`, `y_n0`, `lambda_e`, `kappa`, `t_plus`, `D_e`, ...) so fitted sets stay usable. Its sign convention is reduction-positive.
- `mmsg-warwick/fixed_sei`: homogenised DFN-like model with a fixed SEI layer. Useful precedents: a second micro domain for the SEI shell with custom geometry, submesh and spatial method; the arcsinh "eta-space" algebraic form for the interface potential; the `EntryPoint` packaging. Its sign convention is anodic-positive, the opposite of the NET repo and the same as SEI 2.
- `thermodynamic-dfn`: essentially empty, ignored.

**Findings to carry forward.**

1. Thermodynamic functions (mixing function, activity, thermodynamic factor) are duplicated across files in both repos. They belong in one place, the constitutive layer.
2. **Suspected bug in `fixed_sei`:** `Gamma_e` returns `1 + 2*kappa/max(1-2y, 1e-6)`, whereas SEI 2 Eq. 14 gives Γ\_e = 1 + 2κy/(1−2y); the factor y is missing. Verify against the paper before reusing anything.
3. Numerics are fragile in both: clipping y to \[0.01, 0.99\], flooring Γ and the y(1−y) block, and boundary conditions that divide by surface diffusivity. Replace with a consistent strategy (see numerics section).
4. Initial conditions are derived by hand. They should instead come from walking the equilibrium chain.
5. The electrolyte potential in SEI 2 is the electrostatic one, while stock PyBaMM DFN uses the Newman/Li-reference convention. Validation against PyBaMM's DFN needs an explicit translation.
6. **Bug in the NET repo:** the entropy term of `Gamma_electrode` has the wrong sign, +(ω−1)²/(ωD) where y·df/dy gives −(1−ω)²/(ωD). Its open-circuit fits use f only and are unaffected, but the particle diffusivities were fitted with that Γ. With the correct Γ the fitted Γ stays positive over the whole stoichiometry range.
7. PyBaMM's simplifications break symbolic differentiation with respect to an expression such as c/c_max, silently dropping terms. Wrap the expression in `pybamm.NotConstant` first, as `from_ocp` does.
8. No PyBaMM time integrator enforces variable bounds; see the numerics decision under open questions.
9. **Slip in SEI 1 and SEI 2** (found Dec 28, 2026, in step 15c; confirmed by the author). The particle flux is printed as J = −n D\_A y f′ ∇y with D\_A = D⁰ y(1−y) (SEI 1), and N = −c\_max D\_s Γ ∇y with D\_s = D⁰ y(1−y) and Γ = y f′ (SEI 2, Eq. 8a). Both are −c\_max D⁰ y²(1−y) ∇μ: the factor y(1−y) is that of the mobility in front of ∇μ, written in front of Γ∇y, where one y is already in Γ. The standard law is −c\_max D⁰ y(1−y) ∇μ = −c\_max D⁰ (1−y) Γ ∇y: Landstorfer (2020, J. Electrochem. Soc. 167, 013518), Eqs. 34, 36 and 114, in the notation of the papers; Ferguson and Bazant (2012), Eqs. 11 and 12; Cordoba, Chandesris and Plapp (2024), Eqs. 6 to 10. D⁰ is then the diffusivity of one lithium on an empty lattice, and an ideal lattice obeys Fick's law. All three reference codes have the printed form. The library has the standard law since step 15c.

## Goals and non-goals

**Goals**

- A declarative model-building layer: declare species per domain and phase; mass conservation is generated, not hand-written.
- A constitutive layer that turns specific parameters (D, σ, t₊, κ, exchange current, tortuosity rules) into the fluxes and rates the balance laws need, and checks they are thermodynamically consistent.
- Phase 1: the SEI 2 homogenised model, SEI-free, full cell, running in PyBaMM and reproducing a standard DFN in the dilute limit.
- Leave every hook for the SEI shell open.

**Non-goals for phase 1**

- No SEI growth, no moving boundary, no parametrisation or fitting workflow (only compatibility with it).
- No thermal, degradation or mechanics physics.
- No decision yet on final home (standalone package vs. PyBaMM model zoo).

## Design principles

1. **Start from scratch, mine the old code.** The refactor needed is larger than a port; reuse ideas and numerics tricks, not files.
2. **Species and phases are data.** A species lives in a phase and a domain; the generic balance ∂ₜ(ε c) + ∇·N = source is built from that declaration.
3. **One transport-scale attribute per phase, plus a homogenisation rule.** Do not write separate micro and macro models. Balances of the first kind (microscale-scaled flux) stay microscale and give boundary conditions; balances of the second kind (macroscale-scaled flux) upscale to sources a·j and effective tensors.
4. **Constitutive layer in between.** Fluxes are N = −M∇μ̄ underneath, but users supply D, σ, t₊, λ, κ; the layer derives mobilities and enforces the SEI 2 constraint (Eq. 10).
5. **Tortuosity is general.** Effective tensors enter only through the constitutive layer, as a pluggable rule; the same tensor serves D, σ and S of the electrolyte while the solid conductivity is handled separately.
6. **Dimensional equations, dimensionless groups as diagnostics** (Pe, St, Da).
7. **Thermodynamics defined once.** Mixing functions f\_k and factors Γ\_k live in a single registry; `from_ocp` can build one from an OCP curve.
8. **Numerics are explicit.** Singular limits (y→0,1; 1−2yₑ→0) are handled by a documented strategy, not by silent clipping.

## Architecture: layers and their responsibilities

1. **Geometry and scale.** Domains (electrodes, separator, particle, later SEI shell), their meshes, and the transport scale of each phase. Includes the secondary micro domain machinery (custom geometry, submesh, spatial method) proven in `fixed_sei`.
2. **Species and phases.** Declarations: species, occupancy variables y\_k, electroneutral reductions (SEI 2 Table 1), phase membership. Generates generic conservation equations and stores them per domain.
3. **Constitutive layer.**
   - Thermodynamics: mixing functions, activities, Γ factors, `from_ocp`.
   - Transport closures: D, σ, t₊, λ, κ to fluxes, with consistency checks.
   - Effective-property rules: tortuosity, porosity, solid conductivity.
   - Parameter derivation: dimensionless groups, derived constants.
4. **Reactions and interfaces.** Stoichiometry, Butler–Volmer rates with U\_r from the thermodynamics (Table 2), species production (Eq. 26), interface constraints, boundary conditions from first-kind balances. The SEI reactions (int, ion, form) plug in here.
5. **Assembly.** Electrode and separator submodels, cell boundary conditions, operating mode (current, voltage, power), PyBaMM `BaseModel` subclass, entry points for `models` and `parameter_sets`.

Dependency runs strictly downward: assembly knows reactions, reactions know constitutive and species, nothing below knows the model above.

**Since step 14f** the fifth layer is the new API, and the four below it are internals that no user imports: `definition` and `representation` (the formulation, without PyBaMM), `builder` (the PyBaMM model, from a definition and a representation), and `prebuilt` (cells and their parameters, written with the API a user has). They sit on what is left of layers 1 to 4: `geometry`, `species` (the balances and their homogenisation), `constitutive` (mixing functions, transport closures, effective rules) and `reactions` (kinetics). The order, enforced by a test: definition, geometry, species, constitutive, reactions, parameters, builder, prebuilt.

## API design (decided Dec 16, 2026)

This section is the target of the redesign of the user-facing API. It is not implemented yet: the code is as described in the steps below and in `docs/API_SUMMARY.md`. Where it disagrees with the design principles or the architecture above, this section wins; the points it replaces are listed at its end. All class and argument names here are provisional.

**Philosophy.** What is not arguable (conservation) is built in. What is arguable (constitutive laws, approximations) is specified. Everything is built consistently from there.

**Users.** Two kinds. Basic users take a prebuilt model with a parameter set and run simulations. Advanced users build models from the blocks below; the blocks must be general enough for other chemistries (solid electrolytes, gas generation, lithium-sulfur, sodium-ion). No backwards compatibility is owed to the current API.

**Formulation and backend** (clarified Dec 19, 2026). This package is for PyBaMM and may assume it. What must not depend on PyBaMM is the formulation of a model: the declarations of its regions, species, phases, reactions and laws (`pybamm_net.definition`), and the representations of its geometry (`pybamm_net.representation`). They are data, and a test checks that they import nothing but the standard library and each other. Another backend would be another package, or a major refactoring, that takes them as they are.

So a user makes one object. `net.Model(phases=, reactions=, constitutive=, representation=)` is a PyBaMM model, with its equations derived when it is made. There is no separate build step: one was written in step 14c (`model.build(representation)`) and removed after review. The formulation is still an object of its own, `model.definition`, a `net.Definition`, which can also be made directly to look at a formulation without a representation or to use it for several (`net.Model.from_definition`).

**Definition and representation.** A definition is independent of the scale at which the geometry is resolved, so that the same definition could later be solved on a resolved 3D geometry. Nothing in the definition mentions scales or volume fractions. Everything that belongs to the homogenised picture is in the representation, of which only one is implemented: the 1D stack of porous layers with spherical particles. See "Geometry and scales" below for how this is to be laid out (decided Dec 26, 2026): the geometry is the layers and the phases mixed in them, and the scale separation is a statement of its own.

**The six steps** (as first decided; their order and the first of them change with "Geometry and scales" below).

1. **Regions.** The places that exist (negative particles, positive particles, pores, a layer), with no shape, size or scale.
2. **Species and phases.** A phase is the set of species that share a region. Every species is declared, including immobile ones such as the host lattice and the SEI product, with its charge. Declaring a species gives it a balance, ∂n/∂t + ∇·N = r; nothing else is assumed at this step.
3. **Couplings.** Reactions, written as equations (see below).
4. **Constitutive.** Laws per phase, kinetics per reaction.
5. **Representation.** How the regions are realised, and what sits on what.
6. **The model**, made from all of the above: a PyBaMM model. Parameter values are passed afterwards, at the simulation, as in PyBaMM, so that one model runs with any parameter set.

**What is derived, and never written by the user.**

- The balance of each species; its flux comes from the laws of its phase and its source from the reactions.
- The charge balance of a phase: under electroneutrality it is the charge-weighted sum of its species balances.
- The interface of a reaction, from the phases in it. The user states only what the representation cannot deduce, such as which particles a layer sits on.
- Whether an exchange is a boundary condition or a volumetric source, from the representation.
- The growth of a layer, from the balance of its immobile species and incompressibility.
- Initial conditions, events on the domains of the mixing functions, output variables, and the names of parameters.

There is no `Conservation` object, no `add` method and no `Balance` or `ChargeBalance` written by the user.

**Balances per species, laws per phase.** The chemical potential of a species is a derivative of the free energy of its mixture, the Onsager matrix couples the fluxes of the species of a phase, and the constraints relate species of a phase. So a species carries a balance only, a phase carries the free energy and the transport, and a reaction carries the kinetics.

**Slots.** The laws are given by slot, as keywords, so that the call itself shows what a phase or a reaction needs: `PhaseLaws(mixing=, mechanics=, charge=, transport=)` and `ReactionLaws(kinetics=, volume=)`.

| Of | Slot | What it says | Laws |
| --- | --- | --- | --- |
| phase | mixing | the free energy of mixing: the part of the free energy that depends on composition | `LatticeGas`, `SolvationMixture`, `RedlichKister` |
| phase | mechanics | how the phase answers to pressure | `Incompressible` |
| phase | charge | how its charges are arranged | `Electroneutral` |
| phase | transport | the fluxes of its species | `LatticeDiffusion`, `Conduction`, `TwoCarrierTransport`, `Immobile` |
| reaction | kinetics | its rate, given its driving force | `ButlerVolmer`, `Equilibrium`, `OneWay` |
| reaction | volume | what it does to the volume of the phases it is between | `VolumeConserving` |

- Two rules say what a user must give, whatever the model: **every slot is filled once, and every species of a phase is accounted for by its transport laws**, each once. A species has a flux, or is the fluid `medium` that carriers move through (the solvent), or is stated to be `Immobile` (a lattice, the product of a layer). So the number of laws is not a matter of judgement.
- A model is checked to be complete when it is made, and **the error lists everything that is missing at once**, so that a specification can be started empty and filled in from it.
- There is one way to give the laws. A list of laws without keywords was tried in step 14b and dropped: it did not show what was needed.
- Incompressibility and electroneutrality are arguable, so they are stated, per phase. Only these two choices are implemented; any other raises an error at build.
- `Defaults(mechanics=, charge=, kinetics=, volume=)` is shorthand: a default fills a slot only where it is left out, and a stated law is never replaced. A slot that neither fills is an error. Only slots whose laws name no species can have a default. Internally there is one form, per phase and per reaction, and a model prints its laws as resolved, with the defaults marked.
- **Laws name the species they are about**, since a phase has no single "mobile" species: `LatticeGas(Li, lattice)` (guest and host), `SolvationMixture(solvent, Li_ion, anion)`, `LatticeDiffusion(Li)`, `Conduction(e)`, `TwoCarrierTransport(Li_ion, anion, medium=solvent)`.
- A law may require another: the solvation mixture is written for a neutral, incompressible mixture, and says so.
- `OneWay(law, "forward" | "backward")` refers to the equation as written.
- **`VolumeConserving`** states an assumption of the models: a reaction between two regions moves volume from one to the other and makes none, so the layer grows by what the pores lose and nothing flows. It is exact when what the reaction makes has the density of what it uses (a reaction conserves mass, so equal volume and equal density are the same statement). Otherwise the difference would push the fluid, and the law neglects that flow. This is what SEI 2 does: the layer takes its volume from the electrolyte (Eq. 68), and the barycentric velocity of the electrolyte, of the order of the formation current, is neglected because it "only moves lithium from place to place" (Section 2.3). A reaction that did not conserve volume would need a law for the flow, which does not exist; the build refuses it until one does.
- **Which species carry volume** (decided Dec 23, 2026) is said by the mixing law, `Mixing.carries_volume`: the volume of a phase is the sum of what those species take up, each with its molar volume, and the others take up none. A lattice carries the volume and what sits on its sites does not (`LatticeGas`, `RedlichKister`, `OpenCircuitPotential`: the host); in a mixture every species does (`SolvationMixture`). So a layer grows when a reaction makes its lattice, by the molar volume of what is made (SEI 2, Eq. 24), and not when its sites are filled; and by `VolumeConserving` the pores lose what it gains (Eq. 68). This is the narrow rule in its physics: only the product of the SEI has a molar volume, and no particle changes size. The bookkeeping is general, so that mixed phases (a layer of SEI and plated lithium, gas in the electrolyte) are additions and not a redesign: growth is a sum over the species that carry volume, the build keeps a volume fraction for every phase of a layer, and the molar volume is a parameter per species, "Molar volume of SEI product in SEI [m3.mol-1]". Not prepared, because it is not cheap: molar volumes for every species, flow and pressure (gas needs a momentum balance and a compressible phase; the slots `volume` and `mechanics` are where they go), and the geometry of a mixed deposit, which is a matter of representation. The site concentration of a lattice is a parameter of its own, not the inverse of the molar volume of its host: in the SEI of the paper there is one site for some twenty units of product.

**Counting unknowns.** The unknowns of a phase are its species minus its constraints, and each constraint brings its multiplier: electroneutrality the potential, incompressibility the pressure (not solved for at present). The build is written around this count, not around one mobile species per phase, so that an assumption can later be relaxed by adding an implementation. The compositions left are those that the free energy of mixing is a function of, and a model whose count disagrees with its mixing law is refused. What the constraints fix is physics, given by the laws, and a model prints it: incompressibility fixes the species that fills the rest (the lattice, the solvent, the product), and electroneutrality the charged species then left (the electrons, the anion).

**The variable that is solved for** is a different matter: solving for the cation, the anion or the free solvent gives the same model, but not the same behaviour of the solver. It is numerics, so it is not in the definition: it is an option of the build, `net.Model(..., solve_for={electrolyte: solvent})`, whose default is the variable each mixing law is written in (the ones of the models that reproduce the paper). The argument is reserved; other choices are implemented when a model needs them. This is the change of variables that the numerics decision under "Open questions" leaves room for.

| Phase | Electroneutrality gives | Incompressibility gives | Unknowns left |
| --- | --- | --- | --- |
| active material | electrons match the lattice | lattice fills the sites | y of Li, potential |
| electrolyte | anion matches Li⁺ | solvent fills the rest | y of Li⁺, potential |
| SEI | electrons match Li⁺ | product fills the layer | y of Li⁺, potential, thickness |

**Reactions.** A reaction is an equation over species in phases, with `>>` between its sides and `*` for stoichiometric coefficients.

- `>>` only sets which direction counts as positive. Whether a reaction runs both ways is a kinetic choice (step 4), not part of the reaction.
- A reaction may be written in either direction and gives the same model. The convention is the anodic direction, so that a positive rate is a positive current, but it is not enforced.
- **Parameters are tied to the direction as written**, and this must be documented wherever a user meets it. Turning an equation round changes the sign of the rate, of the reaction's Gibbs energy and of its driving force, and swaps what is "forward" in its kinetics (the transfer coefficients of Butler-Volmer, the direction of a one-way law); an exchange-current density is unchanged. So the build must show, next to the parameters of a reaction, the equation they are for, and a parameter set must state it too.
- From the equation the build derives the source in each species balance, the current through the interface, the driving force (the sum of coefficient times chemical potential) and the interface.
- Conservation of charge by the equation is checked when it is declared.

**What the representation holds.** The shapes (layers of the stack, spherical particles, shells), the effective-property rule, specific areas and volume fractions, and the fixed coordinate of a growing layer. Parameters therefore come in two groups, both with generated names: physical ones, from the phases and their laws, and geometric ones, from the representation. A name that PyBaMM already has for the same quantity is kept; otherwise the names follow non-equilibrium thermodynamics.

**Geometry and scales** (decided Dec 26, 2026, after a review of the API as a user writes it; implemented in step 14h). This replaces the regions, the contacts of step 14g and `PorousStack`.

*Three kinds of data.* The test is which backend needs what: a fully resolved model in three dimensions, a multiscale model in three dimensions, and the multiscale model in one dimension that is built today.

| Level | Says | Used by |
| --- | --- | --- |
| Definition | species, phases, reactions, laws | every backend |
| Geometry | the layers, the phases mixed in each, and which of them meet | every backend |
| Scale separation | how each phase is resolved: its idealised microstructure, and the scale on which each of its species moves | multiscale backends, in one dimension and in three alike |

*Geometry.*

- The macroscale is the layers of the cell, `net.Stack(*layers)`.
- A layer is a `BulkLayer(name, phase)`, filled by one phase (a lithium foil, a solid-electrolyte separator), or a `PorousLayer(name, phases)`, a mixture of phases that each fill a fraction of it and meet on an interface.
- **A porous layer is symmetric.** It has no "pores" and no "particles": both materials of an electrode run through the layer, the electrolyte carrying the ions across it and the active material the electrons. Nothing in the geometry says which is solid; that is a matter of the laws of a phase. The phases listed need not fill the layer, and the rest is inert (binder, the polymer of a separator).
- **A phase has no region.** `net.Phase(name, species)`; it is where the geometry puts it, and `Region` goes. The same phase in adjacent layers is one connected body.
- **Interfaces are laid out, not hidden.** Two phases in a porous layer meet on one interface, which needs no statement. With three or more, the pairs that meet are stated, `interfaces=[(graphite, sei), (sei, electrolyte)]`; a cracked layer is one more pair. A bulk layer meets every phase of the layer next to it. `geometry.interfaces` lists them all, and a model prints them with the reactions on each, and an interface without a reaction is shown too. A reaction between phases that have no interface is refused when the definition is made. The words "inner" and "outer" do not appear in the definition: a face of a phase is known by what is on its other side.

*Scale separation.*

- That lithium moves within a particle and not from particle to particle, and that electrons are conducted through the layer with a potential that is uniform within a particle, are not properties of the geometry or laws of the phase: they are the asymptotic regime in which the scales separate. A fully resolved model needs no such statement, and a multiscale model in three dimensions needs the same one as the model in one. So it is a piece of data of its own, given to the representation.
- **Nothing about scales is assumed** (decided: it is specified). Each phase has one entry, which gives its idealised microstructure and the scale of each of its species: `net.Spheres(micro=[Li], macro=[e])`, `net.Shells(micro=[Li_ion, e])`, `net.EffectiveMedium(macro=[Li_ion, anion])`. A species with a transport law and no scale is an error; an immobile species has none; a species on both scales is resolved on both, which is not built yet.
- "Particles" are therefore not part of a layer: they are how a multiscale model resolves the inside of one of its phases. Other shapes and a distribution of sizes are changes to these entries, with the definition and the geometry untouched.
- **Reduced models are out of scope for now** (decided Dec 28, 2026). The library builds DFN-type models, which are fast enough. SPMe and SPM are not a choice of entries here, and they are two different things: SPMe is an averaged DFN, and SPM is a further simplification with assumptions on the physics. Averaging also changes the topology of the system, so it is more than a statement of scales. It is to be thought through afresh when it is taken up, and not by adding a "uniform" scale to these entries.
- `net.Multiscale(resolution, macroscale="1D", effective=net.Bruggeman())` is the representation: the entries, the dimension in which the macroscale is resolved, and the rule for effective properties.

*The six steps*, as they now read: 1. species and phases; 2. geometry; 3. reactions; 4. constitutive laws; 5. scale separation and representation; 6. the model, then parameters. Phases come before the geometry, since the layers are made of them. `net.Model` takes no `phases=`: they are those of the geometry.

**Target script: the cell.**

```python
import pybamm
import pybamm_net as net

# 1. Species and phases: what there is
lattice, Li, e = (
    net.Species("lattice", charge=1),
    net.Species("Li"),
    net.Species("e-", charge=-1),
)
solvent, Li_ion, anion = (
    net.Species("solvent"),
    net.Species("Li+", charge=1),
    net.Species("anion", charge=-1),
)

graphite = net.Phase("graphite", [lattice, Li, e])
nmc = net.Phase("NMC", [lattice, Li, e])
electrolyte = net.Phase("electrolyte", [solvent, Li_ion, anion])

# 2. Geometry: the layers, and the phases mixed in each. Two phases in a layer
#    meet on one interface.
geometry = net.Stack(
    net.PorousLayer("negative electrode", [graphite, electrolyte]),
    net.PorousLayer("separator", [electrolyte]),
    net.PorousLayer("positive electrode", [nmc, electrolyte]),
)

# 3. Couplings, in the anodic direction
intercalation_n = net.Reaction(
    "negative intercalation", graphite[Li] >> electrolyte[Li_ion] + graphite[e]
)
intercalation_p = net.Reaction(
    "positive intercalation", nmc[Li] >> electrolyte[Li_ion] + nmc[e]
)

# 4. Constitutive
laws = net.Constitutive(
    {
        graphite: net.PhaseLaws(
            mixing=net.RedlichKister(Li, lattice, terms=13),
            transport=[
                net.LatticeDiffusion(Li),
                net.Conduction(e),
                net.Immobile(lattice),
            ],
        ),
        nmc: net.PhaseLaws(
            mixing=net.RedlichKister(Li, lattice, terms=9),
            transport=[
                net.LatticeDiffusion(Li),
                net.Conduction(e),
                net.Immobile(lattice),
            ],
        ),
        electrolyte: net.PhaseLaws(
            mixing=net.SolvationMixture(solvent, Li_ion, anion),
            transport=net.TwoCarrierTransport(Li_ion, anion, medium=solvent),
        ),
    },
    defaults=net.Defaults(
        mechanics=net.Incompressible(),
        charge=net.Electroneutral(),
        kinetics=net.ButlerVolmer(),
        volume=net.VolumeConserving(),
    ),
)

# 5. Scale separation: how each phase is resolved, and where its species move
representation = net.Multiscale(
    {
        graphite: net.Spheres(micro=[Li], macro=[e]),
        nmc: net.Spheres(micro=[Li], macro=[e]),
        electrolyte: net.EffectiveMedium(macro=[Li_ion, anion]),
    },
    macroscale="1D",
    effective=net.Bruggeman(),
)

# 6. The model, then PyBaMM
model = net.Model(
    geometry=geometry,
    reactions=[intercalation_n, intercalation_p],
    constitutive=laws,
    representation=representation,
    terminals=(graphite[e], nmc[e]),
)
values = pybamm.ParameterValues(net.parameter_sets["LGM50_NET"]())
experiment = pybamm.Experiment(
    ["Discharge at C/2 for 20 minutes", "Rest for 10 minutes"]
)
simulation = pybamm.Simulation(model, parameter_values=values, experiment=experiment)
```

**Target script: adding the SEI.** The test of the design is that the layer is an addition to the script above: a phase, its place in the negative electrode with the interfaces it has, four reactions, their laws, and one entry in the scale separation.

```python
product = net.Species("SEI product")
sei = net.Phase("SEI", [product, Li_ion, e])

# Three phases in the negative electrode, so the pairs that meet are stated:
# the SEI is between the graphite and the electrolyte
negative = net.PorousLayer(
    "negative electrode",
    [graphite, sei, electrolyte],
    interfaces=[(graphite, sei), (sei, electrolyte)],
)

# These four replace negative intercalation. Formation runs one way only, and
# is written the way it runs.
inner_intercalation = net.Reaction(
    "SEI intercalation", graphite[Li] >> sei[Li_ion] + graphite[e]
)
electron_transfer = net.Reaction("electron transfer", sei[e] >> graphite[e])
ion_transfer = net.Reaction("ion transfer", sei[Li_ion] >> electrolyte[Li_ion])
formation = net.Reaction(
    "formation", electrolyte[Li_ion] + electrolyte[solvent] + sei[e] >> sei[product]
)

# Laws for the new phase and reactions, added to those of the cell
#     sei: net.PhaseLaws(
#         mixing=net.LatticeGas(Li_ion, product),
#         transport=[net.TwoCarrierTransport(Li_ion, e), net.Immobile(product)],
#     ),
#     electron_transfer: net.ReactionLaws(kinetics=net.Equilibrium()),
#     formation: net.ReactionLaws(kinetics=net.ForwardOnly(net.ButlerVolmer())),

# One more entry in the scale separation: a shell on the spheres it meets,
# across which its two carriers move
#     sei: net.Shells(micro=[Li_ion, e]),
```

What a model would print for its interfaces:

```
Interfaces
  graphite | SEI           in the negative electrode
      SEI intercalation, electron transfer
  SEI | electrolyte        in the negative electrode
      ion transfer, formation
  NMC | electrolyte        in the positive electrode
      positive intercalation
```

**Settled when it was implemented** (step 14h, Dec 26, 2026).

- **`net.EffectiveMedium`** is the name of the entry of a phase that is not resolved on the microscale (decided; `Homogenised` and `Continuous` were rejected).
- **Shells do not say which phase they are on** (decided): it is read from the interfaces. Shells meet one phase of spheres, which they are on, and the effective medium on their other face.
- **A bulk layer is declared and not built** (decided). `net.BulkLayer` is in the geometry with its rule, that it meets every phase of the layer next to it (its face is a plane, which cuts through all of them), and `net.Multiscale` refuses it by name until a model needs it.
- **A porous layer takes any number of phases** (decided). With more than two the interfaces are stated. Each interface has its own area.
- **Blends are a later step** (decided). Two phases of spheres in one layer are covered by the design (two `Spheres` entries, an interface between the two with an electron transfer at equilibrium, a phase of shells on each) and refused by the build for now.
- **`SingleParticle` is removed** (decided Dec 28, 2026). It was one particle held at a given potential in a reservoir, the first model built from a definition (step 14c), and not an SPM. It stated no scales and ran no experiments, and with reduced models out of scope it had no role. `net.Multiscale` is the one representation. Its notebook is removed and the notebooks are renumbered 01 to 06; the tests that only it had (the model as a PyBaMM model, the description of the parameters of a reaction, `Model.from_definition`) are now made on the cell.
- **Names of the geometric parameters** (confirmed Dec 28, 2026). The radius is named after the phase that is in spheres, "Graphite particle radius [m]" (it was PyBaMM's "Negative particle radius [m]", made from the name of a region). The parameters of a layer keep PyBaMM's names: "Negative electrode thickness [m]", "Negative electrode porosity" (the volume fraction of the effective medium) and "Negative electrode active material volume fraction" (that of the spheres). The last two still speak of pores and active material, which the geometry no longer does. The domains are "graphite particle" and "graphite particle SEI", with coordinates `r_graphite_particle` and `xi_SEI`.
- `macroscale=` takes a string, and only "1D" is built.
- A reaction given as anything but a `Reaction` is refused, with a short message that names what was given (confirmed Dec 28, 2026).

**Prebuilt models** are thin classes, `net.FullCell()` and `net.FullCellWithSEI()` (decided Dec 26, 2026, for PyBaMM's convention; first written as functions): subclasses of `net.Model` whose only content is the data they pass to it, so there is one kind of model and a cell is changed through its data, not by overriding methods. Each is a model made with this API, with a default representation and parameter set (`model.default_parameter_values`). Done in step 14f.

**Open points.**

- The notation for terminals, `terminals=(graphite[e], nmc[e])`: kept for now (confirmed Dec 22, 2026, with terminals as part of the definition). It is enough for a stack, where the terminals sit at its two ends; a geometry in more dimensions will need to say where they are, and the notation is to be revisited then.
- A simpler way to assemble a cell from components (electrodes, separator, layers): postponed.
- Shortcuts for declaring species and for common sets of laws: later.
- **The extent of a region** is derived since step 14e, by the build: the thickness of a shell is an unknown, with the rate that the reactions on its outer face and the molar volumes give it (see "Which species carry volume"). A printed definition still lists only the composition and the potential among the unknowns of the SEI, because the thickness belongs to a region and a definition does not know its shape; whether the definition should say that a region changes size is open.
- **The charge of the lattice: checked** against SEI 2, Table 1 (Dec 19, 2026). The active material is "lattice, e⁻, intercalated Li" with the "lattice charge balanced by electrons", and the mobile species has z = 0. So lithium is neutral, and the lattice carries the charge that the electrons balance. The table gives no number for it: +1 per electron is the convention of the target scripts, and nothing numerical depends on it. The count needs a charged lattice: with a neutral one, electroneutrality would leave the electrons nothing to balance, and the specification refuses the phase. The same table calls the solid of the SEI a "product lattice", and Section 2.3 says that "both solid phases carry immobile lattices", which is what `Immobile(lattice)` and `Immobile(product)` state.
- Laws from measurements: settled in steps 14e and 14f. An open-circuit potential is a law of mixing, `MeasuredMixing`; there are no measured transport laws.
- Interfaces between a neutral and a non-neutral phase, and between phases with different mechanics: not designed.
- PR #1 (phase separation): ported to the new API in step 15.

**What this replaces above.**

- Design principle 3 (one transport-scale attribute per phase): scale is a matter of the representation, not of the phase.
- Architecture: the five layers remain as the internal organisation, but geometry splits into regions (definition) and representation, and the effective-property rules move from the constitutive layer to the representation.
- `Phase(mobile=, neutralised_by=, scale=, charge_scale=)`, `Balance`, `ChargeBalance`, `Exchange`, `Deposit` and `Conservation` as things a user writes.

## Conventions: signs, units, naming, dimensional form

- **Sign:** as in the SEI 2 paper: anodic-positive, normal pointing from active material to electrolyte. This matches PyBaMM and `fixed_sei`; the NET repo is reduction-positive, so its fitted parameters and fitting code need a sign wrapper at the boundary, not inside the model.
- **Potentials:** the electrolyte potential is the electrostatic one (SEI 2). Provide a documented translation to PyBaMM's Newman convention for validation.
- **Units:** SI, concentrations in mol m⁻³, energies in J mol⁻¹.
- **Naming:** keep NET parameter names where they exist (`delta_g_A`, `y_n0`, `c_max`, `kappa`, `t_plus`, `D_e`, `lambda_e`); new names follow the same style.
- **Form:** dimensional equations; dimensionless groups computed as diagnostics only.
- **Versions and licence:** PyBaMM 26.12 onwards; BSD-3. Repository `mmsg-warwick/pybamm-net`.

## Phase 1 scope

- **Model:** SEI 2 closed system (G1)–(G11) with the SEI removed: active material and electrolyte only, one intercalation reaction per electrode, lattice-gas solid (D\_s = D⁰ y(1−y)) and the electrolyte f\_e = ln y − κ ln(1−2y).
- **Cell:** full cell (negative electrode, separator, positive electrode). A reference or half cell is a subcase obtained by swapping an electrode for a boundary condition, not a separate model.
- **Tortuosity:** general. Any rule (Bruggeman, user function, tensor) enters through the constitutive layer; nothing in the assembly assumes a power law.
- **Solver:** IDAKLUSolver (CasadiSolver is deprecated in PyBaMM 26.12); DAE with algebraic potentials.
- **Experiments:** constant current, constant voltage and rest steps through `pybamm.Experiment` are a requirement, not an extra. The model class therefore sits on `pybamm.lithium_ion.BaseModel`, as in `full_system_sei`.
- **Outputs:** standard PyBaMM variable names where they exist, so plotting and comparison tools work.

## SEI hooks that must exist in phase 1

None of these is implemented in phase 1, but each needs a defined slot:

- A third phase (SEI) with its own species (Li⁺, e⁻, vacancies) and occupancies.
- A secondary micro domain on the particle surface for the shell (normal offset with a(s) and shape factors a₁, a\_V, a\_R), reusing the `fixed_sei` custom-geometry pattern.
- Two interfaces per particle instead of one: active/SEI and SEI/electrolyte, each with its own reaction set and potential unknown.
- Moving-boundary velocity w = V\_SEI R\_form (Eq. 24) and the electron-continuity condition (Eq. 20), plus leakage current j\_e⁻ (Eq. 22).
- Lithium-budget bookkeeping (Remark 3.2) as a conservation diagnostic.
- Arcsinh eta-space formulation for algebraic interface unknowns.

**Design probe.** Before finishing the layering, write the SEI species and reactions as declarations on paper (or as stub classes that raise `NotImplementedError`) and check that nothing in layers 1–4 must change. If it does, fix the layering first.

## Validation and tests

- **Unit tests:** mixing functions and Γ against closed forms (including Γ\_e = 1 + 2κy/(1−2y)); Eq. 10 constraint holds for any parameter set; tortuosity rules return the right shapes. *Done.*
- **Conservation:** total lithium conserved to solver tolerance with and without current. *Done for the SEI-free cell.* With the SEI the inventory also counts the mobile lithium in the layer and the lithium bound in the product, as in `full_system_sei`.
- **Equilibrium:** initial potentials from the equilibrium chain give zero current at rest; a long rest keeps voltage flat. *Done for the SEI-free cell.*
- **Against PyBaMM's DFN** (since step 14f): `dfn_parameter_values(model)` gives the parameters of the DFN that is the same model as a cell, and the two are compared on a discharge. This replaces the checks against `full_system_sei` with its layer removed and the dilute limit.
- **Against `v0.1.0`** (since step 14f): the prebuilt cells are compared with solutions of the old API stored in `tests/data/reference.npz`. For the cell with the SEI this is the only check left against another implementation, and it is not independent: `v0.1.0` was itself checked against `full_system_sei`, on another parameter set.
- **Against `full_system_sei`:** done up to `v0.1.0` (steps 9 to 12), and removed in step 14f with the support for the figures of the paper.
- **Half cell:** recovered as a subcase and compared with the full cell for matching electrode behaviour.
- **NET regression (deferred):** 1C discharge plus 2 h rest with the fitted LG M50 set from the NET repo, compared with `examples/LGM50_cell02.csv`. The fitted diffusivities came from the wrong Γ (finding 6), so this needs a refit before it can be a test.

## Parametrisation compatibility

Parametrisation is out of scope now but will be done on this library. So:

- **The NET parameter names are the names of this library** (decided Dec 10, 2026): they describe the model more accurately than the DFN names. `full_system_sei` uses other names and PyBaMM's measured property functions. Since step 14f the library has no translation from them: the parameters of the DFN are derived from those of the theory (`dfn_parameter_values`), not the other way round.
- Fitted NET parameter sets load through the `parameter_sets` entry point (names preserved, sign wrapper if needed).
- Every constitutive input is a plain PyBaMM parameter or function parameter, so a PSO or gradient fit can vary it without touching model code.
- Measured property functions (changed Dec 22 and Dec 26, 2026): only an open-circuit potential is taken as it is, through `MeasuredMixing`. A measured conductivity or diffusivity is not: the parameters of the theory are fitted to the data, or worked out from it by the user outside the library.
- Model construction is cheap and deterministic so it can be called repeatedly inside a fitting loop.
- Reference workflow to keep working: fit D\_n, D\_p, j0\_n, j0\_p to a 1C discharge plus 2 h rest (`examples/mwe_fit_parameters.ipynb`).

## Steps

**Done** (each committed on branch `package-skeleton-and-thermodynamics`):

1. Package skeleton: hatchling, entry points, PyBaMM ≥ 26.12, Python 3.11–3.15.
2. Constitutive thermodynamics: lattice gas, solvation mixture, Redlich–Kister, `from_ocp`.
3. Species and phase declarations with generic conservation; bounded variables and bound events.
4. Particle domain and the homogenisation rule.
5. Transport closures and effective-property rules, with Eq. 10 built in.
6. The SEI-free full cell: reactions, charge balances, arcsinh kinetics, equilibrium initial conditions, NET LG M50 parameter set.
7. Experiments: the full cell sits on `pybamm.lithium_ion.BaseModel` and runs constant-current, constant-voltage, constant-power and rest steps.
8. Measured properties: `FullCell(properties="measured")` takes σ(c), a salt diffusivity with Γ_e inside, D_s and open-circuit potentials under PyBaMM's names, for the whole cell or per component; the reaction Gibbs energy then comes from the open-circuit potential and the reference electrolyte concentration. Outputs against a lithium reference. With κ = 0 and Chen2020 it matches PyBaMM's DFN to 0.65 mV on the default mesh, a first-order difference in how the conductivity is averaged where the porosity jumps (0.16 mV on four times the points).

9. The paper's cell: the `Chen2020_NET` parameter set (PyBaMM's Chen2020 with the site concentration, the solvation number and the reference concentration added), and `from_full_system_sei`, which renames a parameter set of the paper code. Against the paper code with its SEI switched off (stored in `tests/data`, regenerated by the script next to it), a 1C discharge agrees to 0.60 mV on the paper code's mesh and 0.13 mV on four times the points across the cell: the same first-order difference as against the DFN. The paper code has a 0.11 V transient at t = 0 of its own, which is excluded. Decided: the library keeps its averaging of the conductivity (it converges faster), so the tolerance against the paper code is stated per mesh.

10. SEI design probe against `full_system_sei`. Declared with the layers as they are: the SEI phase, intercalation at the inner face and ion transfer at the outer face (their equilibrium potentials are the paper's, and in series they are intercalation without SEI). The SEI's transport is the two-carrier closure already there. Not expressible, and so the work of step 11: electron transfer and formation (a reaction knows phases only through their mobile species), a reaction at equilibrium, one-sided kinetics, the potential drop across the layer, storage that changes in time, the shell domain, and growth.

11a. Reactions over species (first piece of step 11). A `Reaction` is a signed stoichiometry over (species, phase) with the pair of phases its current runs between; `from_sides` writes it as two sides. Charge conservation is checked, and the charge number is derived, so a reaction can be written in either direction with the Gibbs energy of that direction. Species that share the occupancy of their phase have its mixing function; others have what the mixing function declares (the solvation mixture declares its free solvent, ln(1 − 2yₑ)). All five reactions of the paper are declared, with the equilibrium potentials of the paper. `cathodic_gate` makes a reaction one-sided.

11b. The potential along a path in closed form. `potential_drop` on the two-carrier closures gives Δφ = −∫ i/σ ds − (RT/F)(2t − 1)[f], and `transference_number_without_coupling` the transference number of a conductor with no Onsager cross-coefficient. Decided: in the library the SEI potential is solved as a field on the shell, with its own charge balance, and not through this closed form as in the paper code. The closed form is exact for a spherical shell that stores no charge, so it is the check on the solved field.

11c. A volume fraction that changes in time: a macroscale `Balance` takes `volume_fraction_rate` and adds the term −c_ref y ∂ε/∂t, which conserves ε c_ref y. This is the paper's "salt displaced by the layer", with no separate source. The shell's own weight (L r²) comes with the shell domain.

11d. The shell domain. `Shell` (geometry layer) is a layer of thickness L(x, t) on a particle of radius ζ, on the fixed coordinate ξ = (r − ζ)/L: area ratio a = (r/ζ)², weight w = L a and its rate, the velocity of the grid, integrals over the layer. `Balance` and `ChargeBalance` take a `Shell` as their domain and write ∂(w c)/∂t = −∂_ξ[a(N − ξ L̇ c)] and ∂_ξ(a i) = 0, with everything given in physical terms. A flux through the moving face is relative to that face. The SEI potential is solved as a field on the shell; `potential_drop` is its check (agreement to 1 µV on 40 cells for a 22 mV drop). Finding: a drift at a boundary must be written with its coefficient extrapolated to the boundary (`pybamm.BoundaryValue`), as for a flux; with the coefficient at the boundary value of y, the current through the layer was 16 A/m² for 20 given, because the current is a small difference of its ohmic and diffusion parts. The assembly must follow this. Notebooks 07 (the DFN-equivalent model built by hand) and 08 (a layer on a particle).

11e. Growth. `Reaction.rate` and `Reaction.production` give the rate at which a reaction makes a species that is not the mobile one of its phase. A `Deposit` (species layer) declares the immobile species a layer is made of, with its molar volume and lithium content: it turns the production on the outer face into dL/dt and gives the lithium bound in the layers, which `Conservation.total` counts once the deposit is added. `Shell` gives the outer specific area, the volume fraction of the layers and its rate, and the volume fraction gained since a reference thickness, from which the porosity follows. `closure_event` (constitutive/variables.py) stops the solve when a volume fraction falls to a margin (1e-3 by default). Check: an electrode whose electrolyte is turned into layers conserves lithium to 1e-8 on 10 and 40 points, and a closing pore stops at the margin. Example in notebook 08.

11f. The assembly. `FullCell(sei=True)`, and `FullCellWithSEI` with measured properties and the `Chen2020_NET_SEI` set by default, put a layer on the negative particles: a `Shell` with a mass balance for its lithium ions and a charge balance for its potential, both fields across it; intercalation and electron transfer (at equilibrium) at the inner face; ion transfer and one-way formation at the outer face; a `Deposit` that formation feeds; and the porosity that the layer takes from the electrolyte. Initial potentials walk the equilibrium chain through the layer. Decisions and findings:
    - **Gibbs energies.** Intercalation through the layer is SEI intercalation after ion transfer, so their Gibbs energies add up to that of the electrode without a layer and only three are parameters (ion transfer, electron transfer, formation). `reference_gibbs_energies` gives them from a reference state, as the paper does.
    - **NET-style SEI names** (decided): "Maximum SEI concentration [mol.m-3]", "SEI reference diffusivity [m2.s-1]", "Charge mobility in the SEI [m2.V-1.s-1]", "SEI cation transference number", "Initial SEI occupancy [-]", "Initial SEI thickness [m]", "SEI molar volume [m3.mol-1]" (per mole of lithium bound, as in the paper code), the two exchange-current densities and the three "SEI ... dimensionless reaction Gibbs energy [-]". `from_full_system_sei` translates the paper code's set.
    - **The potential of the layer is solved as a field** (decided), with its diffusion potential added: ψ = φ + (RT/F)(2t − 1) f(y), for which i = −σ∇ψ exactly (`diffusion_potential` of the closures). Solving for φ itself failed: at t = 0 the flux condition makes the gradient of y at the inner face enormous, and a coefficient times that gradient put 20 V across the first half cell.
    - **Migration enters the mass balance of the layer through its faces only.** The layer stores no charge, so t i/F has no divergence. Taking the divergence numerically feeds the residual of the charge balance into the mass balance, where migration is 10⁷ times diffusion; the solver then failed on 40 cells across the layer.
    - **`ChargeBalance(resistive=True)`** extrapolates the resistivity, not the conductivity, to the ends of the domain. At the end of a discharge the inner face of the layer is nearly empty (occupancy 6e-4), and with the conductivity extrapolated the voltage was 9 mV off on 10 cells; with the resistivity it is as insensitive to the mesh of the layer as the paper code (0.6 mV between 10 and 80 cells).
    - **Against the paper code**, SEI as in the paper, default meshes (stored in `tests/data/full_system_sei_growth.npz`): on a 1C discharge, a month of storage (the layer grows from 5 to 39 nm) and a discharge-rest-charge experiment, the thickness agrees to 3e-15 m, the occupancies of the faces to 1e-5, the formation current to 8e-9 A/m². The voltage agrees to 0.8 mV on the discharge and the cycle, the gap the two codes have without a layer (first order in the mesh of the cell), and to 4e-10 V in storage. Lithium is conserved to 1e-11 or better.
    - **The layer switched off** (0.1 nm, no formation, fast transfer and transport) gives `FullCell` to 44 µV, and the stored reference of step 9 more closely than `FullCell` did: the 0.15 mol/m³ and 8e-5 left there were the 0.1 nm layer of the paper code.
    - The reactions of the layer follow Butler–Volmer explicitly, with constant exchange-current densities for ion transfer and formation. At t = 0 the intercalation current is zero (it depends on compositions alone) and electrons carry the current for about 0.01 s, as in the paper code. Example in notebook 09.

Example notebooks for each feature are in `examples/`, saved with their outputs and run by `uv run pytest --nbmake examples`.

12. The three figures of the paper, made with the library (notebook 10, `tests/test_paper_figures.py`; the numbers of the paper code are stored in `tests/data/full_system_sei_figures.npz`). `GrowthLimitedSEI` is model B for a spherical particle, with the parameters of the cell. Stated tolerances for the swap:

    | figure | quantity | paper code | library | tolerance |
    | --- | --- | --- | --- | --- |
    | 1 | voltage against PyBaMM's DFN after the first second | 0.062 mV | 0.76 mV on 20 points in each region, 0.40 on 40, 0.22 on 80 | 1 mV on 20 points, first order in the mesh |
    | 1 | voltage at t = 0 | 0.113 V | 0.112 V | 5 mV |
    | 1 | electrolyte concentration at 3000 s | 0.05 mol/m³ | 0.05 mol/m³ | 0.1 mol/m³ |
    | 1 | electrolyte potential against lithium | 0.06 mV | 0.76 mV | 1 mV |
    | 2 | drift of the total lithium over a month | 2.5e-9 | 1.6e-11 | 1e-9 |
    | 2 | lithium bound over the month | 20.954 mmol/m² | 20.951 mmol/m² | 5e-4 relative |
    | 3 | thickness after a year of storage | 136.624 nm | 136.624 nm (1.5e-14 m apart at most) | 1e-11 m |
    | 3 | model B after a year | 138.428 nm | 138.428 nm (1e-15 m apart) | 1e-12 m |
    | 3 | largest gap between the two | 1.4 % of the growth | 1.35 % | between 1 and 1.5 % |

    - **Figure 1 is the only one that differs**, by the mesh gap of step 9 (harmonic mean of the conductivity, kept by decision). Figures 2 and 3 are the paper's to plotting accuracy.
    - **PyBaMM's DFN has 6 points in each particle by default** in 26.12, meant for its spectral particles. On finite volumes it needs the 20 of this library; with 6 it is 11 to 22 mV from both codes.
    - `GrowthLimitedSEI` is written for the ideal lattice, and holds the layer where it would dissolve. The length L_Da that the script of figure 3 prints (where formation and diffusion limit growth equally, from model A) is not reproduced: the library has no model A.
    - The month of daily use takes about 35 s; its test is marked `slow`.

**Next steps**, in order, stopping for review after each:

13. **Cancelled (Dec 26, 2026; see the route).** The swap, in the paper repository (this repository never edits `docs/refs`): its model, parameter set and `reduced` module become thin wrappers over a pinned version of this library (`FullCellWithSEI`, `from_full_system_sei`, `GrowthLimitedSEI`), and its figure 1 is made on the mesh and with the tolerance above. Needs a tagged release of the library first.

14. The redesign of the API, to the section "API design" above, on branch `api-redesign`. The state before it is tagged `v0.1.0`, for comparison and for the swap. The old API stays alongside the new one until step 14f, and the tests against `full_system_sei` are not touched. Steps, each stopping for review:

    - **14a. Declarations** (done). `pybamm_net.definition`: `Region`, `Species`, `Phase`, `phase[species]` (a `Constituent`) and `Reaction` from an equation, exported at the top of the package. Pure data, and a test checks that it imports nothing but the standard library. Notebook 11.
        - A reaction gives its signed stoichiometry, the charge each phase gains, its phases and its regions. Conservation of charge is checked. Coefficients are integers or fractions, so that the check is exact.
        - **The current is derived, not declared.** The old `Reaction` took `current=(a, b)`; now the direction of `>>` and the charges give the charge each phase gains. "Anodic" cannot be checked in a definition, which does not know which phase is on the side of the active material: a reaction written the other way has a rate of the other sign and nothing else changes.
        - **Finding:** the old declarations were not all written in the same direction. Electron transfer was written in the anodic direction and the other four in the cathodic one. All five are now anodic; in particular electron transfer is `sei[e] >> graphite[e]`.
        - The old `Species` is now the one of the definition; nothing else of the old API changed.
        - **Parameter signs.** Four of the five reactions are written the other way round from the old declarations, so their Gibbs energies have the other sign than in the current parameter sets. The build (14c to 14e) translates them, and the comparisons with `FullCell` and `FullCellWithSEI` are the check.
    - **14b. Constitutive specification** (done). Laws as declarations (`definition/laws.py`), `Constitutive` with its slots and defaults, and `Model`, which is checked to be complete when it is made and prints every law as resolved, with the defaults marked. Still pure data: the laws hold no parameter and no equation, and the laws of the old API, which do, are untouched and are what the build will use. Notebook 12.
        - **Finding: laws must name their species.** The first sketch had `net.LatticeGas()`. With every species declared, nothing says which is the guest and which the host, so the mixing laws take their species as the transport laws do.
        - **Finding: the slots are not independent.** The mixing functions of the library are functions of one occupancy, with electroneutrality and incompressibility already inside them. So a law states what it requires, and the count of unknowns is checked against what the mixing law is a function of. This is what will refuse a phase that is declared compressible until a law exists for it.
        - The count gives the unknowns of the three phases of the paper: one occupancy and the potential each. The thickness of the layer is not derived (open point above).
        - `Model` takes phases, reactions and laws. Terminals and the build are not part of it yet.
        - **Reworked after review** (Dec 19, 2026), as the section "API design" now describes: laws by keyword in `PhaseLaws`, `ReactionLaws` and `Defaults` in place of lists; the rule that every species is accounted for, with `Immobile` and the `medium` of `TwoCarrierTransport`; the slot `volume` with `VolumeConserving`; the line `fixed:` in a printed model; and one error, `IncompleteModelError`, that lists everything missing.
    - **14c. Build, one particle** (done; `SingleParticle` was removed on Dec 28, 2026, see "Geometry and scales"). `net.Model(phases=, reactions=, constitutive=, representation=net.SingleParticle(sphere=, reservoir=))` is a PyBaMM model that `pybamm.Simulation` solves: the balance of the lithium along the radius, the reactions as its condition on the surface, the initial condition, the events (also on the surface value), the output variables and the parameters. Notebook 13.
        - **Reworked after review** (Dec 19, 2026): the model is built when it is made, and the formulation of step 14b is `net.Definition`; see "Formulation and backend" in the section "API design".
        - **Layout.** `pybamm_net/representation.py` holds the representations, as data. `pybamm_net/builder/` holds `Model` and is the only place where a definition meets PyBaMM: it gives the declared laws their equations with the pieces of the layers below (`Balance`, `Exchange`, the mixing functions, the transport closures, `butler_volmer`), which are unchanged.
        - **Check:** equal to the particle built by hand with the old API to 1e-9 (occupancy, its mean, current density, equilibrium potential). Lithium is conserved on 5 points to the accuracy of the test. A reaction turned round, with the Gibbs energy of the other sign and the transfer coefficients swapped, gives the same lithium.
        - **Parameter names** are generated from the names in the definition, in PyBaMM's wording: "Maximum concentration in graphite [mol.m-3]", "Initial concentration in graphite [mol.m-3]", "Graphite reference diffusivity [m2.s-1]", "Graphite lattice-gas interaction parameter [-]", "Electrolyte solvation number [-]", "Intercalation dimensionless reaction Gibbs energy [-]", "Intercalation exchange-current density [A.m-2]", "Intercalation charge-transfer coefficient [-]", "Negative particle radius [m]" (from the region), and PyBaMM's own "Reference temperature [K]" and "Voltage function [V]". A phase called "negative electrode" would get PyBaMM's "Maximum concentration in negative electrode [mol.m-3]". `model.describe_parameters()` says what each one is, and those of a reaction state its equation and what happens to them if it is turned round.
        - **The driving force of a reaction**, in the direction as written. For a reaction that puts the charge q > 0 into phase b and takes it from phase a, η = (φ_a − φ_b) − U with U = (RT/(qF))(Δg + Σ ν ln a), Δg the Gibbs energy as written, and the current density from a to b is positive forwards. So the overpotential and the equilibrium potential also change sign with the direction; the docstring of `Reaction` says so.
        - **The activity of each species** follows from the laws: the species whose occupancy is the unknown has f(y); one that balances its charge has the same (the anion, the electrons of the SEI); one that balances a fixed charge has none (the electrons of an active material); the species that fills the rest has what the mixing function says (the free solvent).
        - **The potential is given, and the current is a result.** With one particle and no second electrode there are no terminals and no `pybamm.Experiment`: those come with the cell, in 14d. The potential is "Voltage function [V]", a number or a function of time.
        - **Not built yet, and said so by `NotImplementedError`:** `RedlichKister`, `OneWay` and `Equilibrium`, reactions that move no charge or that make a species that does not move, and `solve_for=`.
        - **Internals.** The build makes a phase of the old kind (one mobile species, a scale) to give to `Balance`. That is the seam to remove in 14f.
    - **14d. Build, the cell** (done). `net.Model(..., representation=net.PorousStack(...), terminals=(graphite[e], nmc[e]))` is the cell: the balance of lithium in the particles of each electrode, the balance of charge of each active material, the two balances of the electrolyte along the stack, the conditions at the terminals, the initial potentials, the events and the circuit variables that `pybamm.Experiment` reads. Notebook 14.
        - **Check:** equal to `FullCell(kinetics="explicit")` with its default parameter set, renamed: voltage, both particle occupancies, electrolyte concentration, potential and current density, both solid potentials, the interfacial current density and the capacity agree to 1e-9 (they are the same to rounding), and the totals of lithium to 1e-12. Against the default `FullCell`, which solves for the current density, the voltage agrees to 1e-6. An experiment (discharge, rest, charge to a voltage, hold, constant power) gives the durations, voltages and capacities of the one of `FullCell`.
        - **`PorousStack(layers=, pores=, spheres=, effective=, uniform_in_particle=)`**, as in the target script. The layers are names in order; a layer need not have particles. `Bruggeman()` is the only rule so far.
        - **Terminals are part of the definition** (`Definition(..., terminals=)`, printed with it), since they say nothing of shape: two charged species, each of a phase. The potential of the first is the reference; the voltage is that of the second against the first; a positive current leaves through the second. Where they sit is the representation's business: at the ends of the stack. With the terminals swapped the model is the same cell seen from the other side, which is tested.
        - **Initial potentials** are those with every reaction at rest at the initial compositions: zero in the reference phase, and from there across each reaction by its equilibrium potential. A phase that no reaction connects to the reference is an error.
        - **`net.Model` is now a `pybamm.lithium_ion.BaseModel`.** PyBaMM's experiments drive a battery model through its circuit, and only that base class has it (`param.Q`, `param.A_cc`). Nothing in the build is specific to lithium. To revisit if PyBaMM offers a neutral base.
        - **Parameter names.** Geometric ones come from the names of the layers and regions, and with the names of the target script they are PyBaMM's: "Negative electrode thickness [m]", "Negative electrode porosity", "Negative electrode active material volume fraction", "Negative particle radius [m]" (so the region is "negative particle", singular), "Negative electrode Bruggeman coefficient (electrolyte)", and the cell's "Electrode width [m]", "Current function [A]", "Lower voltage cut-off [V]", and so on. The exponent of the rule is named by layer and phase, so that of the solid is "... Bruggeman coefficient (graphite)" where PyBaMM has "(electrode)". Physical ones are named after phases and reactions: "Graphite conductivity [S.m-1]", "Graphite Redlich-Kister coefficient k [-]", "Graphite enthalpy parameter [-]", "Graphite entropy parameter [-]", "Charge mobility in electrolyte [m2.V-1.s-1]", "Transference number of Li+ in electrolyte" (PyBaMM: "Cation transference number"; a general two-carrier phase has no cation).
        - **Variable names.** "{Phase} electrostatic potential [V]" for every phase, the single particle included: "Electrolyte potential [V]" is PyBaMM's name for the potential against lithium, which is another quantity. "Total {species} in {phase} [mol]" per balance; the definition does not know that Li and Li+ are the same element, so there is no "Total lithium". Coordinates are named in full ("x_negative_electrode", "r_negative_particle"), because PyBaMM gives a meaning to "r_n" and "r_p".
        - **Translation of the old parameter sets** is in the tests and in notebook 14 until 14f: renames, the sign of the two reaction Gibbs energies (the old intercalation is written towards the particle), and a charge-transfer coefficient per reaction.
        - **Not built yet, and said so:** a potential that varies within a particle; a phase that is neither in spheres nor in the pores; a reaction that is not between a particle and the pores, or that makes a species without a balance; an electrolyte whose transport is not `TwoCarrierTransport` with the cation first; laws from measurements, and an exchange-current density that depends on composition (needed for the parameter set of the paper, so with 14e); the potentials against lithium of `FullCell` ("Electrolyte potential [V]", open-circuit potentials), which need a reference composition.
        - **Internals.** As in 14c, the build makes phases of the old kind for `Balance` and `ChargeBalance`, and keeps them in a `Conservation`. `RedlichKister` is now built, also for the single particle.
    - **14e, part 1. Properties from measurements** (done). Decided Dec 22, 2026: there are no "measured" transport laws. A measured chemical diffusivity is a mobility times a thermodynamic factor, and a parameter set gives it independently of the open-circuit potential, so taking it as it is does not guarantee consistency with the free energy. A model is always written with the laws of the theory; their coefficients may depend on the composition; measurements are converted to them where the parameter set is made, and the conversion checks the second law. Notebook 15.
        - **`OpenCircuitPotential(guest, host)`** is a law of mixing: an open-circuit potential measures the chemical potential of the guest, so it is a free energy given as a curve, f = -F (U(y) - U(1/2)) / (R T). Its parameter is "{Phase} open-circuit potential [V]", a function of the occupancy. What it leaves over, U(1/2), belongs to the reaction: the parameter set puts it in the reaction Gibbs energy with the state of the electrolyte against which the potential was measured (`gibbs_energy_from_ocp`).
        - **Coefficients that may be functions**, each a number or a function whose arguments its description lists: "{Phase} reference diffusivity [m2.s-1]" of `LatticeDiffusion` (occupancy, temperature); "{Phase} reference diffusivity [m2.s-1]" and "Charge mobility in {phase} [m2.V-1.s-1]" of `TwoCarrierTransport` (concentration, temperature); "{Reaction} exchange-current density [A.m-2]" (the concentration of the composition species of each phase at the interface, in the order of the phases in the equation, then temperature). The transference number stays a constant: the closed form of the diffusion potential needs it.
        - **Conversions**, in `pybamm_net.constitutive` (module `measured`): `reference_diffusivity(D, mixing)` gives D0 = D / (y (1 - y) Gamma); `charge_mobility(sigma)` gives lambda = sigma / (F c); `two_carrier_diffusivity(D, mixing, c_tot)` gives D / Gamma. Checks: `lattice_diffusion_is_dissipative` (positive mobility and positive thermodynamic factor, which is the stability of the phase) and `two_carrier_is_dissipative` (Onsager matrix positive semi-definite), over a range of compositions.
        - **Check:** the cell of Chen et al. (2020), set `Chen2020_NET` converted, against `FullCell(properties="measured", kinetics="explicit")`, which takes the measured curves as they are: voltage to 1e-7 V over a 30-minute discharge (2e-9 found), occupancies and electrolyte concentration and potential to 1e-6 relative. The particle with the open-circuit potential of a lattice gas is the particle of `LatticeGas`.
        - **Finding.** The set of Chen et al. passes both checks from an occupancy of 0.005 to 0.995 and from 10 to 4000 mol/m3. But the thermodynamic factor of its graphite falls to 6e-8 towards a full lattice, where the fitted open-circuit potential is almost flat, so the mobility that its constant diffusivity implies rises by eight orders of magnitude there; the cell starts in that range. The set is consistent with the second law and not plausible as a mobility. It is the set of the paper, and is kept for the comparison.
        - **Provisional** (decided Dec 22, 2026). The conversions exist to benchmark against the code of the paper, whose cell has measured properties; nothing in the build uses them, and they are not offered at the top level of the package. Users should fit the parameters of the laws to their data, not convert curves. To reconsider once the figures are reproduced: remove the module `measured`, and decide whether `OpenCircuitPotential` goes with it. The new API is also to be checked against the old one with the parameters of the theory (the LGM50 set with the values of the SEI), where no conversion is needed.
        - **Left as they are:** `MeasuredDiffusion`, `MeasuredTwoCarrierTransport` and `FullCell(properties="measured")` of the old API, which are what the conversions are checked against; they go in 14f.
    - **14e, part 2. Build, the SEI** (done). `PorousStack(..., shells={layer: negative_particle})` puts the region of the layer on the particles, and the model of the target script "adding the SEI" is built as written there. Tests in `tests/test_build_sei.py`, example in `examples/16-a-layer-that-grows.ipynb`.
        - **Checks.** (1) Against `FullCellWithSEI(kinetics="explicit")` with the parameter set of the paper, converted as in part 1, on a 1C discharge: voltage within 1.0e-8 V, the fields of the layer, of the electrolyte and of the particles within 1e-6 of their scale, the growth of the layer within 6e-7 of itself. (2) Against `FullCellWithSEI(properties="specific", kinetics="explicit")` with the laws and the parameters of the theory (the LGM50 set with the layer of the paper), where nothing is converted: the two differ by the tolerance of the solver, and by a hundred times less with a tolerance a hundred times tighter (within 1e-8 of scale at rtol 1e-10). (3) Against the stored solutions of the paper code, to the tolerances of step 11: discharge (voltage 8.2e-4 V, thickness 1.6e-16 m), a month of storage (voltage 4.1e-10 V, thickness 6.9e-16 m) and the discharge-rest-charge experiment. (4) The three figures, to the tolerances of step 12: figure 1 against PyBaMM's DFN; figure 2, the month of daily use (drift of the total lithium 4.1e-11, lithium bound 20.951 mmol/m² against 20.954; 23 s, marked `slow`); figure 3, the year of storage (136.62 nm, within 2.5e-14 m of the paper code throughout).
        - **Where a reaction takes place is deduced** (confirmed Dec 23, 2026; since step 14g from the contacts of the geometry, which are part of the definition) from the phases it is between and from what the representation puts in contact: on the surface of a particle, on the inner face of its shell (particle and shell) or on its outer face (shell and pores). A model keeps it, `model.placements`, and prints it under "Where the reactions take place". A reaction between two phases that do not meet is an error: a particle and the pores with a shell between them, the two electrodes, a shell and the particles of the other electrode. The place is not said on the reaction, because it is geometry: the same definition has to hold for a resolved 3D geometry, where the rule is the same, the surface on which the regions touch.
        - **Where deduction will not be enough**, and input will be needed. It then goes in the representation, as a statement of which regions are in contact and over what area, not on the reaction. (1) Two phases that meet in more than one place, such as a cracked SEI, where the particle also meets the electrolyte. (2) A reaction among three phases, such as plating, with the lithium ion of the electrolyte, the electron of the particle and the metal as a third phase. (3) A reaction within one phase, such as the generation of gas in the electrolyte: it is in the bulk, needs no place, and the build can tell from its single phase. Cases (2) and (3) are refused today as not built. None is built until a model needs it.
        - **Kinetics.** `OneWay(law, direction)` multiplies the rate by a smooth switch on the sign of the driving force, as written; it is shared with the single particle, where it now builds. `Equilibrium` is built for one case: the one reaction that moves charge alone between the particles and their shell. It gives the potential of the shell on its inner face, and carries the current that the other reactions there do not, which follows from the shell storing no charge. Without one, the potential on the inner face is solved for, and the reactions there are its condition (tested with a layer that only lithium ions cross).
        - **Growth and volume**, as under "Which species carry volume". A shell without a reaction that makes its lattice keeps its thickness, asks for no molar volume and has no event of closure. The porosity of a layer is the one it has with its shells at their initial thickness, as in the parameter set of the paper, and its description says so. A solve stops when the volume fraction of the pores falls to 1e-3.
        - **Initial potentials.** The walk from the reference crosses the reactions at equilibrium first, then those that run both ways, in the order they are declared, and never one that runs one way: such a reaction is at rest over a range of potentials. With the reactions of the paper this is the initial state of `FullCellWithSEI`.
        - **Names.** From the phase "SEI" and the region "SEI": "Maximum concentration in SEI [mol.m-3]", "Initial concentration in SEI [mol.m-3]", "Initial SEI thickness [m]", "Molar volume of SEI product in SEI [m3.mol-1]", "Charge mobility in SEI [m2.V-1.s-1]", "Transference number of Li+ in SEI"; variables "SEI occupancy of Li+" (and "inner-face", "outer-face"), "SEI reduced potential [V]" (the unknown), "SEI electrostatic potential [V]", "SEI thickness [m]", "SEI growth rate [m.s-1]", "SEI volume fraction", "Total Li+ in SEI [mol]", "Total SEI product in SEI [mol]". "Interfacial current density [A.m-2]" is the current that leaves the phase of the particles, per unit area of particle, electrons included.
        - **Translation of the old parameter set**, in the tests and the notebook until 14f: each reaction has its own Gibbs energy, where the old cell took that of intercalation at the inner face from two others; three of the four reactions of the layer are written the other way round, so their energies change sign, and electron transfer is written as it was.
        - **Not built yet, and said so:** a shell whose phase is not a mixed conductor on a lattice (`TwoCarrierTransport` without a medium, an immobile species that carries the volume); a product made on the inner face; a reaction that uses up the lattice of a particle; a reaction at equilibrium anywhere else, or one that makes a species with a balance; several products in one shell have their growth summed but no account of the composition of the layer.
        - **Internals.** The build still writes the balances with the `Balance`, `ChargeBalance` and `Shell` of the layers below, and no longer uses `Deposit`. That seam goes in 14f.
    - **14f. Removal** (done, Dec 26, 2026). The old API is gone, and with it the support for the figures of the paper.
        - **Decided: the figures of the paper are dropped.** They needed three things that do not fit the structure: conversions of measured transport properties, the parameter set of Chen et al. (2020), and model B written by hand. The paper keeps its own code and implements model B there. Results like the paper's can still be had by working out the parameters of the theory from the measurements outside the library (the conversion is algebra: D0 = D / (y (1 − y) Γ), λ = σ / (F c)), since a coefficient may be a function of the composition.
        - **Removed:** the old classes `FullCell`, `FullCellWithSEI` and `GrowthLimitedSEI` (package `assembly`; the first two names are taken again by the prebuilt cells below); the old declarations of species and reactions; `MeasuredDiffusion`, `MeasuredTwoCarrierTransport` and the conversions (`constitutive/measured.py`); the sets `Chen2020_NET` and `Chen2020_NET_SEI` and the translation from PyBaMM's names; the tests against `full_system_sei` and of the figures, with their stored data; the notebooks of the old API, of the figures and of the conversions.
        - **`MeasuredMixing(guest, host)`** (decided) is the new name of `OpenCircuitPotential`, and stays: it is thermodynamically consistent. The name says what the curve gives, the mixing part of the free energy, f(y) = −F (U(y) − U(½)) / (RT). The level U(½) belongs to the reaction: Δg = F U(½) / (RT) − f_ref for guest|phase >> ion|electrolyte + e⁻|phase, with f_ref the mixing function of the electrolyte at the composition the curve was measured in. The parameter keeps PyBaMM's term, "<Phase> open-circuit potential [V]". The law assumes a host whose sites the guest fills, and a curve that falls with occupancy.
        - **Prebuilt cells:** the thin classes `net.FullCell()` and `net.FullCellWithSEI()` (`pybamm_net.prebuilt`), written with the API a user has, and registered as the models `FullCell` and `FullCellWithSEI`. Each carries its parameters as `model.default_parameter_values`.
        - **Parameter sets**, under the names the build generates: `LGM50_NET` (the fitted set of the NET repository, with the Gibbs energies in the anodic direction) and `LGM50_NET_SEI` (the same cell with a 5 nm layer; the Gibbs energies of its four reactions are worked out so that the cell starts at rest, with a formation affinity of 6 RT). The second is illustrative, not fitted.
        - **`net.dfn_parameter_values(model)`** gives the parameters of the Doyle-Fuller-Newman model that is the same model as a cell without a shell, under PyBaMM's names: σ_e = F λ c; D_e = D Γ_e; thermodynamic factor Γ_e c / c_tot; the same t₊; D_s = D0 y (1 − y) Γ; U(y) = (RT/F)(Δg + f_e(y_ref) − f(y)); the exchange-current density of the kinetics. It refuses a cell with a shell, kinetics other than Butler-Volmer, and a charge-transfer coefficient other than ½. The potential of the DFN is φ + (RT/F)(f_e(y) − f_e(y_ref)).
        - **Checks.** (1) Against PyBaMM's DFN with those parameters, the first 720 s of a 1C discharge: the voltages differ by 0.63, 0.31 and 0.16 mV with 20, 40 and 80 cells in each electrode. The gap is the mesh (the mean of the conductivity between cells, as in step 9) and halves with it. (2) Against `v0.1.0`, stored in `tests/data/reference.npz` on the LGM50 sets: the cell is identical to the last bit; the cell with the SEI agrees to 1.2e-8 in relative terms (7.6e-7 for the current of formation) on a discharge, and on a month at rest, in which the layer grows from 5.0 to 39.7 nm. (3) A month of daily cycles with the SEI conserves lithium to 2.2e-9 (slow test).
        - **What is lost.** No test compares the model of the SEI with an independent implementation any more. Check (2) stands in for it, and holds only as long as the equations are not meant to change; `tests/data/generate_reference.py` needs `v0.1.0` to run.
        - **Internals.** The seam is gone: `Balance` and `ChargeBalance` are named by a phase and take their scale from the domain, and the build no longer makes phases of the old kind.
        - **Notebooks**, renumbered: 01 quick start, 02 declaring a model, 03 the laws of a model, 04 building a particle, 05 building a cell, 06 a layer that grows, 07 a cell and the DFN (with `MeasuredMixing`).

    - **14g. Geometry as contacts, and `ForwardOnly`** (written Dec 26, 2026; committed together with 14h), after a review of the API as a user writes it. **Its geometry is superseded by step 14h** before it was committed: on review the contacts, `net.Geometry` and `net.Layer` were replaced by the design under "Geometry and scales", and `uniform_in_particle`, which this step removed, comes back as an explicit statement of scales. What stands from this step: `ForwardOnly`, formation written as the layer forming, the convention for the direction of a reaction, a face known by its neighbour, and the check of a reaction against the interfaces when the definition is made.
        - **Contacts are part of the definition** (decided). `net.Contact(a, b)` is the surface on which two regions meet, and `net.Geometry(*contacts)` is step 1 of a model, the first argument of `net.Model` and of `net.Definition`. It is topology and no more: which regions touch, not where or over what area. A backend in three dimensions would read the same thing, as the shared surfaces of its domains.
        - **A face is known by its neighbour** (decided). A region has one face for each contact it is in, so the definition never says "inner" or "outer". A reaction between phases takes place on the contact of their regions, and a definition whose reaction has no such contact is refused when it is made, before any representation is chosen. A reaction within one phase needs none.
        - **Checks of a definition:** every phase is in a region of the geometry, every region of the geometry has a phase, and every reaction between phases has its contact. A contact may be of more than two regions, for a reaction among three phases, which no representation builds yet.
        - **The representation holds shapes only.** `net.PorousStack(layers=[net.Layer(name, particles=region), ...], pores=region, effective=...)`: the layers are objects that say what is in them, in place of names and a mapping to them. `spheres=` and `shells=` are gone.
        - **The shell is deduced** (decided, in place of stating it with an argument). A region that meets the particles of a layer and the pores, and nothing else, is a shell on those particles; its contact with the particles is its inner face and its contact with the pores its outer face. So the SEI changes the definition and leaves the representation as it was. `model.shape` is the representation with the shape of every region, and is what a model prints. A stack must give a shape to every region and contact of the geometry and to no other.
        - **`uniform_in_particle` is removed** (decided). That the potential of the phase of the particles does not vary within a particle is what homogenisation gives at leading order for particles that are small against the electrode (SEI 2), so it comes with `PorousStack`, is said in its documentation and in the printed model, and is not an argument. A potential resolved within a particle would be an option to ask for, when it is built.
        - **`ForwardOnly(law)`** replaces `OneWay(law, direction)` (name decided; `Irreversible` and `Tafel` were considered and rejected). A reaction that runs one way only is written the way it runs, so there is no direction to give. The rate is that of the law times a smooth switch on the sign of the driving force: zero at equilibrium, and never against the driving force, so the dissipation is not negative. A Tafel law keeps one branch of the rate and runs forwards whatever the driving force, which is why the name was rejected; "irreversible" means any reaction with a rate, in non-equilibrium thermodynamics.
        - **Formation is written as the layer forming**, Li⁺|electrolyte + solvent|electrolyte + e⁻|SEI >> SEI product|SEI. Its Gibbs energy in `LGM50_NET_SEI` changed sign (now −8.450), and its current density and overpotential are positive while the layer grows. The convention is now: a reaction that runs both ways is written in the anodic direction, and one that runs one way only is written the way it runs. The current density of a reaction is counted in the direction in which it is written.
        - **Checks.** The solutions are those of step 14f: against `v0.1.0` in `tests/data/reference.npz`, the cell with the SEI agrees as before, with the sign of the formation current and overpotential turned in the comparison. 510 tests, and notebooks 02 to 07 rewritten for the new geometry.
        - **Not built yet, and said so:** particles that are covered in part (they meet the pores and a layer on them); a layer on a layer; a region between particles and pores that meets other regions too. Two regions that meet on two separate surfaces cannot be told apart by a contact of the two, and would need two regions or contacts with names.
        - **Still open from the review:** the charge of the lattice as a convention a user must be told; laws that state the obvious (`Immobile(lattice)`, `Conduction(e)`), as candidates for shortcuts; the notation for terminals; and `net.Model` being a `pybamm.lithium_ion.BaseModel`, which is wrong in name for other chemistries.

    - **14h. Geometry as layers of mixed phases, and scale separation** (done Dec 26, 2026; design and target scripts under "Geometry and scales"). `net.Stack`, `net.BulkLayer`, `net.PorousLayer` with its interfaces (`pybamm_net.definition.layers`), phases without regions, `net.Multiscale` with `net.Spheres`, `net.Shells` and `net.EffectiveMedium`, and `net.Model` without `phases=`. `Region`, `Contact`, `Geometry`, `Layer` and `PorousStack` are removed.
        - **Scales are checked against the laws** (`check_scales` in the builder): a species that a transport law moves needs a scale, a species that no law moves takes none, and a statement that has no equations (a potential on the microscale of spheres, lithium on the macroscale, a species on both) is refused by name.
        - **The equations did not change**, so the checks are those of step 14f: the stored solutions of `v0.1.0`, the DFN (0.625, 0.313 and 0.157 mV with 20, 40 and 80 cells per electrode), and conservation. Both prebuilt cells give the same voltages as before the step.
        - Notebooks 02 to 07, `docs/API_SUMMARY.md` and the README are rewritten for it.
15. **Phase separation** (the port of PR #1, which was written for the old API; decided Dec 28, 2026). In a material that separates into two phases the chemical potential of the guest is an unknown field of its own, μ = f(y) − ℓ² ∇²y, the balance runs along its gradient, N = −M ∇μ, and a reaction takes μ at the surface.
    - **The law is a law of mixing of its own**, `net.CahnHilliard(guest, host)`: a lattice gas with a gradient energy, with the interaction parameter and the gradient length as parameters. It is not a wrapper around another law of mixing: the build needs the spinodal and the binodal, which exist for the lattice gas alone, and "a lattice gas that separates" is one modelling choice. Nothing new is said about transport:

        ```python
        lfp: net.PhaseLaws(
            mixing=net.CahnHilliard(Li, lattice),
            transport=[net.LatticeDiffusion(Li), net.Conduction(e), net.Immobile(lattice)],
        )
        ```

    - **One mobility, and the standard one** (changed in step 15c). `LatticeDiffusion` serves both cases, and is N = −c\_max D₀ y(1−y) ∇μ (`LatticeDiffusion.mobility`), which is the mobility of PR #1. Until step 15c it was −c\_max D₀ y²(1−y) ∇μ, as SEI 1 and SEI 2 print it (finding 9), and PR #1's mobility was taken for a departure from the papers. With the printed form a cell with an LFP-like electrode could not be charged: the lithium-poor phase has a chemical diffusivity of about D₀ y, a nearly immobile skin forms on the particles at an occupancy of 3e-4, and a charge at C/20 gave back 1.47 of 4.06 A.h. With the standard law it gives back 4.05.
    - **What ships:** the parameter set `LFP_like_NET`, whose values are illustrative, and a notebook that builds the cell from blocks. No third prebuilt cell.
    - A plain `LatticeGas` with its interaction parameter beyond the critical value (−2) is ill-posed: diffusion runs backwards in the gap and nothing sets the width of the interface. The build cannot refuse it, since the value is only known with the parameters; the docstrings of both laws say so.
    - **Open, from PR #1, and properties of the model:** the plateau of a cell sits at the spinodal, about 36 mV from the two-phase potential, because the particles separate one group at a time; it has one tooth per mesh point across the electrode; the hump after each tooth is not explained.
    - **15a. The internal pieces** (written Dec 28, 2026). No change to the API. `PotentialBalance` in the species layer; `GradientEnergy`, `MixingFunction.g`, `LatticeGas.spinodal` and `LatticeGas.binodal` in the thermodynamics; `flat_boundary_value`; `LatticeDiffusion.mobility`; each with unit tests, and the tests of one particle built by hand (`tests/test_phase_separation.py`). With the standard mobility the tests are those of PR #1, with one correction: a sphere is filled over a thousand diffusion times and not a hundred, and the potential on its plateau then has one sign and grows as the lithium-poor core shrinks (−0.09 to −0.16 RT), as the curvature of the interface gives. The change of sign that PR #1 reported was the overpotential of the faster filling. (As first written, for the mobility of the papers, some of these tests had other times and tolerances, and the pinning of the interface on a coarse mesh was not seen; with the standard mobility it is, as in PR #1.)
    - **15b. The law and its build for spheres** (written Dec 28, 2026). `net.CahnHilliard(guest, host)` in the slot of mixing. For a phase of spheres with it the build makes the chemical potential of the guest an unknown along the radius ("... dimensionless chemical potential of Li [-]"), writes the balance along its gradient with the mobility of `LatticeDiffusion`, takes the occupancy at the surface without a gradient, and gives the reactions the potential at the surface (`log_activity(..., potential=)`). Nothing else changes: the scales, the transport laws and the reactions are stated as for any lattice.
        - **Parameters:** "... lattice-gas interaction parameter [-]", the name that `LatticeGas` gives it, and "... gradient length [m]".
        - **Mesh:** the particles of such a phase take 40 points along the radius by default, where the others take 20: the interface has to be resolved, and its width is known only with the parameters.
        - **Checks, on a cell with graphite against 50 nm particles of a lattice gas** (`tests/test_build_phase_separation.py`; illustrative values, 8 points along each electrode):
            - with one phase and ℓ = 0 the voltage is that of the cell with `LatticeGas`, to the error of the mesh, which is of second order: 0.02, 0.005 and 0.001 mV with 20, 40 and 80 points in a particle (2.6, 0.42 and 0.09 mV with the mobility of the papers, before step 15c);
            - lithium is conserved through the separation, to 1e-12;
            - after half a discharge at C/5 and 200 hours of rest (after 20, two particles still hold both phases and one grows at the cost of the other) every particle is in the lithium-poor phase, in the lithium-rich one, or holds both with an interface, the two phases are those of the binodal to 3e-3, and all the particles have one chemical potential (to 1e-7 at their surfaces), −0.09 RT, that of the curvature of the interface in the one particle that holds both;
            - the equilibrium potential of the reaction is that of the potential at the surface, which differs from the mixing function at the occupancy there by more than 0.1 RT while the particles separate.
        - **Not checked on the cell:** that the free energy never rises at rest. That is checked on one particle (step 15a); on a cell it needs the free energy of every phase and of the reactions, which the build does not write.
        - **Refused, by name:** `CahnHilliard` in a phase that is not resolved as spheres, and in the spheres under a shell.
        - **Seen, and a property of the values:** at 1C the surface of a particle saturates before the electrode is full. The lithium-rich phase spans 0.988 to 1, so little lithium can diffuse through it with a diffusivity of 5.9e-18 m2/s in 50 nm. The voltage then falls steeply, and the cut-off of a parameter set has to stop the solve before the occupancy reaches its bound. For step 15c.
    - **15c. The parameter set, the notebook and the tests of the cell** (written Dec 28, 2026).
        - **The law of `LatticeDiffusion` is the standard one** (finding 9, and "One mobility" above). What it carried with it:
            - `LGM50_NET` keeps its reference diffusivities, which were fitted with the printed form and are not refitted: lithium diffuses faster in its particles, by the inverse of the occupancy. `FullCell` at 1C is at 3.66 V after 600 s (3.50 V before) and stops at 1516 s, when the surface of the NMC fills.
            - The stored solutions of `v0.1.0` are compared with a reference diffusivity that is the function D₀ y, which gives the old law exactly (`as_in_v0_1_0` in `tests/test_build_porous_stack.py`).
            - The parameters of the DFN (`net.dfn_parameter_values`) follow the law by themselves: the diffusivity of a particle is D₀ (1 − y) Γ.
        - **`LFP_like_NET`** (`pybamm_net.parameters.lfp_like_net`), with a constant reference diffusivity. On 8 points along each electrode, between 3.0 and 3.5 V: 4.06 A.h discharged and 4.05 charged back at C/20, 3.87 and 3.65 at C/5, 2.85 and 0.89 at 1C.
        - A cell at rest is not on the potential of its two-phase state unless a particle holds both phases: particles that are each in one phase share a chemical potential anywhere between the two spinodal potentials, 37 mV either side.
        - **A cycle at C/20** (tests, and `examples/07-a-phase-separating-electrode.ipynb`). The potential of the positive electrode against lithium, less that of its two-phase state:
            - on discharge it moves between the two-phase state and the spinodal, 37 mV below (−38.0 to −0.1 mV, mean −13 mV), and on charge between the two-phase state and the spinodal above; the two are 27 mV apart on average, where a cell of one phase (β = 0) has less than 1 mV. The averages are taken at equal intervals of charge: over the time steps of the solver they are 3 mV larger and differ from one machine to another, which the first run of the checks on GitHub showed;
            - it has no trend across the plateau, where the cell of one phase falls by 67 mV;
            - the particles fill from both ends of the electrode, a pair of mesh points at a time, and those that wait are past the binodal;
            - the teeth are of the mesh along the electrode: 38 mV with 8 points, 32 mV with 16 (PR #1 had them halve; here they shrink more slowly);
            - 40 points along the radius are enough: with 80 the plateau moves by 0.06 mV.
        - Different from PR #1: between two teeth the potential recovers all the way to the two-phase state, so the mean of the plateau is nearer to it than to the spinodal.
        - The two tests that solve a finer mesh are marked slow.

16. **Temperature and the heat equation** (proposed Dec 28, 2026; not started, and the questions at the end are open). No heat source is written by hand: the free energy becomes a function of the temperature, one balance of energy is added, and every heat term follows from the two. Today the temperature is one number, "Reference temperature [K]", and every free energy is in units of R T with dimensionless parameters (the Gibbs energy of a reaction, β of the lattice gas, the Redlich–Kister coefficients, the gradient energy, `from_ocp(U, T)`), so with a temperature that varies every enthalpy would be zero. Steps, each stopping for review:

    - **16a. Enthalpy and entropy.** Every free energy is split into an enthalpy and an entropy, and nothing changes at the reference temperature. A reaction has Δg = Δh − T Δs, two parameters in J.mol⁻¹, so that dU/dT is derived and not given. The lattice gas and `CahnHilliard` have β = Ω / (R T), with Ω an enthalpy. `RedlichKister` has γ and ω, to be checked that they are this split. `SolvationMixture` is athermal and stays. `MeasuredMixing` takes U(y) and dU/dT(y). The heat capacity is −T ∂²ψ/∂T² and belongs with the law of mixing: one per phase, independent of the composition, to begin with.
    - **16b. Other temperatures, still uniform.** A model runs at any temperature, which is still a number. Tests: the stored solutions at the reference temperature, and the miscibility gap of `LFP_like_NET`, which closes at T = Ω / (2 R).
    - **16c. Fluxes where the temperature varies.** The force on a species is the gradient of its chemical potential at constant temperature, with a heat of transport for each mobile species, the same coefficient in the flux of heat (Onsager), zero to begin with. The diffusion potential of `TwoCarrierTransport` is a closed form that takes one temperature between its two ends, and has to be written again or its assumption stated.
    - **16d. The balance of energy.** A slot `heat=net.Fourier()` in `PhaseLaws`, and the balance of enthalpy with the temperature as its unknown, ρ c_p ∂T/∂t = −∇·q − Σ N_a·∇h_a − i·∇φ, with q + Σ (h_a + z_a F φ) N_a continuous across an interface. The Joule heat, the heat of mixing (in the particles too), the reversible and irreversible heat of the reactions, the heat of formation of the SEI and the dissipation of `ForwardOnly` are all in it.
    - **16e. The scale of the temperature.** It is stated in the representation like that of a species, for example `net.Multiscale(..., temperature=net.LocalEquilibrium())`: one temperature for the phases at a point of the macroscale, uniform in each particle, with `net.Isothermal()` for the model of today (the names are suggestions). Homogenised: the heat capacity averaged by volume, an effective conductivity by the rules of `constitutive/effective.py`, and the heat of mixing of a particle as an integral along its radius.
    - **16f. Boundaries and experiments.** An ambient temperature and a heat-transfer coefficient at the two ends of the stack, a loss through the sides for each volume (a cell loses most of its heat sideways, and the macroscale has one dimension), and the ambient temperature of an experiment. Current collectors as `net.BulkLayer` for their thermal mass, when bulk layers are built.
    - **16g. Parameters.** Entropies, heat capacities and thermal conductivities in `LGM50_NET`, `LGM50_NET_SEI` and `LFP_like_NET`, activation energies as functions for the reference diffusivities and the exchange-current densities, and the thermal names of PyBaMM in `net.dfn_parameter_values`.
    - **16h. Checks and the notebook.** Conservation of energy, d/dt ∫ ρ h = I V − the heat lost; the production of entropy as an output, never negative; PyBaMM's thermal DFN, which agrees up to the heat of mixing and the term of diffusion in the electrolyte; a notebook.

    Open questions: (1) a temperature resolved along the stack or lumped (proposed: resolved, since lumped is a reduction); (2) whether a heat capacity independent of the composition is enough to begin with (proposed: yes); (3) thermal expansion, which needs a law of mechanics other than `Incompressible` (proposed: left out); (4) the entropy of a single electrode is not measurable, so the split of the reversible heat between the electrodes needs a stated convention; (5) whether the slot for the cross-effects (Soret, Seebeck) is there from the start with zeros, or comes later.

Read, do not copy, the reference code when stuck.

## Roadmap: other chemistries and devices (written Dec 28, 2026)

An assessment of what the library needs to model cells other than lithium-ion, and devices other than batteries. It is not a list of steps and its order is not decided. The steps above come first.

**How it was judged.** From the API and from what the build refuses. Four definitions were tried: sodium-ion built, and nickel-metal hydride, dual-ion and a single-ion solid electrolyte were refused, for the reasons given below. An electrolyte with a +2 cation was refused by `SolvationMixture` before a definition could be made. No model was solved, and nothing else was tried.

**Two kinds of gap.** A gap is a *component* if it fits the current structure: a law in a slot that exists, an entry in the scale separation, or something that the API declares and the build refuses. It is *structural* if it needs something that the structure does not have.

**Components**

| Component | Where it fits | Unlocks |
| --- | --- | --- |
| The build of `BulkLayer` | geometry; declared, refused by the representation | lithium metal, half cells, anode-free cells, solid-state cells |
| Laws of mixing and of transport for N species | slots `mixing` and `transport` | the electrolytes of Li-S and lithium-air, additives, two salts |
| Salts of unequal charges | `SolvationMixture`, which refuses +2 with −1 | insertion of magnesium, zinc, calcium |
| The choice of the species that is solved for (`solve_for=`) | planned; a reaction may not use the species that balances the charge | nickel-metal hydride, dual-ion cells, a desalination battery in batch |
| A law of mixing for a phase of fixed composition | slot `mixing`; today a phase with no composition to solve for is refused | single-ion solid electrolytes, pure solids, membranes |
| Two phases of spheres in a layer | scale separation | blends, such as silicon with graphite |
| Kinetics without charge transfer, and reactions within a phase | slot `kinetics`, and the placement of a reaction | the chemistry of polysulfides, any homogeneous reaction |
| More than one effective medium in a stack | scale separation | membranes, composite solid electrolytes |
| A law of mixing for micropores that store charge | slot `mixing` | supercapacitors, lithium-ion capacitors, capacitive deionisation |

The last is an idea that has not been tried: a double layer written as a micropore phase that holds the ions and the electronic charge and is neutral as a whole, which ions enter by reactions at equilibrium. If it does not work, supercapacitors need interfaces with a state of their own, which is structural.

**Structural**

- **Solids that form and are consumed** (precipitation and dissolution): an entry in the scale separation beside `Spheres` and `Shells`, with a volume fraction and an area that change, and nucleation. Growth alone is close to `Shells`. A solid that is consumed under its deposit is harder.
- **Reactions that do not conserve volume.** The slot `volume` exists, but any law other than `VolumeConserving` makes the electrolyte flow: the pressure and the velocity become unknowns.
- **Reactions among three phases.** The definition accepts them. Where one takes place is a question for the geometry.
- **Open boundaries:** feeds, reservoirs and flow through the cell. Every model today is a closed stack between two terminals.
- **A gas phase.** A compressible law fits the slot `mechanics`; the transport of the gas and its feed are new.
- **The base class.** `net.Model` is a `pybamm.lithium_ion.BaseModel` (see "Phase 1 scope"), which is wrong for every cell below that is not lithium-ion. It did not stop the sodium-ion cell from building.

**Where each cell stands**

| Cell | Needs |
| --- | --- |
| Sodium-ion, potassium-ion | a parameter set. Hard carbon as one measured open-circuit potential; its two mechanisms need a law of mixing with two populations of sites |
| Phase-separating electrodes | step 15 |
| Lithium metal, half cells, solid-state | `BulkLayer`; the law for a fixed composition for a single-ion electrolyte |
| Nickel-metal hydride, dual-ion | `solve_for=` |
| Insertion of multivalent ions | salts of unequal charges |
| Blends | two phases of spheres in a layer |
| Supercapacitors | the law for micropores, if the idea works |
| Li-S | components (N species, lithium metal, kinetics without charge) and solids that form and are consumed |
| Lithium-air | components (N species, lithium metal) and a boundary that is open to oxygen. The film of Li2O2 may reuse `Shells` and `ForwardOnly` |
| Lead acid | none of the components and three of the structural pieces: solids that form and are consumed, reactions among three phases, and flow. Its electrolyte is binary and it has no microscale |

**Devices that do not store energy**, in brief:

- A desalination battery in batch is the dual-ion cell.
- Capacitive deionisation follows supercapacitors, with flow for continuous operation.
- Electrodialysis, redox flow batteries and continuous desalination: components (membranes, N species) and open boundaries with flow.
- Fuel cells and electrolysers: the same and a gas phase.
- Perovskite cells and other mixed conductors: `BulkLayer` and Poisson's equation in the slot `charge`.
- Reverse osmosis is outside the shape of the library: it has no electrodes and is driven by a pressure.

The actions are listed in issue #5 of the repository, to be split into issues.

## Open questions

- **Decided:** PyBaMM 26.12 onwards, with whichever Python versions that release supports.
- **Decided:** project-specific for now. Repository `pybamm-net` in the `mmsg-warwick` organisation.
- **Decided (Dec 11, 2026):** the library is `pybamm-net` (import `pybamm_net`), renamed from `homogenised-sei` after step 12: its scope is NET models, not one model of the SEI. The paper code keeps its package name, `homogenised_sei_pybamm`.
- **Decided:** sign convention as in the SEI 2 paper (anodic-positive, normal from active material to electrolyte).
- **Decided:** licence BSD-3.
- **Decided:** the `Gamma_e` discrepancy in `fixed_sei` (lines 147–149, used at lines 457 and 478) is a bug. The correct form is the papers' Γ\_e = 1 + 2κy/(1−2y) (SEI 2 Eq. 14, SEI 1 Eq. 48), as in the NET repo. Do not reuse the `fixed_sei` version; add a unit test checking Γ = y·df/dy by automatic differentiation.
- **Decided:** numerics for the y→0,1 and solvent-exhaustion singularities: bounded variables for now, declared with PyBaMM variable bounds, behind one interface in the constitutive layer so a change of variables can be added later if needed. **Checked:** no PyBaMM 26.12 time integrator enforces the bounds, so events stop the solve. They fire a margin inside the domain (1e-6 by default; stopping exactly on the bound failed in the solver for a third of the cases tried) and must also watch extrapolated surface values.
- **Decided (Dec 10, 2026):** the route above; NET parameter names for the library; experiments are critical; IDAKLUSolver.

## References

- Manmi, Pohl, Landstorfer, Brosa Planella, *A Homogenised Model for SEI Growth in Porous Electrodes* (SEI 2).
- Manmi, Pohl, Landstorfer, Brosa Planella, *A Homogenised Model for SEI Growth in Porous Electrodes: the Full System for Spherical Particles, its Parameters, and its Implementation in PyBaMM* (working title; `docs/refs/full_system_sei/main.tex`).
- Pohl et al., SEI 1 (planar OCV model with generalised mixing functions).
- `mmsg-warwick/parametrisation-NET`, branch `kawa_clean`.
- `mmsg-warwick/fixed_sei`.
- `full_system_sei` (paper repository: `main.tex` and `codes/`).
- PyBaMM documentation (models, geometry, submesh, spatial methods, entry points).
