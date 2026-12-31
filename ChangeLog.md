
Different versions of mealpy in terms of passing hyperparameters. So please careful check your version before
  using this library. (All releases can be found here: [Link](https://pypi.org/project/mealpy/#history))
  * mealpy < 1.0.5
  * 1.1.0 < mealpy < 1.2.2
  * 2.0.0 <= mealpy <= 2.1.2
  * mealpy == 2.2.0 
  * mealpy == 2.3.0 
  * 2.4.0 <= mealpy <= 2.4.2 (From this version, algorithms can solve discrete problem)
  * mealpy >= 2.5.1 <= 2.5.4 (Define model 1 time, solve multiple problems)
  * mealpy >= 3.0.0 (Everything is wrapped inside class and object)



# Version 3.2.0 (2026-12-31)

MEALPY adds 94 optimizers in five families, bringing the total to 400 across 11 families.
The class links below open runnable examples. The [README table](README.md#new-in-320)
also links to the research behind each algorithm.

## New optimizers

### Evolutionary (56)

| Optimizer class | Algorithm |
| --- | --- |
| [`AEMNA.OriginalAEMNA`](examples/optimizers/run_aemna_example.py) | Adaptive Estimation of Multivariate Normal Algorithm |
| [`ASGA.OriginalASGA`](examples/optimizers/run_asga_example.py) | Active Subspace Genetic Algorithm |
| [`BSPGA.OriginalBSPGA`](examples/optimizers/run_bspga_example.py) | Binary Space Partition Tree Genetic Algorithm |
| [`CCMAES2009.OriginalCCMAES2009`](examples/optimizers/run_ccmaes2009_example.py) | Cholesky Covariance Matrix Adaptation Evolution Strategy (2009) |
| [`CCMAES2016.OriginalCCMAES2016`](examples/optimizers/run_ccmaes2016_example.py) | Cholesky Covariance Matrix Adaptation Evolution Strategy (2016) |
| [`COCMA.OriginalCOCMA`](examples/optimizers/run_cocma_example.py) | Cooperative Coevolutionary Covariance Matrix Adaptation |
| [`CoDE.OriginalCoDE`](examples/optimizers/run_code_example.py) | Composite Differential Evolution |
| [`COEA.OriginalCOEA`](examples/optimizers/run_coea_example.py) | Cooperative Coevolutionary Algorithm |
| [`COSYNE.OriginalCOSYNE`](examples/optimizers/run_cosyne_example.py) | Cooperative Synapse Neuroevolution |
| [`CSAES.OriginalCSAES`](examples/optimizers/run_csaes_example.py) | Cumulative Step-Size Adaptation Evolution Strategy |
| [`DDCMA.OriginalDDCMA`](examples/optimizers/run_ddcma_example.py) | Diagonal Decoding Covariance Matrix Adaptation |
| [`DSAES.OriginalDSAES`](examples/optimizers/run_dsaes_example.py) | Derandomized Self-Adaptive Evolution Strategy |
| [`EMNA.OriginalEMNA`](examples/optimizers/run_emna_example.py) | Estimation of Multivariate Normal Algorithm |
| [`ENES.OriginalENES`](examples/optimizers/run_enes_example.py) | Exact Natural Evolution Strategy |
| [`EnMODE.OriginalEnMODE`](examples/optimizers/run_enmode_example.py) | Multi-operator Differential Evolution for Constrained Optimization |
| [`FCMAES.OriginalFCMAES`](examples/optimizers/run_fcmaes_example.py) | Fast Covariance Matrix Adaptation Evolution Strategy |
| [`FEP.OriginalFEP`](examples/optimizers/run_fep_example.py) | Fast Evolutionary Programming |
| [`FMAES.OriginalFMAES`](examples/optimizers/run_fmaes_example.py) | Fast Matrix Adaptation Evolution Strategy |
| [`FROFI.OriginalFROFI`](examples/optimizers/run_frofi_example.py) | Feasibility Rule with Objective Function Information |
| [`G3PCX.OriginalG3PCX`](examples/optimizers/run_g3pcx_example.py) | Generalized Generation Gap with Parent-Centric Crossover |
| [`GENITOR.OriginalGENITOR`](examples/optimizers/run_genitor_example.py) | Genitor Steady-State Genetic Algorithm |
| [`GL25.OriginalGL25`](examples/optimizers/run_gl25_example.py) | Global and Local Real-Coded Genetic Algorithm |
| [`HCC.OriginalHCC`](examples/optimizers/run_hcc_example.py) | Hierarchical Cooperative Coevolution |
| [`L2SMEA.OriginalL2SMEA`](examples/optimizers/run_l2smea_example.py) | Linear Subspace Surrogate Modeling Assisted Evolutionary Algorithm |
| [`LEP.OriginalLEP`](examples/optimizers/run_lep_example.py) | Lévy Evolutionary Programming |
| [`LMCMA.OriginalLMCMA`](examples/optimizers/run_lmcma_example.py) | Limited-Memory Covariance Matrix Adaptation |
| [`LMCMAES.OriginalLMCMAES`](examples/optimizers/run_lmcmaes_example.py) | Limited-Memory Covariance Matrix Adaptation Evolution Strategy |
| [`LMMAES.OriginalLMMAES`](examples/optimizers/run_lmmaes_example.py) | Limited-Memory Matrix Adaptation Evolution Strategy |
| [`MAES.OriginalMAES`](examples/optimizers/run_maes_example.py) | Matrix Adaptation Evolution Strategy |
| [`MFEA.OriginalMFEA`](examples/optimizers/run_mfea_example.py) | Multifactorial Evolutionary Algorithm |
| [`MFEA.OriginalMFEAII`](examples/optimizers/run_mfeaii_example.py) | Multifactorial Evolutionary Algorithm II |
| [`MMES.OriginalMMES`](examples/optimizers/run_mmes_example.py) | Mixture Model-based Evolution Strategy |
| [`ONES.OriginalONES`](examples/optimizers/run_ones_example.py) | Original Natural Evolution Strategy |
| [`OPOA2010.OriginalOPOA2010`](examples/optimizers/run_opoa2010_example.py) | Active (1+1) Covariance Matrix Adaptation Evolution Strategy (2010) |
| [`OPOA2015.OriginalOPOA2015`](examples/optimizers/run_opoa2015_example.py) | Active (1+1) Covariance Matrix Adaptation Evolution Strategy (2015) |
| [`OPOC2006.OriginalOPOC2006`](examples/optimizers/run_opoc2006_example.py) | (1+1) Cholesky Covariance Matrix Adaptation Evolution Strategy (2006) |
| [`OPOC2009.OriginalOPOC2009`](examples/optimizers/run_opoc2009_example.py) | (1+1) Cholesky Covariance Matrix Adaptation Evolution Strategy (2009) |
| [`R1ES.OriginalR1ES`](examples/optimizers/run_r1es_example.py) | Rank-One Evolution Strategy |
| [`R1NES.OriginalR1NES`](examples/optimizers/run_r1nes_example.py) | Rank-One Natural Evolution Strategies |
| [`REMNA.OriginalREMNA`](examples/optimizers/run_remna_example.py) | Reweighted Estimation of Multivariate Normal Algorithm |
| [`RES.OriginalRES`](examples/optimizers/run_res_example.py) | Rechenberg (1+1) Evolution Strategy |
| [`RMES.OriginalRMES`](examples/optimizers/run_rmes_example.py) | Rank-M Evolution Strategy |
| [`RPEDA.OriginalRPEDA`](examples/optimizers/run_rpeda_example.py) | Random Projection Estimation of Distribution Algorithm |
| [`SACCEAMII.OriginalSACCEAMII`](examples/optimizers/run_sacceamii_example.py) | Surrogate-Assisted Cooperative Co-Evolutionary Algorithm of Minamo II |
| [`SADESammon.OriginalSADESammon`](examples/optimizers/run_sadesammon_example.py) | Sammon Mapping Assisted Differential Evolution |
| [`SAES.OriginalSAES`](examples/optimizers/run_saes_example.py) | Self-Adaptive Evolution Strategy |
| [`SAMAES.OriginalSAMAES`](examples/optimizers/run_samaes_example.py) | Self-Adaptive Matrix Adaptation Evolution Strategy |
| [`SEPCMAES.OriginalSEPCMAES`](examples/optimizers/run_sepcmaes_example.py) | Separable Covariance Matrix Adaptation Evolution Strategy |
| [`SGES.OriginalSGES`](examples/optimizers/run_sges_example.py) | Search Gradient-based Evolution Strategy |
| [`SNES.OriginalSNES`](examples/optimizers/run_snes_example.py) | Separable Natural Evolution Strategies |
| [`SSAES.OriginalSSAES`](examples/optimizers/run_ssaes_example.py) | Schwefel Self-Adaptive Evolution Strategy |
| [`TDE.OriginalTDE`](examples/optimizers/run_tde_example.py) | Trigonometric Differential Evolution |
| [`UMDA.OriginalUMDA`](examples/optimizers/run_umda_example.py) | Univariate Marginal Distribution Algorithm |
| [`VDCMA.OriginalVDCMA`](examples/optimizers/run_vdcma_example.py) | Vector-Diagonal Covariance Matrix Adaptation |
| [`VKDCMA.OriginalVKDCMA`](examples/optimizers/run_vkdcma_example.py) | Adaptive Low-Rank Projection Covariance Matrix Adaptation |
| [`XNES.OriginalXNES`](examples/optimizers/run_xnes_example.py) | Exponential Natural Evolution Strategies |

### Mathematics (22)

| Optimizer class | Algorithm |
| --- | --- |
| [`Adam.OriginalAdam`](examples/optimizers/run_adam_example.py) | Adaptive Moment Estimation |
| [`ARHC.OriginalARHC`](examples/optimizers/run_arhc_example.py) | Annealed Random Hill Climber |
| [`BernoulliSmoothing.OriginalBernoulliSmoothing`](examples/optimizers/run_bernoullismoothing_example.py) | Bernoulli Smoothing |
| [`BFGS.OriginalBFGS`](examples/optimizers/run_bfgs_example.py) | Broyden-Fletcher-Goldfarb-Shanno |
| [`CoordinateSearch.OriginalCoordinateSearch`](examples/optimizers/run_coordinatesearch_example.py) | Coordinate Search |
| [`DCEM.OriginalDCEM`](examples/optimizers/run_dcem_example.py) | Differentiable Cross-Entropy Method |
| [`DSCEM.OriginalDSCEM`](examples/optimizers/run_dscem_example.py) | Dynamic Smoothing Cross-Entropy Method |
| [`EfficientGO.OriginalEfficientGO`](examples/optimizers/run_efficientgo_example.py) | Efficient Global Optimization |
| [`FRCG.OriginalFRCG`](examples/optimizers/run_frcg_example.py) | Fletcher-Reeves Conjugate Gradient |
| [`GaussianSmoothing.OriginalGaussianSmoothing`](examples/optimizers/run_gaussiansmoothing_example.py) | Gaussian Smoothing |
| [`GeneralizedPS.OriginalGeneralizedPS`](examples/optimizers/run_generalizedps_example.py) | Generalized Pattern Search |
| [`HookeJeeves.OriginalHookeJeeves`](examples/optimizers/run_hookejeeves_example.py) | Hooke-Jeeves Pattern Search |
| [`LaMCTS.OriginalLaMCTS`](examples/optimizers/run_lamcts_example.py) | Latent Action Monte Carlo Tree Search |
| [`MRAS.OriginalMRAS`](examples/optimizers/run_mras_example.py) | Model Reference Adaptive Search |
| [`NelderMead.OriginalNelderMead`](examples/optimizers/run_neldermead_example.py) | Nelder-Mead Simplex Method |
| [`Powell.OriginalPowell`](examples/optimizers/run_powell_example.py) | Powell Direction Set Method |
| [`PRS.OriginalPRS`](examples/optimizers/run_prs_example.py) | Pure Random Search |
| [`RHC.OriginalRHC`](examples/optimizers/run_rhc_example.py) | Random Hill Climber |
| [`RMSProp.OriginalRMSProp`](examples/optimizers/run_rmsprop_example.py) | Root Mean Square Propagation |
| [`SD.OriginalSD`](examples/optimizers/run_sd_example.py) | Steepest Descent |
| [`SQP.OriginalSQP`](examples/optimizers/run_sqp_example.py) | Sequential Quadratic Programming |
| [`SRS.OriginalSRS`](examples/optimizers/run_srs_example.py) | Simple Random Search |

### Physics (3)

| Optimizer class | Algorithm |
| --- | --- |
| [`CoranaSA.OriginalCoranaSA`](examples/optimizers/run_coranasa_example.py) | Corana Simulated Annealing |
| [`ESA.OriginalESA`](examples/optimizers/run_esa_example.py) | Enhanced Simulated Annealing |
| [`NSA.OriginalNSA`](examples/optimizers/run_nsa_example.py) | Noisy Simulated Annealing |

### SOTA (4)

| Optimizer class | Algorithm |
| --- | --- |
| [`AGSK.OriginalAGSK`](examples/optimizers/run_agsk_example.py) | Adaptive Gaining-Sharing Knowledge |
| [`COLSHADE.OriginalCOLSHADE`](examples/optimizers/run_colshade_example.py) | Constrained Success-History Adaptive Differential Evolution with Linear Population Size Reduction with Adaptive Lévy Flights |
| [`EsCMAgES.OriginalEsCMAgES`](examples/optimizers/run_escmages_example.py) | Epsilon-Constrained Separable Covariance Matrix Adaptation Evolution Strategy with Gradient Repair |
| [`J2020.OriginalJ2020`](examples/optimizers/run_j2020_example.py) | Self-Adaptive Differential Evolution with Crowding (j2020) |

### Swarm (9)

| Optimizer class | Algorithm |
| --- | --- |
| [`ACO.OriginalACO`](examples/optimizers/run_aco_example.py) | Ant Colony Optimization |
| [`CCPSO2.OriginalCCPSO2`](examples/optimizers/run_ccpso2_example.py) | Cooperatively Coevolving Particle Swarm Optimizer 2 |
| [`CPSO.OriginalCPSO`](examples/optimizers/run_cpso_example.py) | Cooperative Particle Swarm Optimization |
| [`GPSO.OriginalGPSO`](examples/optimizers/run_gpso_example.py) | Gradient-based Particle Swarm Optimization |
| [`IPSO.OriginalIPSO`](examples/optimizers/run_ipso_example.py) | Incremental Particle Swarm Optimization |
| [`OFA.OriginalOFA`](examples/optimizers/run_ofa_example.py) | Optimal Foraging Algorithm |
| [`SACOSO.OriginalSACOSO`](examples/optimizers/run_sacoso_example.py) | Surrogate-Assisted Cooperative Swarm Optimization |
| [`SAMSO.OriginalSAMSO`](examples/optimizers/run_samso_example.py) | Surrogate-Assisted Multiswarm Optimization |
| [`SPSOL.OriginalSPSOL`](examples/optimizers/run_spsol_example.py) | Local Ring Particle Swarm Optimization |

## Interfaces

+ All five new CEC 2020 optimizers support partial generations under a `max_fe` budget.
  COLSHADE, EnMODE and EsCMAgES accept signed equalities via `equality_constraints(x)` alongside
  `constraints(x)` for inequalities. They keep the objective and the final violation separate.
+ The new MFEA optimizers accept a list of problems and return a list of best agents in task order.
  The existing `Multitask` experiment runner is unchanged.
+ FROFI and SQP accept `constraints(x)` with feasible residuals at or below zero. The returned agent exposes
  `residuals` and `violation` separately from the original objective.
+ Numerical methods and GPSO support `gradient(x)` and count finite-difference objective calls when omitted.
  SQP also supports `jacobian(x)` for its constraints.
+ The six surrogate-assisted optimizers keep true evaluations in `archive` and honor `max_fe` during infill.
  No new runtime dependencies are required.

## Bug fixes and compatibility

+ `Tuner` selects the highest mean for maximization and the lowest mean for minimization.
  A smaller standard deviation breaks ties in either direction.
+ `FloatVar` and `IntegerVar` reject empty, reversed and non-finite numeric bounds at construction.
  Fixed dimensions with equal lower and upper bounds remain supported.
+ `Problem.encode_solution` checks the encoded width of each variable before combining them.
  Decoding and correction expect a flat vector with exactly `n_dims` entries.
+ `Agent` equality and hashing now use exact coordinates and shape. Use
  `np.allclose(a.solution, b.solution)` for approximate comparisons of same-shaped arrays.
  Duplicate agents copy evaluated targets independently.
+ Population selection ranks NaN scores last for both directions. A valid score can replace
  an initial NaN. Several optimizers now account for maximization in their update equations.
+ EHO and both BSO variants keep all agents when population size is uneven across groups.
  ICA keeps the surviving countries during competition. TWO assigns equal weights to tied teams.
+ CSO seeking changes at least one dimension and supports small tournaments. BFO preserves
  fractional step sizes, EP resets wins each generation, and FA selects from all fireworks.
  HBO uses one cycle for runs shorter than 25 epochs.
+ IMODE credits the mutation operator that generated each trial and wraps exponential crossover
  at the last coordinate. ASO handles coincident atoms and RIME handles zero fitness.
+ MA, BFO, OppoTWO, HGSO and COA preserve odd population sizes. BSA updates personal bests
  after selection. Roulette selection handles infinite penalties and both objective directions.

# Version 3.1.0

MEALPY 3.1.0 expands the optimizer catalog and improves evaluation accuracy, reproducibility, and discrete optimization.

## 🚀 New optimizers

+ **Bio-inspired** — Artificial Algae Algorithm (`AAA`), Animated Oat Optimization (`AOO`), Artificial Protozoa Optimizer (`APO`), Enzyme Action Optimizer (`EAO`), Secretary Bird Optimization Algorithm (`SBOA`), Starfish Optimization Algorithm (`StarfishOA`), and Tree Seed Algorithm (`TSeedA`).
+ **Chemistry** — Coordination Core-Ligand Collaborative Optimizer (`CLCO`).
+ **Evolutionary** — Black Widow Optimization Algorithm (`BWOA`) and Multi-population based Differential Evolution (`MDE`). `OriginalMDE` follows the paper and `DevMDE` follows the author's MATLAB implementation (#286).
+ **Game** — Tianji's Horse Racing Optimization (`THRO`).
+ **Human** — Cultural History Optimization Algorithm (`CHOA`), Dream Optimization Algorithm (`DOA`), Divine Religions Algorithm (`DRA`), Incomprehensible but Intelligible-in-time Logics Algorithm (`ILA`), Market Game Optimization Algorithm (`MGOA`), and Political Optimizer (`PO`).
+ **Mathematics** — Farthest Better or Nearest Worse Optimizer (`FNO`), Geometric Mean Optimizer (`GMO`), and Quadratic Interpolation Optimization (`QIO`).
+ **Physics** — Cosmic Evolution Optimization (`CEO`), Flow Direction Algorithm (`FDA`), General Relativity Search Algorithm (`GRSA`), Kirchhoff's Law Algorithm (`KLA`), Kepler Optimization Algorithm (`KOA`), Light Spectrum Optimizer (`LSO`), Mirage Search Optimization (`MSO`), Stellar Oscillation Optimizer (`SOO`), and Schrödinger Optimizer (`SRA`).
+ **Swarm** — Artificial Hummingbird Algorithm (`AHA`), Archerfish Hunting Optimizer (`AHO`), Beluga Whale Optimization (`BWO`), Cuckoo Catfish Optimizer (`CCO`), Catch Fish Optimization Algorithm (`CFOA`), Cheetah Optimizer (`CO`), Chimp Optimization Algorithm (`ChOA`), Chameleon Swarm Algorithm (`ChameleonSA`), Competitive Swarm Optimizer (`CompSO`), Crayfish Optimization Algorithm (`CrayfishOA`), Dung Beetle Optimization (`DBO`), Dove Swarm Optimization (`DSO`), Dandelion Optimizer (`DandelionO`), Electric Eel Foraging Optimization (`EEFO`), Eel and Grouper Optimizer (`EGO`), Fire Hawk Optimization (`FHO`), Gekko Japonicus Algorithm (`GJA`), Glider Snake Optimizer (`GSO`), Hippopotamus Optimization (`HO`), Musk Ox Optimizer (`MO`), Mantis Shrimp Optimization Algorithm (`MShOA`), Narwhal Optimization Algorithm and Narwhal Optimization (`NWOA` and `NO`), Orca Optimization Algorithm and Orca Predation Algorithm (`ORCA`), Owl Search Algorithm (`OSA`), Red Fox Optimization (`RFO`), Reptile Search Algorithm (`RSA`), Superb Fairy-wren Optimization Algorithm (`SFOA`), and White Shark Optimizer (`WSO`).
+ **New variants** — `DevGWO`, `MLFA_GD`, `QDPSO`, `DevWOA`, `OriginalWOAmM`, and `DevWOAmM`. `ChameleonSA` and `MShOA` also include improved or developed variants.

## 🔄 Optimizer updates and compatibility

+ `OriginalSHADE` and `OriginalL_SHADE` now follow their respective papers. Choose `DevSHADE` or
  `DevL_SHADE` to reproduce the previous MEALPY variants. `L_SHADE` is a deprecated alias for `DevL_SHADE`.
+ `OriginalWOA` now computes updates across dimensions and follows the original update rule without greedy selection.
+ `OriginalSSpiderA` is now `DevSSpiderA`, and `DevTLO` is now `ETLBO`.
+ The optimizer helpers for best, worst, and sorted agents return population indices alongside their results. Update callers to unpack both values.

## ⚙️ Framework and utilities

+ Fix duplicate agents and missing function evaluation counts during parallel population initialization (#288).
+ Start the function evaluation counter at zero and reset it for every solve. Problem construction no longer evaluates the objective (#289).
+ Fix missing custom agent properties when passing `starting_solutions` to `solve()` in `swarm`, `thread`, and `process` modes.
  + **For custom optimizers, keep the default `generate_agent()` whenever possible.** Override either or both of the following methods.
    + Use `generate_empty_agent(self, solution=None)` to initialize properties that do not require fitness, such as velocity.
      Use the supplied solution when present and generate a random one only when `solution is None`.
    + Use `_finalize_agent(self, agent)` for properties that depend on `agent.target`.
      For example, set `agent.local_target = agent.target.copy()` and return `agent`.
  + With the default `generate_agent()`, MEALPY calls `_finalize_agent()` once per agent after evaluating its initial position,
    whether generated randomly or supplied through `starting_solutions`. Do not call it a second time.
  + Override `generate_agent()` only if you need a custom evaluation sequence. This makes population initialization
    sequential even in `thread` and `process` modes. If you bypass `super().generate_agent()`, use `self.get_target()`
    to count evaluations and return `self._finalize_agent(agent)` after setting `agent.target`.
  + Override `generate_population()` only if your algorithm requires a custom population initialization strategy.
+ Fix skipped parameter validation and stale derived values in `Tuner` and `Optimizer.set_parameters()`.
  + Both paths apply updates to the original constructor inputs and run the optimizer's constructor again.
    This preserves dependent defaults and validates related parameters together before evaluating the objective.
  + `Tuner` uses the supplied optimizer as a template and starts each trial with fresh state.
    `best_algorithm` returns a fresh optimizer with the best settings. After `resolve()`, use `tuner.algorithm` to inspect the fitted optimizer.
  + A successful nonempty dictionary update to `set_parameters()` keeps the optimizer's identity and resets its run state,
    including the population, history and evaluation count. A failed update leaves the optimizer unchanged.
  + Custom optimizers should register tunable constructor arguments with `set_parameters([...])` and validate them in `__init__()`.
+ Preserve names assigned through `optimizer.name` when `set_parameters()`, `Tuner` or `Multitask` rebuilds an optimizer.
  This keeps separately named configurations of the same algorithm in distinct result files.
+ Fix state leaking between `Multitask` trials and problems.
  + Each trial starts from the optimizer's constructor settings, including updates made through `set_parameters()`.
    The supplied optimizer keeps its original state. Use the exported files for fitness and convergence results.
  + Sequential trials now leave the caller's problem dictionary, seed and bounds unchanged and use independent stopping criteria.
  + `n_jobs=1` runs sequentially, as documented.
  + `modes` and `terminations` accept one setting for all runs, one per optimizer, one per problem, or one per pair.
    For pairwise settings, pass a matrix with one row per optimizer or a flat list in row order.
    When the counts match, a flat list of that length applies per optimizer.
+ Fix state leaking between direct calls to `solve()` on the same optimizer.
  + `SAP_DE` restores the configured population size before validating `starting_solutions`.
  + `ABFO` computes step sizes from the current bounds and keeps `C_s` and `C_e` as scalar hyperparameters.
    `OriginalDBO` rebuilds its previous positions from the current initial population.
  + `OriginalBeesA`, `ProbBeesA` and `OriginalOrcaOA` reset their search radii for each run.
    `OriginalL_SHADE` uses only the current run's evaluation budget for population reduction.
  + `solve()` clears stale worker counts and preserves the caller's problem dictionary, its bounds and the supplied starting positions.
  + **For custom optimizers**, keep hyperparameters in `__init__()` and reset run-specific values in `initialize_variables()`.
    This hook runs before MEALPY checks `starting_solutions`. For state that depends on the initial population,
    override `initialization()` and call `super().initialization()` before reading `self.pop`.
+ Fix `ParameterGrid` indexing on NumPy 2 and match the iteration order (#287).
+ Fix negative indexing across `ParameterGrid` sub-grids and raise `IndexError` for indices below `-len(grid)`.
+ Fix `Tuner.execute(n_jobs=1)` to run trials sequentially as documented (PR #298).
+ Fix nested `Termination` criteria and logging options. Direct arguments override dictionary values, including
  `None` to disable a criterion. Stopping messages use the configured termination logger, and termination
  loggers with different destinations keep separate handlers (PR #295).
+ Validate the number of weights in `Target` and `Target.calculate_fitness()` after flattening array-like weights
  (PR #296). Both accept default weights of one and broadcast scalar weights, including zero-dimensional NumPy arrays.
  Recalculating fitness also updates the stored weights so copies retain the same fitness.
+ Preserve every variable when decoding bounds with repeated names. The first occurrence keeps its name and later
  occurrences receive unique suffixes without renaming caller-owned variables or replacing explicitly supplied names.
  The static decoder applies the same rules to both sequences and iterators (#297).

## 🎲 Reproducibility

+ Fix `OriginalPSS` sampling. Latin hypercube sampling now uses the generator seeded by `solve(seed=...)`.
  Monte Carlo sampling now returns the requested population size and number of dimensions.
+ Fix seeded runs of `DE.JADE`, `SHADE.DevSHADE`, `SHADE.DevL_SHADE` (including the deprecated `SHADE.L_SHADE` alias)
  and `LSHADEcnEpSin.OriginalLSHADEcnEpSin`. Their SciPy draws now use the optimizer's generator and leave NumPy's global state untouched.
+ Give the optimizer and each variable in `Problem.bounds` separate random streams. Variables with identical limits no longer
  repeat the same draws. Reusing the same seed and ordered bounds reproduces the streams, including after `Problem.set_seed()`.
  The first variable retains its previous stream, but seeded optimization results can differ from earlier versions.

## 🧩 Decision variables

+ Fix `TransferBinaryVar` and `TransferBoolVar`.
  + Both classes honor `lb` (default `-8`) when bounding transfer inputs (PR #292). This can change seeded results.
  + `decode()` now reads the sampled 0/1 mask as integers or booleans without drawing new random numbers.
    Repeated calls to `Problem.decode_solution()` preserve the feature subset used to compute fitness.
  + Passing nonbinary values to `decode()` raises `ValueError`. For continuous positions, call `correct()` or
    `Problem.correct_solution()` once before decoding. Solutions returned by `solve()` are already encoded.
  + Add a feature selection example using PSO and a linear SVM in `examples/applications/sklearn/feature_selection.py`.
+ Fix encoding and decoding of discrete variables.
  + `PermutationVar` preserves valid encoded orders, including starting solutions. Continuous keys are sorted once
    with ties resolved in input order. Duplicate labels in `valid_set` now raise `ValueError`.
  + `LabelEncoder` distinguishes labels such as `False`, `0` and `0.0` and matches NumPy scalars to their Python equivalents.
    `StringVar` and `CategoricalVar` use distinct labels for bounds and sampling, and accept a scalar for one variable.
  + `SequenceVar` treats sets as unordered when `return_type=set`, preserves list and tuple order, and generates
    values of the requested type. Equivalent sequences share one code.
  + Existing encoded labels and seeded runs can change for affected problems. Re-encode saved solutions from
    their original labels before reusing them.

## 🐛 Optimizer fixes

+ Fix mismatches between stored solutions and fitness in 16 optimizers. Results can change even with the same seed.
  + `OriginalAAA`, `SingleGA`, `OriginalBeesA`, `ProbBeesA`, `OriginalHBO`, `OriginalICA` and `OriginalTHRO` now
    update trial positions without modifying parents or previously saved solutions.
  + `OriginalSBO` retains each new solution with its own target. `OriginalTSeedA`, `OriginalWHO` and `OriginalArchOA`
    store and evaluate the same corrected position. `OriginalTSeedA` also handles trees that produce a single seed.
  + `OppoTWO` and `LevyTWO` keep the original teams intact during selection and evaluate corrected trial positions.
    `LevyTWO` applies Levy flights to the selected teams.
  + `OriginalFOA`, `DevFOA` and `WhaleFOA` transform random and trial positions into smell values once and
    preserve encoded `starting_solutions` supplied to `solve()`.
+ `Agent.copy()` isolates mutable state, including the solution, target, and custom properties (#291).
+ Fix GA mutation so inversion and scramble sort their cut points and offspring updates preserve their parents (#290, #294).
+ Fix `OriginalGA` evolution, preserve small and odd population sizes, and handle low-dimensional crossover and roulette selection with only one positive weight (#294).
+ Fix population evaluation in `swarm`, `thread` and `process` modes for two optimizers.
  + `OriginalSOO` evaluates each stage separately, avoiding duplicate evaluations and mismatched population sizes.
  + `DevSSpiderA` evaluates all trial positions before selection and updates vibration intensity for accepted moves.
+ Fix crossover for low-dimensional problems.
  + `OriginalCRO` and `OCRO` inherit a single coordinate from a randomly chosen parent in one dimension.
  + `ImprovedNMRA` copies at least one coordinate from its partner, including in one and two dimensions.
  + `OriginalSSpiderO` uses the two internal cuts in three dimensions and a single split in one or two dimensions
    when segment crossover is requested.
+ `OriginalGSKA` and `DevGSKA` now require `0 < pb < 0.5` so the middle group has a positive share.
  If rounding or excluding the current individual leaves a group empty, the remaining ranks are split into
  three nonempty groups. This also supports `pop_size=10` with the default `pb=0.1`.
+ Fix exceptions in five optimizers. Seeded results can change for affected runs.
  + `ABFO` restores the population size after removing duplicate solutions, including when the search space is smaller
    than the population. Zero total fitness and `N_adapt=0` no longer cause division by zero.
  + `OriginalAOO` draws one Lévy step per agent and dimension, and uses valid displacement ranges for negative upper bounds.
  + `OriginalEVO` applies fractional updates in floating point before correcting discrete trial solutions.
  + `OriginalNRO` uses each coordinate's Lévy step when updating the ion and retains fractional steps until correction.
  + `OriginalTS` retains its current evaluated solution when all moves are filtered out. Optimizer history reports
    zero exploration when population diversity is zero throughout the run.
+ Fix `OriginalDOA` to use each dimension's bounds during exploitation, preventing `IndexError` when the population exceeds the number of dimensions (#285).
+ Fix `OriginalDOA` exploitation for one-dimensional problems.
+ Restore full fuzzy membership at the first and last iteration boundaries so `FuzzyGWO` uses the intended
  leader weights in the final epoch for both pyramid types (PR #299).
+ Fix bug division by 0 in `levy` function.
+ Fix error in `OriginalBBOA` evolve function.
+ Fix bug in `BCO` and `EOA` optimizers.
+ Update `levy-flight` in `Moth Search Algorithm (MSA)`
+ Fix bug `#281` in `OriginalGWO`.
+ Fix bug `#280` in `WSO`.
+ Fix bug `#279` in `HBA`.
+ Fix bug `#278` in `FLA`.
+ Fix bug `#282` in `DE`.

## 📚 Documentation, testing, and Python support

+ Document all 306 public optimizer classes across 11 families. CI builds Sphinx with warnings treated as errors and checks each class against the generated API inventory.
+ Refresh runnable examples and notebooks with current APIs, problem explanations, and reproducible settings where applicable. Correct the scheduling and routing constraints and keep held-out test data out of model tuning.
+ Consolidate optimizer smoke tests and retain focused regression tests in their algorithm families. Add a developer test guide.
+ Show progress via `tqdm` when `log_to` is set to a destination other than the console or when console logging is disabled.
+ Support Python 3.8 and later and test all versions from 3.8 through 3.15 in CI. The Python 3.8 and 3.9 jobs use Ubuntu 24.04.

[Full comparison with v3.0.3](https://github.com/thieu1995/mealpy/compare/v3.0.3...v3.1.0)

---

# Version 3.0.3

## General Updates
- Updated project configuration files: `setup.py`, `requirements.txt`, and `MANIFEST.in`.
- Restructured `README` for better clarity.
- Updated `examples` and `docs` with new usage guides.
- Changed license from **GPL GNU v3** to **MIT**.

## Bug Fixes
- Fixed `n_workers` bug in the `Optimizer` class.
- Fixed bug in parallel mode when passing `starting_positions` in `Optimizer`.
- Fixed incorrect handling of `fitness` as `position` in `AO` class.

## New Features

### 1. New Algorithm Categories
- **`sota_based` group**: A new category for state-of-the-art algorithms from CEC competitions.
  - Added **`LSHADEcnEpSin`** (`OriginalLSHADEcnEpSin` class).
  - Added **`IMOTE`** (`OriginalIMOTE` class).

### 2. New Modules
- Added **`chaotic`** module.
- Added **`fuzzy`** module.

### 3. Swarm-Based Algorithms
- **Grey Wolf Optimizer (GWO) module**: Added multiple variants:
  - `GWO_WOA`, `IGWO`, `ChaoticGWO`, `FuzzyGWO`, `IncrementalGWO`, `ExGWO`,
    `DS_GWO`, `IOBL_GWO`, `OGWO`, `ER_GWO`, `CG_GWO`.
- **Aquila Optimizer (AO) module**:
  - Added **Adaptive Aquila Optimizer (AAO)**.
- Added new standalone algorithms:
  - **Emperor Penguins Colony (EPC)**.
  - **Spider Monkey Optimization (SMO)**.
  - **Squirrel Search Algorithm (SquirrelSA)**.
  - **Fitness Dependent Optimizer (FDO)** (`FDO` module).

### 4. Physics-Based Algorithms
- Added **Electrical Storm Optimization (ESO)** module with `OriginalESO` class.

#### 5. Human-Based Algorithms
- Added **Ali Baba and the Forty Thieves (AFT)** (`AFT` module).
- Added **Child Drawing Development Optimization (CCDO)** (`CCDO` module).


✅ This release focuses on:
- Expanding algorithm coverage (swarm-based, physics-based, human-based, and sota-based groups).
- Improving documentation and examples.
- Fixing critical bugs in the optimizer core.
- Transitioning license to MIT for broader usage.


---


# Version 3.0.2

+ Fix bug infinite loop in `JADE`, `OriginalSHADE`, and `L_SHADE` optimizers.
+ Fig bug check input conditions in `Validator` class.
+ Fig bug set up __init__ function in `Problem` class.
+ Fix bug in `get_roulette_wheel_selection_index()` function in `Optimizer` class.
+ Fix bug counting number of function evaluation in `Optimizer` class.
+ Fix bug divide by zero in `FLA`, `BeesA`, `DMOA`, `ESOA`, `FA`, `SSpiderO`, `GCO` , `MRFO`, and `AVOA`.
+ Fix bug compare `np.all` in `NRO`.
+ Fix bug random number verse random vector in `MFO`.
+ Fix bug epoch in `MGO`.
+ Fix bug parallelization in `CL-PSO`.
+ Fix bug compare fitness with Agent in `Agent` class.
+ Replace `MixSetVar` by `CategoricalVar` in `space` module.
+ Add `SequenceVar` to `space` module for handling tuple, list, and set variables.
+ Update `get_optimizer_by_class()` and `get_optimizer_by_name()` functions in `mealpy` module to support new classes.
+ Fix bug lower bound in `TransferBinaryVar` and `TransferBoolVar` classes.
+ Fix bug out of range for choice in `GSKA` optimizer.
+ Update example comment in `IWO`, `SBO`, `SMA`, `SA`, `GTO`, `GWO`, `HGS` optimizers.
+ Update docs and examples.



# Version 3.0.1

+ Add transfer function module (please read [this paper](https://www.sciencedirect.com/science/article/abs/pii/S2210650212000648) )
+ Add two new datatypes: `TransferBinaryVar` and `TransferBoolVar`.
+ Fix bug un-order variables in `PermutationVar` data type.
+ Update data type of encoded solution in `BoolVar` data type.
+ Update correct function in `BoolVar` and `BinaryVar`.
+ Fix bug reproduce results in `GA`, `WCA`, and `EHO` optimizers.
+ Fix bug higher probability of 0 value in `IntegerVar` data type.


# Version 3.0.0

**Based on our new proposed classes, solving continuous and discrete problems is never that easy.**

### Add
+ `space` module with: FloatVar, IntegerVar, StringVar, BoolVar, PermutationVar, BinaryVar, and MixedSetVar classes
  * **FloatVar**: handle problem with solution's format as float value
  * **IntegerVar**: handle problem with solution's format as integer value
  * **StringVar**: handle problem with solution's format as string value
  * **BoolVar**: handle problem with solution's format as boolean value (True or False)
  * **PermutationVar**: handle problem with solution's format as permutation value 
  * **BinaryVar**: handle problem with solution's format as binary value (0 or 1)
  * **MixedSetVar**: handle problem with solution's format as mixed discrete set
+ `target` module with **Target** class contains: 
  * `objectives` (list), `weights` (list) to calculate fitness, and `fitness` (number)
+ `agent` module with: **Agent**te class that is a placeholder for a search agent, it contains at least two attributes: 
  * `solution` (position - np.ndarray), and a `target` object

### Update
+ Convert all optimizers to use new classes
+ Convert Tuner and MultiTask classes
+ Rename all un-official (developed by our team) optimizers to `DevOptimizerName`
+ Update tests and documents 
+ Update some examples, not all examples have converted yet (utils and applications folders)


# Version 2.5.4

### Update
+ Remove deepcopy() to improve the computational speed
+ Update the parameter's order in Tuner class  
+ Update the saving's bug when using Termination in Multitask
+ Remove ILA optimizer 
+ Rename "amend_position()" definition in some algorithms to "bounded_position()".
+ Add a "amend_position()" function in Optimizer class. This function will call two functions.
  + bounded_position() from optimizer. This means for optimizer level (get in valid range of position)
  + amend_position() from problem. This means for problem level (transform to the correct solution)
+ Fix bugs coefficients in GWO-based optimizers.
+ Fig bug cls.epoch in SCSO optimizer.
+ Fix bug cls.dyn_pop_size when pop_size is small value
+ Move SHADE-based optimizers from DE to SHADE module in evolutionary_based group
+ Add Improved Grey Wolf Optimization (IGWO) in GWO algorithm
+ Add Tabu Search (TS) to math-based group
+ Add get_all_optimizers() and get_optimizer_by_name() in Mealpy
+ Rename the OriginalSA to SwarmSA in SA optimizer
+ Add the OriginalSA and GaussianSA in SA optimizer
+ Update parameters in OriginalHC and SwarmHC
+ Update ParameterGrid class to produce the dict with same order as original input
+ Add export_figures() to Tuner class. It can draw the hyperparameter tuning process. 
+ Fix several bugs in docs folders. 


# Version 2.5.3

### Update 
+ Fix bug in roulette-wheel-selection in Optimizer
+ Update multitask with input modes and terminations
+ Update Tuner with more input parameters
+ Add Lévy flight, and the selective opposition version of the artificial rabbit algorithm (LARO)
+ Add Modified Gorilla Troops Optimization (MGTO)
+ Update Giant Trevally Optimizer as requested by the authors
  + Matlab101GTO: This version was used to produce the results presented in the paper.
  + Matlab102GTO: This is a new version provided by the authors (Matlab link), which has been updated recently to 
    reduce computation time.
  + OriginalGTO: This version is implemented exactly as described in the paper.





# Version 2.5.2

### Update

+ Fixed bug all fitness values are equals in function "get index roulette wheel selection" in Optimizer class
+ Rename AdaptiveAEO by AugmentedAEO (Add reference)
+ Update text of Dwarf Mongoose Optimization Algorithm belongs to Swarm-based group
+ Fixed all tests and update all documents
+ Update Termination class, you can now design multiple Stopping Conditions for Optimizer

+ Bio-based group:
  + Add Brown-Bear Optimization Algorithm (BBOA)
    + Ref: A Novel Brown-bear Optimization Algorithm for Solving Economic Dispatch Problem 

+ Human-based group:
  + Add Heap-based optimizer (HBO)
    + Ref: Heap-based optimizer inspired by corporate rank hierarchy for global optimization 
  + Add War Strategy Optimization (WarSO)
    + Ref: War Strategy Optimization Algorithm: A New Effective Metaheuristic Algorithm for Global Optimization
  + Add Human Conception Optimizer (HCO)
    + Ref: A novel Human Conception Optimizer for solving optimization problems

+ Math-based group:
  + Add Q-Learning Embedded Sine Cosine Algorithm (QLESCA)
    + Ref: Q-learning embedded sine cosine algorithm (QLESCA)
  + Add Success History Intelligent Optimizer (SHIO)
    + Ref: Success history intelligent optimizer

+ Physics-based group:
  + Add rime-ice (RIME)
    + Ref: RIME: A physics-based optimization
  + Add Energy Valley Optimizer (EVO)
    + Ref: Energy valley optimizer: a novel metaheuristic algorithm
  + Add Chernobyl Disaster Optimizer (CDO)
    + Ref: Chernobyl disaster optimizer (CDO): a novel meta-heuristic method for global optimization
  + Add Fick's Law Algorithm (FLA)
    + Ref: Not accepted yet

+ Evolutionary-based group:
  + Add CMA-ES and Simple-CMA-ES 
    + Ref: Completely derandomized cls-adaptation in evolution strategies.

+ Swarm-based group:
  + Add Wavelet Mutation and Quadratic Interpolation MRFO (WMQIMRFO)
    + Ref: An enhanced manta ray foraging optimization algorithm for shape optimization of complex CCG-Ball curves
  + Add Egret Swarm Optimization Algorithm (ESOA)
    + Ref: Egret Swarm Optimization Algorithm: An Evolutionary Computation Approach for Model Free Optimization
  + Add Sea-Horse Optimization (SeaHO)
    + Ref: Sea-horse optimizer: A nature-inspired meta-heuristic for global optimization and engineering application
  + Add Mountain Gazelle Optimizer (MGO)
    + Ref: Mountain Gazelle Optimizer: A new Nature-inspired Metaheuristic Algorithm for Global Optimization Problems
  + Add Golden jackal optimization (GJO)
    + Ref: Golden jackal optimization: A novel nature-inspired optimizer for engineering applications
  + Add Fox Optimizer (FOX)
    + Ref: FOX: a FOX-inspired optimization algorithm
  + Add Giant Trevally Optimizer (GTO)
    + Ref: Giant Trevally Optimizer (GTO): A Novel Metaheuristic Algorithm for Global Optimization and Challenging Engineering Problems
    
+ **Warning**: Please check the original paper before you want to use these algorithms.
  + Add Zebra Optimization Algorithm (ZOA)
    + Ref: Zebra Optimization Algorithm: A New Bio-Inspired Optimization Algorithm for Solving Optimization Algorithm
  + Add Osprey Optimization Algorithm (OOA)
    + Ref: Osprey optimization algorithm: A new bio-inspired metaheuristic algorithm for solving engineering optimization problems
  + Add Coati Optimization Algorithm (CoatiOA)
    + Ref: Coati Optimization Algorithm: A New Bio-Inspired Metaheuristic Algorithm for Solving Optimization Problems
  + Add Pelican Optimization Algorithm (POA)
    + Ref: Pelican optimization algorithm: A novel nature-inspired algorithm for engineering applications
  + Add Northern Goshawk Optimization (NGO)
    + Ref: Northern Goshawk Optimization: A New Swarm-Based Algorithm for Solving Optimization Problems
  + Add Serval Optimization Algorithm (ServalOA) 
    + Ref: Serval Optimization Algorithm: A New Bio-Inspired Approach for Solving Optimization Problems
  + Add Siberian Tiger Optimization (STO)
    + Ref: Siberian Tiger Optimization: A New Bio-Inspired Metaheuristic Algorithm for Solving Engineering Optimization Problems
  + Add Walrus Optimization Algorithm (WaOA)
    + Ref: Walrus Optimization Algorithm: A New Bio-Inspired Metaheuristic Algorithm
  + Add Tasmanian Devil Optimization (TDO)
    + Ref: Tasmanian devil optimization: a new bio-inspired optimization algorithm for solving optimization algorithm
  + Add Fennec Fox Optimization (FFO)
    + Ref: Fennec Fox Optimization: A New Nature-Inspired Optimization Algorithm
  + Add Teamwork Optimization Algorithm (TOA)
    + Ref: Teamwork Optimization Algorithm: A New Optimization Approach for Function Minimization/Maximization




---------------------------------------------------------------------


# Version 2.5.1

### Update

+ Add validator when variable can be both int/float value
+ Add algorithms to evolutionary-based group:
  + EliteSingleGA and EliteMultiGA class
+ Add algorithms to math-based group:
  + weIghted meaN oF vectOrs (INFO) algorithm 
  + RUNge Kutta optimizer (RUN) 
  + Circle Search Algorithm (CSA) 
+ Add algorithms to bio-based group:
  + Barnacles Mating Optimizer (BMO) 
  + Symbiotic Organisms Search (SOS) 
  + Seagull Optimization Algorithm (SOA) 
  + Tunicate Swarm Optimization (TSA) 
+ Add algorithms to swarm-based group:
  + Hybrid Grey Wolf - Whale Optimization Algorithm (GWO_WOA)
  + Marine Predators Algorithm (MPO) 
  + Honey Badger Algorithm (HBA) 
  + Sand Cat Swarm Optimization (SCSO) 
  + Tuna Swarm Optimization (TSO)
  + African Vultures Optimization Algorithm (AVOA) 
  + Artificial Rabbits Optimization (ARO) 
  + Artificial Gorilla Troops Optimization (AGTO) 
  + Dwarf Mongoose Optimization Algorithm (DMOA) (weak algorithm)
  
+ Add algorithms to human-based group:
  + Student Psychology Based Optimization (SPBO) (weak algorithm)

+ Fix problem with 1 dimension
+ Enhanced the get index roulette wheel selection in Optimizer class

+ Update check parallel mode in Optimizer
+ Update algorithms that don't support parallel modes
+ Update the shebang #! with python codes
+ Update examples

---------------------------------------------------------------------


# Version 2.5.0

### Update

+ Add save and load model functionalities in mealpy.utils.io module.
+ Add object that hold global/current worst solution in history object
+ Add method generate_group_population() in Optimizer class 
+ Add method before_initialization() in Optimizer class
+ Refactor initialization() and after_initialization() in Optimizer class
+ Remove before_evolve(), after_evolve(), and levy_flight() in Optimizer class
+ Convert termination_start() and termination_end() to check_termination() in Optimizer class
+ Remove boundary.py in utils
+ Add set_parameters() and get_parameters() in all optimizers
+ **Update new Problem class, move problem parameter from Optimizer to solve() function.**
+ Fix bug printing same entry multiple times in logger.
+ Fix bug exit() in Optimizer and utils package.
+ **Update new Termination class, move termination parameter from Optimizer to solve() function.**
+ **Add Multitask class that can run multiple optimizers on multiple problems with multiple trials.**
+ Refactor all optimizers.
+ **Add Tuner class that can help tuning hyper-parameters of optimizer.**
+ Add examples how to build new optimizer.
+ Add examples for Multitask and Tuner class.
+ Update documents, examples, tests


---------------------------------------------------------------------

# Version 2.4.2

### Update

+ Add n_workers variable to solve() function in Optimizer class
  + n_workers only effect by parallel mode such as "process" and "thread"
  + n_workers default value is None and based on concurrent.futures module
+ Add 1 more Optional input parameter to the fitness function
+ Fix bug trajectory chart
+ Update fitness and objective chart
+ Remove supporting Python < 3.7, Mealpy only supports Python >=3.7
+ Group probabilistic is merged into math-based group
+ Update documents, examples, tests


---------------------------------------------------------------------

# Version 2.4.1

### Update

+ Add after_initialization(), termination_end() to Optimizer class 
+ Update create_solution(), initialization() in Optimizer class
+ Add "starting_positions" parameter to solve() function in Optimizer class
+ Fix missing amend_position function in GA
+ Fix bug fitness value in history object
+ Update 4 training modes in all algorithms
```code 
Type: Parallel (no effect on updating process of agents) has 2 training modes:

1. Process: Using multi-cores to update fitness for whole population
2. Thread: Using multi-threads to update fitness for whole population

Type: Sequential has 2 training modes

3. Swarm (no effect on updating process): Updating fitness after the whole population move
4. Single (effect on updating process): Updating fitness after each agent move
```
+ Add agent's history and starting positions to docs.


---------------------------------------------------------------------


# Version 2.4.0

### Update

+ Add mealpy's support functions in terminal: help(mealpy), dir(mealpy)
+ Add logger module (Logger class)
+ Add validator module (Validator class)
+ Change in Optimizer class:
  + remove function get_global_best_global_worst_solution()
  + replace save_optimization_process() by track_optimize_step() and track_optimize_process()
  + update input of Problem and Termination object in Optimizer.
  + add logger
  + add validator and update all algorithms
  + update function: get_special_solutions()
  + rename function: crossover_arthmetic_recombination() to crossover_arithmetic()
  + rename function: get_fitness_position() to get_target_wrapper()
  + rename function: update_fitness_population() to update_target_wrapper_population()

+ A default method: generate_position() in Problem class.
+ Due to nature's characteristics of different problems, 2 methods can be designed for Optimizer to fit the problem 
  are generate_position() and amend_position(). Both methods are moved from Optimizer 
  class to Problem class, the create_solution() in Optimizer class will call these methods to create a new solution.
+ Update History and Problem class
  + design default amend_position function in Problem class 
  + parameter: obj_weight changed to obj_weights
  + add parameter: save_population to control 
+ Add Pareto-like Sequential Sampling (PSS) to math_based group


---------------------------------------------------------------------

# Version 2.3.0

### Update

+ All algorithms have been updated with the amend_position function for solving the discrete problem.
+ Required packages are version reduction to fit python 3.6
+ Add examples of how to design and custom a new algorithm based on this framework
+ Add examples mealpy solve discrete problems (combinatorial, permutation)


---------------------------------------------------------------------

# Version 2.2.0

### Update models

* You can pass the Problem dictionary or Problem object to the model.
* You can pass the Termination dictionary or Termination object to the model.
* The objective function is renamed as fitness function (obj_func -> fit_func)
* The general format of a solution is: **\[position, target\]**
    * position: numpy vector (1-D array)
    * target: **\[fitness, list_objectives\]**
    * list_objectives: **\[objective 1, objective 2, ...\]**
    * After the training process, everything can be accessed via the objective "history" (model.history)

* You can name your model and name your fitness function when creating a model 
  * model(epoch, pop_size, ...., name='your model name', fit_name='your fitness function name')
* Add new algorithms: 
  * Gradient-Based Optimizer (GBO) in math_based group
  * Chaos Game Optimization (CGO) in math_based group
* Remove all dummy algorithms (Not supported anymore)
* Fix bugs:
  * Find idx of min-distance in BRO algorithm
  * Update more strategy for GA algorithm
  * Update child selection process in MA algorithm

### Update others

+ examples: Update several scenarios for mealpy with other frameworks
+ document: Add document website (https://mealpy.readthedocs.io/)

---------------------------------------------------------------------

# Version 2.1.2

### Update

+ Some algorithms have been updated in the GitHub release but not on PyPI such as Sparrow Search Algorithm.
+ I try to synchronize the version on GitHub and PyPI by trying to delete the vers
+ Add examples for applications of mealpy such as:
  + Tuning hyper-parameter of neural network
  + Replacing Gradient Descent optimizer in neural network
  + Tuning hyper-parameter for other models such as SVM,...

---------------------------------------------------------------------

# Version 2.1.1

### Update

+ Replace all .copy() operator by deepcopy() operator in module copy. Because shallow copy causing the problem with 
  nested list inside list. Especially when copying population with nested of list position inside agent.
+ Add the Knapsack Problem example: examples/applications/discrete-problems/knapsack-problem.py
+ Add the Linear Regression example with Pytorch: examples/applications/pytorch/linear_regression.py
+ Add tutorial videos "How to use Mealpy library" to README.md

---------------------------------------------------------------------

# Version 2.1.0

### Change models

+ Move all parallel function to Optimizer class
+ Remove unused methods in Optimizer class
+ Update all algorithm models with the same code-style as previous version
+ Restructure some hard algorithms include BFO, CRO.

### Change others

+ examples: Update examples for all new algorithms
+ history: Update history of MHAs
+ parallel: Add comment on parallel and sequential mode
+ Add code-of-conduct
+ Add the complete example: examples/example_full_v210.py

---------------------------------------------------------------------

# Version 2.0.0

### Change models
+ Update entire the library based on Optimizer class:
    + Add class Problem and class Termination
    + Add 3 training modes (sequential, thread and process)
    + Add visualization charts:
        + Global fitness value after generations
        + Local fitness value after generations
        + Global Objectives chart (For multi-objective functions)
        + Local Objective chart (For multi-objective functions)
        + The Diversity of population chart
        + The Exploration verse Exploitation chart
        + The Running time chart for each iteration (epoch / generation)
        + The Trajectory of some agents after generations 
+ My batch-size idea is removed due to the parallel training mode
+ User can define the Stopping Condition based on:
    + Epoch (Generation / Iteration) - default
    + Function Evaluation 
    + Early Stopping
    + Time-bound (The running time for a single algorithm for a single task)


### Change others

+ examples: Update examples for all new algorithms
+ history: Update history of MHAs

---------------------------------------------------------------------

# Version 1.2.2

### Change models

+ Add Raven Roosting Optimization (RRO) and its variants to Dummy group
    + OriginalRRO: The original version of RRO
    + IRRO: The improved version of RRO
    + BaseRRO: My developed version (On this version work)
    
+ Add some newest algorithm to the library
    + Arithmetic Optimization Algorithm (AOA) to Math-based group
        + OriginalAOA: The original version of AOA
    + Aquila Optimizer (AO) to Swarm-based group
        + OriginalAO: The original version of AO 
    + Archimedes Optimization Algorithm (ArchOA) to Physics-based group
        + OriginalArchOA: The original version of ArchOA

### Change others

+ examples: Update examples for all new algorithms
+ history: Update history of MHAs

---------------------------------------------------------------------

# Version 1.2.1

### Change models

+ Add Coyote Optimization Algorithm (COA) to Swarm-based group
+ Update code LCBO and MLCO
+ Add variant version of:
    + WOA: Hybrid Improved WOA 
    + DE:
        + SADE: Self-Adaptive DE
        + JADE: Adaptive DE with Optional External Archive
        + SHADE: Success-History Based Parameter Adaptation DE 
        + LSHADE: Linear Population Size Reduction for SHADE
    + PSO: Comprehensive Learning PSO (CL-PSO)
    
### Change others

+ examples: Update examples for all new algorithms

---------------------------------------------------------------------

# Version 1.2.0

### Change models

+ Fix bug reduction dimension in FOA
+ Update Firefly Algorithm for better timing performance
  
+ Add Hunger Games Optimization (HGS) to swarm-based group
+ Add Cuckoo Search Algorithm (CSA) to swarm-based group

+ Replace Root.\_\_init\_\_() function by super().\_\_init()\_\_ function in all algorithms.

### Change others

+ history: Update new algorithms
+ examples: Update all the examples based on algorithm's input

---------------------------------------------------------------------


# Version 1.1.0

### Change models

+ Update the way to passing hyper-parameters to root.py file (Big change)

+ Update all the hyper-parameters to all algorithms available.
  
+ Fix all the division by 0 in some algorithms.

### Change others

+ examples: Update all the examples of all algorithms

---------------------------------------------------------------------


# Version 1.0.5

### Change models
+ System-based group added: 
    + Water Cycle Algorithm (WCA)

+ Human-based group added:
    + Imperialist Competitive Algorithm (ICA)
    + Culture Algorithm (CA)

+ Swarm-based group added:
    + Salp Swarm Optimization (SalpSO)
    + Dragonfly Optimization (DO)
    + Firefly Algorithm (FA)
    + Bees Algorithm (Standard and Probilistic version)
    + Ant Colony Optimization (ACO) for continuous domain
    
+ Math-based group:
    + Add Hill Climbing (HC) 

+ Physics-based group:
    + Add Simulated Annealling (SA) 
    
### Change others

+ models_history.csv: Update history of meta-heuristic algorithms
+ examples: Add examples for all of above added algorithms.

---------------------------------------------------------------------


# Version 1.0.4

### Change models

+ Changed category of Sparrow Search Algorithm (SpaSA) from Fake to Swarm-based group:
    + Added the: OriginalSpaSA
        + This version is taken from the original paper, very weak algorithm
    + BaseSpaSA: My changed version
        + Changed equations
        + Changed flows and operators
        + This version become the BEST algorithm 

+ Added Jaya Algorithm to Swarm-based group:
    + OriginalJA: The original version from original paper
    + BaseJA: My version of original JA for better running time.
        + Remove all third loop in algorithm
        + Change the second random variable r2 to Gaussian instead of uniform
    + LJA: The original version of: Levy-flight Jaya Algorithm (LJA)
        + Paper: An improved Jaya optimization algorithm with Levy flight
        + Link: https://doi.org/10.1016/j.eswa.2020.113902
        + Notes:
            + This version I still remove all third loop in algorithm
            + The beta value of Levy-flight equal to 1.8 as the best value in the paper.

+ DE, its state-of-the-art variants.
    + DESAP: including DESAP-Abs and DESAP-Rel
        + The main ideas is identified the population size without user-defined. Proposed equation: 
            + Initial ps_init = 10*n (n: is the problem size, number of dimensions)
            + DESAP-Abs: ps = round(ps_init + N (0, 1)), (N: is Gaussian value)
            + DESAP-Rel: ps = round(ps_init + U (-0.5, 0.5)), (U: is uniform random function)
            
+ Added Battle Royale Optimization Algorithm to Fake-algorithm
    + OriginalBRO:
        + The paper is very different than the author's matlab code. Even the algorithm's flow is wrong with index i, j.
        + I tested the results is very slow convergence, even with small #dimensions. I guess that is why he cloned the
        crossover process of Genetic Algorithm to his algorithm in the code (but not even mention it in the paper) to
         get the results in the paper. Don't know what to say about this. 
    + BaseBRO:
        + First, I removed all third loop in the algorithm for faster computation.
        + Second, Re-defined the algorithm's flow and algorithm's ideas
        
+ Added Fruit-fly Optimization Algorithm and its variants to Swarm-based group:
    + OriginalFOA:
        + This algorithm is the weakest algorithm in MHAs. It can't run with complicated objective function.
    + BaseFOA:
        + I changed the fitness function (smell function) by taking the distance each 2 adjacent dimensions
         --> Number of variables reduce from N to N-1
        + Update the position if only it find the better fitness value.
    + WFOA:
        + The original version of Whale Fruit-fly Optimization Algorithm (WFOA)
        + Paper: Boosted Hunting-based Fruit Fly Optimization and Advances in Real-world Problems
        + From my point of view, this algorithm is almost the same as Whale, only different in calculate fitness
         function. So it is not surprise that It outperforms BaseFOA
         
        https://www.sciencedirect.com/science/article/abs/pii/S0957417420307545
        https://sci-hub.se/10.1016/j.eswa.2020.113976
        https://sci-hub.se/10.1016/j.eij.2020.08.003
        https://sci-hub.se/10.1016/j.eswa.2020.113902
        https://www.x-mol.com/paper/1239433029684543488
    
+ Update root.py
    + Added improved_ms() function based on mutation and search mechanism - current better than levy-flight technique

  

### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: 
    + Add FBIO examples with large-scale benchmark functions
    
---------------------------------------------------------------------

# Version 1.0.3

### Change models
+ Update AEO and its variants
    + Replace LevyAEO by AdaptiveAEO by using levy-flight in both Consumption and Decomposition process.
    + Added Improved version by paper "Artificial ecosystem optimizer for parameters identification of proton exchange
     membrane fuel cells model"
    + Added Enhanced version by paper "An Enhanced Artificial Ecosystem-Based Optimization for Optimal Allocation of
      Multiple Distributed Generations"
    + Added Modified version by paper "Effective Parameter Extraction of Different Polymer Electrolyte Membrane Fuel
     Cell Stack Models Using a Modified Artificial Ecosystem Optimization Algorithm"

+ Update LCBO and its variants (ILCO > MLCO > LCBO)
    + Changed LevyLCBO to ModifiedLCO 
    + Added the best version ImprovedLCO -- current best version
    
+ Update EO and its variants (MEO > AEO > LevyEO > EO))
    + Added ModifiedEO by paper "An efficient equilibrium optimizer with mutation strategy for numerical optimization"
        + Currently the best version of EO
        + Based on mutation strategy and gaussian distribution search
    + Added AdaptiveEO by paper "A novel interdependence based multilevel thresholding technique using adaptive equilibrium optimizer"
        + The second best version of EO, after ModifiedEO
        + Based on Fitness average and memory saving of previous iteration

+ Update GWO and its variants (GWO > RW_GWO)
    + Added Random Walk Grey Wolf Optimization - RW_GWO
    + OriginalGWO always perform better than RW_GWO
    
    
+ Update root.py
    + Added improved_ms() function based on mutation and search mechanism - current better than levy-flight technique
    
+ Add Forensic-Based Investigation Optimization (FBIO) to human_based group: 

  

### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: 
    + Add FBIO examples with large-scale benchmark functions
    
---------------------------------------------------------------------

# Version 1.0.2

### Change models
+ Update : CEM
+ Fix bug division by 0 in: IWO, SMA

+ Add Forensic-Based Investigation Optimization (FBIO) to human_based group: 
    + OriginalFBIO: the original version
    + BaseFBIO: my modified version:
        + Implement the fastest way (Remove all third loop)
        + Change equations
        + Change the flow of algorithm
  

### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: 
    + Add FBIO examples with large-scale benchmark functions
    
---------------------------------------------------------------------


# Version 1.0.1

### Change models
+ Added Slime Mould Algorithm (SMA) to bio_based group:
    + OriginalSMA: the original version of SMA
    + BaseSMA: my modified version:
        + Selected 2 unique and random solution to create new solution (not to create variable) --> remove third loop in original version
        + Check bound and update fitness after each individual move instead of after the whole population move in the original version
        + My version not only faster but also better
        
+ Added Spotted Hyena Optimizer (SHO) to swarm_based group:
    + OriginalSHO: my modified version

       
+ Add category for questionable algorithm or papers (called fake): 
    + Butterfly Optimization Algorithm (BOA) to swarm_based group:
        + OriginalBOA: this algorithm is made up one 
        + AdaptiveBOA:
        + BaseBOA:
            + Look at the author of this algorithm
            + https://scholar.google.co.in/citations?hl=en&user=KvcHovcAAAAJ&view_op=list_works&sortby=pubdate
            + It is interesting to note that there have been many variant versions of BOA created since 2015, even though the inventor of BOA only published it in 2019. This raises some questions about the origins of these variant algorithms and how they came to be.
             
    + Sandpiper Optimization Algorithm (SOA) to swarm_based group:
        + OriginalSOA: the original version is made up one
            + This algorithm suffers from local optimal and lower convergence rate. 
            + It cannot update the position, so how to converge without update position?
            + I am curious about the algorithm's publication history, as I have found it submitted to multiple journals.
            + A detailed explain in this comment section 
            (https://www.researchgate.net/publication/334897831_Sandpiper_optimization_algorithm_a_novel_approach_for_solving_real-life_engineering_problems/comments)
        + BaseSOA: my modified version which changed some equations and flow.
        
    + Sooty Tern Optimization Algorithm (STOA) is another name of Sandpiper Optimization Algorithm (SOA) 
        + If you read the paper, you will see the similarity between these two 
    
    + Blue Monkey Optimization (BMO) to swarm_based group:
        + OriginalBMO: 
            + It is a made-up algorithm with a similar idea to "Chicken Swarm Optimization," which raises questions about its originality.
            + The pseudo-code is confusing, particularly the "Rate equation," which starts as a random number and then becomes a vector after the first loop. 
            + The movement of the blue monkey and children is the same equations???
            + The algorithm does not check the bound after updating the position, which can cause issues with the search space.
            + The algorithm does not provide guidance on how to find the global best from the blue monkey group or child group.
        + BaseBMO: my modified version which used my knowledge about meta-heuristics to do it. 


### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: 
    + Update and Add examples for all algorithms
    + All examples tested with CEC benchmark and large-scale problem (1000 - 2000 dimensions)
    
---------------------------------------------------------------------


# Version 1.0.0

### Change models
+ Change root model, then all of the algorithms are now change
    + domain_range -> lower bound and upper bound
    + log -> verbose
    + objective_func -> obj_func
    + batch-size training -> Inspired by the idea of batch-size training in gradient descent algorithm
+ Idea of batch-size training in meta-heuristics
    + Some algorithms update the global best solution when all of the individuals in the population have moved to a new position.
        + This idea is a similarity to the training the whole dataset in GD
    + But some algorithms update after each move to a new position.
        + This idea is a similarity as SGD
    + But the point here is if the algorithm doesn't take advantage of the global best solution when updating individual 
    the position then GD or SGD gives the same results.
    
    + So my idea of batch-size training here is very simple, after batch-size of individuals move, then we will update
    the global best solution. So:
        + batch-size = 1 ==> SGD
        + batch-size = population-size ==> GD 
        + batch-size should set = 10% / 25% / 50% of your population size
    
    + Some algorithms can't apply the idea of batch-size. For examples:
        + If the original algorithm has already divided the population into m-clan (m-group) --> No need batch-size here
        + If the original algorithm contains multiple-part. Each part contains several types of updating --> No need too.
        
+ For music_based:
    + BaseHS (HS): Is the one can't use batch-size idea, but not belong to any reason above.

+ For math_based:
    + BaseSCA (SCA): Updated with batch-size idea. Keep the original version for reference.
    
+ For system_based:
    + BaseAEO (AEO): Updated with the batch-size ideas and some of my new ideas. Still keep the original version 
    + BaseGCO (GCO): Updated with batch-size idea. Keep the original version
    
+ For bio_based:
    + BaseIWO (IWO):
    + OriginalWHO (WHO):
    + BaseBBO (BBO):
        + Remove all third loop, make algorithm n-times faster than original 
        + In the migration step, instead of select solution based on the wheel in every variable in position, 
                  using the wheel and select a single position and update based on its all variable of that position.
    + BaseVCS (VCS):
        + Remove all third loop, make algorithm n-times faster than original
        + In Immune response process, updating the whole position instead of updating each variable in position 
        + Drop batch-size idea to 3 main processes of this algorithm, make it more robust
    + BaseSBO (SBO):
        + Remove all third loop, n-times faster than original
        + No need equation (1, 2) in the paper, calculate the probability by roulette-wheel. Also can handle negative values
        + Apply batch-size idea
    + BaseBWO (BWO): This is my changed version and worked. 
        + Using k-way tournament selection to select parent instead of randomizing
        + Repeat cross-over population_size / 2 instead of n_var/2
        + Mutation 50% of position instead of swap only 2 variable in a single position
        + OriginalBWO: is made up algorithm and just a variant of Genetic Algorithm
    + BaseAAA (AAA): This is my changed version but still not working
        + OriginalAAA: is made up algorithm taken from DE and CRO 
        + I realize in the original paper, parameters, and equations not clear.
        + In the Adaptation phase, what is the point of saving starving value when it doesn't affect the solution at all?
        + The size of the solution always = 2/3, so the friction surface will always stay at the same value.
        + The idea of the equation seems like taken from DE, the adaptation and reproduction process seem like taken from CRO.
        + Appearance from 2015, but still now 2020 none of Matlab code or python code about this algorithm.
    + EOA: 
        + OriginalEOA: My modified version from original Matlab version
            + The original version from Matlab code above will not work well, even with small dimensions.
            + I changed updating process
            + Changed the Cauchy process using x_mean
            + Used global best solution
            + Remove the third loop for faster 
   
+ For human_based:
    + BaseTLO (TLO):
        + Remove all third loop
        + Apply batch-size idea
    + BSO:
        + OriginalBSO: This is original version
        + ImprovedBSO: My improved version with levy-flight and removal of some parameters.
    + QSA: 4 variant version now runs faster than n-times Original version
        + BaseQSA: Remove all third loop, apply the idea of the global best solution
        + OppoQSA: Based on BaseQSA, apply the idea of opposition-based learning technique
        + LevyQSA: Based on BaseQSA, apply the idea of levy-flight in business 2
        + ImprovedQSA: Combination of OppoQSA and LevyQSA
        + OriginalQSA: The original version of QSA. Not working well
    + SARO:
        + BaseSARO: My version but not better than the original version, just faster than
        + OriginalSARO: Convergence rate better than base version but very slow in time comparison.
    + LCBO:
        + BaseLCBO: Is the original version
        + LevyLCBO: Use levy-flight and is the best among 3 version
        + ImprovedLCBO: 
    + SSDO:
        + OriginalSSDO: This is the original version
        + LevySSDO: Apply the idea of levy-flight
    + GSKA:
        + OriginalGSKA: This is the original version, very slow for large-scale and slow convergence
        + BaseGSKA: Remove all third loop, change equations and ideas, faster than Original version
    + CHIO: This algorithm hasn't done yet. Don't use it yet
        + OriginalCHIO: Can fail at any time 
        + BaseCHIO: Can't convergence
        

+ For physics_based group:
    + WDO: 
        + OriginalWDO: is the original version
    + MVO:
        + OriginalMVO: is weak and slow algorithm 
        + BaseMVO: can solve large-scale optimization problems
    + TWO:
        + OriginalTWO: is the original version
        + OppoTWO: using opposition-based techniques (better than original version)
        + LevyTWO: using only levy-flight and better than OppoTWO
        + ImprovedTWO: using opposition-based and levy-flight and better than all others
    + EFO:
        + OriginalEFO: is the original version, run fast but slow convergence
        + BaseEFO: using levy-flight for large-scale dimension
    + NRO:
        + OriginalNRO: is the original version, efficient even with large-scale due to levy-flight techniques
        but running-time will slow because third loop.
    + HGSO:
        + OriginalHGSO: is the original version
        + OppoHGSO: uses opposition-based technique
        + LevyHGSO: uses levy-flight technique
    + ASO:
        + OriginalASO: is the original version
    + EO:
        + OriginalEO: is the original version
        + LevyEO: uses levy-flight technique for large-scale dimensions

+ For probabilistic_based group:
    + CEM:
        + OriginalCEM: is the original version
        + CEBaseSBO: is the hybrid version of Satin Bowerbird Optimizer (SBO) and CEM
        + CEBaseSSDO: is the hybrid version of Social-Sky Driving Optimization (SSDO) and CEM
        + CEBaseLCBO and CEBaseLCBONew: are the hybrid version of Life Choice Based Optimization and CEM

+ For evolutionary_based group: (Not good for large-scale problems)
    + EP:
        + OriginalEP: is the original version
        + LevyEP: applied levy-flight 
    + ES:
        + OriginalES: is the original version
        + LevyES: applied levy-flight
    + MA:
        + OriginalMA: is the original version, can't remove third loop, very slow algorithm
    + GA:
        + BaseGA: is the original version 
    + DE:
        + BaseDE: is the original version
    + FPA:
        + OriginalFPA: is the original version (already use levy-flight in it)
    + CRO:
        + OriginalCRO: is the original version
        + OCRO: is the opposition-based version

+ For swarm_based group: 
    + PSO:
        + OriginalPSO: is the original version
        + PPSO: Phasor particle swarm optimization: a simple and efficient variant of PSO
        + PSO_W: A modified particle swarm optimizer
        + HPSO_TVA: New cls-organising  hierarchical PSO with jumping time-varying acceleration coefficients
    + ABC:
        + OriginalABC: my version and taken from Clever Algorithms
    + FA:
        + OriginalFA: is the original version, running slow even the all third loop already removed
    + BA:
        + OriginalBA: is the original version 
        + BasicBA: is also the original version with improved parameters
        + AdaptiveBA: my modified version without A parameter
    + PIO: 
        + This is made up algorithm, after changing almost everything, the algorithm works
        + BasePIO: My base version
        + LevyPIO: My version based on levy-flight for large-scale dimensions
    + GWO:
        + OriginalGWO: is the original version
    + ALO:
        + OriginalALO: is the original version, slow and less efficient
        + BaseALO: my modified version which using matrix multiplication for faster 
    + MFO:
        + OriginalMFO: is the original version
        + BaseMFO: my modified version which remove third loop, change equations and flow
    + EHO:
        + OriginalEHO: is the original version
        + LevyEHO: my levy-flight version of EHO
    + WOA:
        + OriginalWOA: is the original version
    + BSA:
        + OriginalBSA: is the original version
    + SRSR:
        + OriginalSRSR: is the original version
    + GOA:
        + OriginalGOA: is the original version with some changed from me:
            + I added normal() component to Eq, 2.7
            + Changed the way to calculate distance between two location
            + Used batch-size idea    
    + MSA:
        + OriginalMSA: is my modified version with some changed from original matlab code version
    + RHO:
        + OriginalRHO: is the original version, not working 
        + BaseRHO: my changed version 
        + LevyRHO: levy-flight for large-scale dimensions
            + Change the flow of algorithm
            + Uses normal in equation instead of uniform
            + Uses levy-flight instead of uniform-equation
    + EPO:
        + Original: is the original version, can't converge at all
        + BaseEPO: my modified version:
            + First: I changed the Eq. T_s and no need T and random R.
            + Second: Updated the old position if fitness value better or kept the old position if otherwise
            + Third: Remove the third loop for faster
            + Fourth: Batch size idea
            + Fifth: Add normal() component and change minus sign to a plus
    + NMRA:
        + OriginalNMRA: The original version
            + The Matlab code of paper's author here: https://github.com/rohitsalgotra/Naked-Mole-Rat-Algorithm
            + Matlab code and paper are very different. 
        + LevyNMRA: My levy-flight version 
        + ImprovedNMRA:
            + Using mutation probability
            + Using levy-flight
            + Using crossover operator
    + BES:
        + OriginalBES: the original version
    + PFA:
        + OriginalPFA: is the original version, I did redesign the equation based on distance.
            + The problem with using the distance is that when increasing the bound and dimensions 
            --> distance increase very fast --> new position will always over the bound
            --> we should divide the distance to a number of dimensions and the distance of the bound (upper-lower) to
            stabilize the distance 
            + The second problem is a new solution based on all other solutions --> we should also divide the new solution
            by the population size to stabilize it.
        + OPFA: is an enhanced version of PFA based on Opposition-based Learning (better than OriginalPFA)
        + ImprovedPFA: (sometime better than OPFA)
            + using opposition-based learning
            + using levy-flight 2 times
    + SFO:
        + OriginalSFO: is the original version
        + ImprovedSFO: my improved version in which
            + Reform Energy equation,
            + No need parameter A and epxilon
            + Based on idea of Opposition-based Learning
    + SLO:
        + OriginalSLO: is the changed version from my student
        + ImprovedSLO: is the improved version 
    + SpaSA:
        + BaseSpaSA: is my modified version, the original paper has several unclear parameters and equations
    + MRFO:
        + OriginalMRFO: is the original version
        + LevyMRFO: is my modified version based on levy-flight
    + HHO:
        + OriginalHHO: is the original version 
    + SSA:
        + OriginalSSA: is the original version
        + BaseSSA: my modified version 
    + CSO:
        + OriginalCSO: is the original version
    + BFO:
        + BaseBFO: is the adaptive version of BFO
        + OriginalBFO: is the original version taken from Clever Algorithms
    + SSO:
        + OriginalSSO: is the original version
    

### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: 
    + Update and Add examples for all algorithms
    + All examples tested with CEC benchmark and large-scale problem (1000 - 2000 dimensions)
    
---------------------------------------------------------------------



# Version 0.8.6

### Change models
+ Fix bug return position instead of fitness value in:
    + TLO 
    + SARO
+ Update some algorithms:
    + SLO
    + NRO
    + ABC
    
+ Added some variant version of PSO:
    + PPSO (Phasor particle swarm optimization: a simple and efficient variant of PSO)
    + PSO_W (A modified particle swarm optimizer)
    + HPSO_TVA (New cls-organising  hierarchical PSO with jumping time-varying acceleration coefficients)
    
+ Added more algorithm in Swarm-based algorithm
    + SpaSA: Sparrow Search Algorithm (Same name SSA as Social Spider Algorithm --> I changed it to SpaSA)

### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: Added new examples of: 
    + PSO and variant of PSO
    + Update all examples which now using CEC functions
    
---------------------------------------------------------------------

# Version 0.8.5

### Change models
+ Fix bugs in several algorithm related to Division by 0, sqrt(0), 
+ Added more algorithm in Probabilistic-based algorithm
    + CEBaseSBO
+ Added selection by roulette wheel in root (This method now can handle negative fitness values)
+ Changed GA using roulette wheel selection instead of k-tournament method

### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: Added new examples of: 
    + CE_SSDO, CE_SBO
    + GA, SBO
    
---------------------------------------------------------------------

# Version 0.8.4

### Change models
+ Fix bugs in Probabilistic-based algorithm
    + OriginalCEM
    + CEBaseLCBO
    + CEBaseLCBONew: No levy
    + CEBaseSSDO
+ Fix bugs in Physics-based algorithm
    + LevyEO
+ Fix bug in Human-based algorithm
    + LCBO

+ Added Coronavirus Herd Immunity Optimization (CHIO) in Human-based group
    + Original version: OriginalCHIO
        + This version stuck in local optimal and early stopping because the infected case quickly become immunity
        + In my version, when infected case all change to immunity. I make 1/3 population become infected then
         optimization step keep going.
    + My version: BaseCHIO
    
---------------------------------------------------------------------

# Version 0.8.3

### Change models
+ Probabilistic-based algorithm
    + Added Cross-Entropy Method (CEM)
    + Added CEM + LCBO
    + Added CEM + SSDO
    
---------------------------------------------------------------------

# Version 0.8.2

### Change models
+ Bio-based group 
    + Added Virus Colony Search (VCS)
        + BaseVCS: This is the very simple version of VCS. Not the original one in the paper 
        
+ Physics-based group
    + Remove EO not good version
    
+ Human-based group
    + Fix LCBO sort population in initialization process
    
+ Added new group: Probabilistic-based algorithm
    + Added Cross-Entropy Method (CEM)
    
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: Added new examples of: 
    + BaseVCS
    + OriginalCEM

---------------------------------------------------------------------


# Version 0.8.1

### Change models
+ Evolutionary-based group 
    + Added Evolution Strategies (ES)
        + OriginalES
        + LevyES: Idea ==> Top population being mutated based on strategy, Left population try to get out of their
         position based on levy-flight. 
    + Added Evolution Programming (EP)
        + OriginalEP: Different than ES by operator and bout_size
        + LevyEP: Idea ==> Top population being selected based on tournament strategy round, 50% Left population
             try to make a comeback to take the good position with levy jump.
    + Added Memetic Algorithm (MA)
        + OriginalMA
    
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: Added new examples of: 
    + OriginalES and LevyES
    + OriginalEP and LevyEP
    + OriginalMA

---------------------------------------------------------------------


# Version 0.8.0

### Change models
+ Swarm-based group
    + Added Elephant Herding Optimization (EHO) in Swarm-based group
        + OriginalEHO
        + LevyEHO: Changed the Uniform distribution the "Separating operator" by Levy-flight (50%) and Gaussian(50%) 
    + Added Pigeon-Inspired Optimization (PIO) in Swarm-based group
        + BasePIO (Changed almost everything include flow the algorithm)
        + LevyPIO 
            + Changed flow of algorithm
            + Removed some unnecessary loop
            + Removed some parameters
            + Added the levy-flight in second step make algorithm more robust
    + Added Fireworks Algorithm  (FA)
    
+ Human-based group
    + Added Gaining Sharing Knowledge-based Algorithm (GSKA)
    + Added Brain Storm Optimization Algorithm (BSO)
        + OriginalBSO
        + ImprovedBSO (Remove some parameters + Changed Equations + Levy-flight + OriginalBSO)

+ Evolutionary-based group 
    + Added Flower Pollination Algorithm (FPA)

+ Bio-based group
    + Added Artificial Algae Algorithm (Not working yet)
 
 
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: Added new examples of: 
    + OriginalFA 
    + OriginalAAA
    + OriginalBSO and ImprovedBSO 
    + BaseGSKA
    + BasePIO and LevyPIO
    + OriginalEHO and LevyEHO
    + OriginalFPA
    


---------------------------------------------------------------------

# Version 0.7.5

### Change models
+ Added Sea Lion Optimization in Swarm-based group
    + OriginalSLO
    + ImprovedSLO (Shrinking Encircling + Levy + SLO)
 
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: Added new examples of: OriginalSLO and ImprovedSLO 


---------------------------------------------------------------------


# Version 0.7.4

### Change models
+ Added Coral Reefs Optimization in Evolutionary-based group
    + OriginalCRO
    + OCRO (Opposition-based CRO)
 
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: Added new examples of: OriginalCRO and CRO   


---------------------------------------------------------------------


# Version 0.7.3

### Change models
+ Added Levy-flight and Opposition-based techniques in Root.py
+ Fixed codes include levy-flight and opposition-based of:
    + QSA
    + HGSO
    + TWO
    + NMRA
    + PFA
    + SFO
    + SSO
+ Added new modified version of models based on Levy-flight:
    + LCBO (LevyLCBO)
    + SSDO (LevySSDO)
    + EO (LevyEO)
    + AEO (LevyAEO)
    + MRFO (LevyMRFO)
    + NMRA (LevyNMRA)
 
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
+ examples: Added new examples tested base-version and levy-version of: LCBO, SSDO, EO, AEO, MRFO, NMRA   

---------------------------------------------------------------------

# Version 0.7.2

### Change 
+ Fix GA and WOA errors

---------------------------------------------------------------------

# Version 0.7.1

### Change 
+ Change input parameters of the root.py file 
+ Update the changed of input parameters of all algorithms
+ Update examples folders

---------------------------------------------------------------------

# Version 0.7.0

### Change models
+ Added new kind of meta-heuristics: math-based and music-based
+ Math_based:
    * SCA - Sine Cosine Algorithm
        + OriginalSCA: The original version
        + BaseSCA: My version changed the flow 
+ Music_based:
    * HS - Harmony Search
        + OriginalHS: The original version - not working
        + BaseHS: My version which changed a few things 
            * First I changed the random usaged of harmony memory by best harmoney memory
            * The fw_rate = 0.0001, fw_damp = 0.9995, number of new harmonies = population size (n_new = pop_size)
            
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
        
---------------------------------------------------------------------

# Version 0.6.0

### Change models
+ Added new kind of meta-heuristics: system-based 
+ System_based: Added the latest system-inspired meta-heuristic algorithms
    * GCO - Germinal Center Optimization
    * AEO - Artificial Ecosystem-based Optimization
     
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
        
---------------------------------------------------------------------

# Version 0.5.1

### Change models
+ Bio_based: Added the latest bio-inspired meta-heuristic algorithms
    * SBO - Satin Bowerbird Optimizer
    * WHO - Wildebeest Herd Optimization
        + OriginalWHO: The original version
        + OriginalWHO: I changed the flow of algorithm
    * BWO - Black Widow Optimization
    
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
        
---------------------------------------------------------------------


# Version 0.5.0

### Change models
+ Added new kind of meta-heuristics: bio-based (biology-inspired) 
+ Bio_based: Added some classical bio-inspired meta-heuristic algorithms
    * IWO - Invasive Weed Optimization
    * BBO - Biogeography-Based Optimization
        
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
        
---------------------------------------------------------------------


# Version 0.4.1

### Change models
+ Human_based: Added the newest human-based meta-heuristic algorithms
    * SARO - Search And Rescue Optimization
    * LCBO: Life Choice-Based Optimization
    * SSDO - Social Ski-Driver Optimization
        + OriginalSSDO: The original version
        + OriginalSSDO: The flow changed + SSDO
        
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms        
        
---------------------------------------------------------------------

# Version 0.4.0

### Change models
+ Human_based: Added some recent human-based meta-heuristic algorithms
    * TLO - Teaching Learning Optimization
        + OriginalTLO: The original version
        + BaseTLO: The elitist version
    * QSA - Queuing Search Algorithm
        + BaseQSA: The original version
        + OppoQSA: Opposition-based + QSA
        + LevyQSA: Levy + QSA
        + ImprovedQSA: Levy + Opposition-based + QSA
    
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms
    
---------------------------------------------------------------------

# Version 0.3.1

### Change models
+ Physics_based: Added the cutting-edge physics-based meta-heuristic algorithms
    * NRO - Nuclear Reaction Optimization  
    * HGSO - Henry Gas Solubility Optimization
        + OriginalHGSO: The original version
        + OppoHGSO: Opposition-based + HGSO
        + LevyHGSO: Levy + HGSO
    * ASO - Atom Search Optimization
    * EO - Equilibrium Optimizer
    
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms
    
---------------------------------------------------------------------


# Version 0.3.0

### Change models
+ Physics_based: Added some recent physics-based meta-heuristic algorithms
    * WDO - Wind Driven Optimization 
    * MVO - Multi-Verse Optimizer 
    * TWO - Tug of War Optimization
        + OriginalTWO: The original version
        + OppoTWO / OppoTWO: Opposition-based + TWO
        + LevyTWO: Levy + TWO
        + ITWO: Levy + Opposition-based + TWO
    * EFO - Electromagnetic Field Optimization
        + OriginalEFO: The original version
        + BaseEFO: My version (changed the flow of the algorithm)
    
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms
    
---------------------------------------------------------------------


# Version 0.2.2

### Change models
+ Swarm_based: Added the state-of-the-art swarm-based meta-heuristic algorithms
    * SRSR - Swarm Robotics Search And Rescue 
    * GOA - Grasshopper Optimisation Algorithm
    * EOA - Earthworm Optimisation Algorithm 
    * MSA - Moth Search Algorithm 
    * RHO - Rhino Herd Optimization 
        + BaseRHO: The original 
        + MyRHO: A little bit changed from BaseRHO version
        + Version3RH: A little bit changed from MyRHO version
    * EPO - Emperor Penguin Optimizer
        + OriginalEPO: Not working
        + BaseEPO: My version and works
    * NMRA - Nake Mole\-rat Algorithm
        + OriginalNMRA: The original 
        + LevyNMR: Levy + OriginalNMRA 
    * BES - Bald Eagle Search 
    * PFA - Pathfinder Algorithm
        + OriginalPFA: The original
        + OPFA: Opposition-based PFA
        + LPFA: Levy-based PFA
        + IPFA: Improved PFA (Levy + Opposition + PFA)
        + DePFA: DE + PFA
        + LevyDePFA: Levy + DE + PFA
    * SFO - Sailfish Optimizer
        + OriginalSFO: The original
        + ImprovedSFO: Changed Equations + Opposition-based + SFO
    * HHO - Harris Hawks Optimization 
    * MRFO - Manta Ray Foraging Optimization
        + OriginalMRFO: The original
        + MyMRFO: The version I changed the flow of the original one
    
    
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms
    
---------------------------------------------------------------------

# Version 0.2.1

### Change models
+ Swarm_based: Added more recently algorithm (since 2010 to 2016)
    * OriginalALO, BaseALO - Ant Lion Optimizer
    * OriginalBA, AdaptiveBA, AdaptiveBA - Bat Algorithm
    * BSA - Bird Swarm Algorithm 
    * GWO - Grey Wolf Optimizer
    * MFO - Moth-flame optimization 
    * SSA - Social Spider Algorithm 
    * SSO - Social Spider Optimization
    
### Change others
+ models_history.csv: Update history of meta-heuristic algorithms
    
---------------------------------------------------------------------

# Version 0.2.0 

### Change models
+ root.py : Add 1 more helper functions
+ Swarm_based: Added
    * PSO - Particle Swarm Optimization
    * BFO, ABFOLS (Adaptive version of BFO) - Bacterial Foraging Optimization
    * CSO - Cat Swarm Optimization
    * ABC - Artificial Bee Colony
    * WOA - Whale Optimization Algorithm

### Change others
+ models_history.csv: Adding history of meta-heuristic algorithms
    
---------------------------------------------------------------------
# Version 0.1.1 

### Change models
+ root.py : Add more helper functions
+ Evolutionary_based
    * GA : Change the format of input parameters
    * DE : Change the format of input parameters
### Change others
+ Examples: Adding more complex examples
+ Library: "Opfunu" update the latest version 0.4.3
    
---------------------------------------------------------------------
# Version 0.1.0 (First version)

### Changed models
+ root.py (Very first file, the root of all algorithms)
+ Evolutionary_based
    * GA - Genetic Algorithm
    * DE - Differential Evolution

