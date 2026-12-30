Numerical and population methods
================================

This guide covers 14 population or surrogate methods and seven numerical
solvers introduced in MEALPY 3.2.0. Each section includes a runnable
example. See also :doc:`continuous_optimizers` and :doc:`cec2020`.

Choosing between related methods
--------------------------------

* For a permutation such as a tour, use ``ACO.OriginalACO``. For continuous
  variables, see ``ACOR.OriginalACOR``.
* For Kriging with expected improvement, choose ``EfficientGO``.
  The ``EGO`` module implements the Eel and Grouper Optimizer.
* For related tasks that share information during the search, use
  ``MFEA.OriginalMFEA`` or ``MFEA.OriginalMFEAII``. For independent
  experiments, use the ``Multitask`` utility.

CEC results
-----------

* `SHADE 1.0 <https://doi.org/10.1109/CEC.2013.6557555>`_ placed fourth
  among 21 entries in the `CEC 2013 ranking <https://www3.ntu.edu.sg/home/epnsugan/index_files/CEC2013/results_21.pdf>`_.
  `L-SHADE <https://doi.org/10.1109/CEC.2014.6900380>`_ won the
  CEC 2014 real-parameter single-objective competition.
  MEALPY provides both methods as ``SHADE.OriginalSHADE`` and
  ``SHADE.OriginalL_SHADE``.
* IMODE won the bound-constrained track at CEC 2020. See
  :doc:`cec2020` for the rankings and links to the official results.

Choosing a problem interface
----------------------------

* For FROFI and SQP, pass ``constraints(x)`` returning one or more residuals,
  each feasible at or below zero. Convert an equality to an absolute
  residual minus a tolerance if appropriate. The best agent retains its
  original fitness, ``residuals`` and sum of positive residuals in
  ``violation``. Inspect feasibility before using a result. The standard
  history plots the raw objective, which can worsen as feasibility improves.
* The two MFEA methods solve related tasks jointly. Supply a sequence of at
  least two problem dictionaries or Problem instances. Population size is
  per task. Optional starting chromosomes have shape
  ``(task_count, pop_size, max_dimension)`` and coordinates in [0, 1].
  The return value is a list of agents in task order. The normal history
  and early stopping track task zero. ``task_history`` contains best fitness
  by epoch for all tasks. The ``Multitask`` utility still runs independent trials.
* Use FloatVar for local solvers and GPSO. A gradient callback returns the
  derivative of the original scalar fitness, even for maximization. SQP
  accepts a Jacobian with one row per inequality. Without callbacks,
  finite differences stay within the box and objective probes count toward
  ``nfe_counter``. The gradient solvers use one starting row. Backtracking
  retains the current point if none of 21 trials yields sufficient decrease.
* EfficientGO, L2SMEA, SACC-EAM-II, SA-COSO, SADESammon and SAMSO accept
  real or encoded integer bounds. Use ``pop_size`` for the initial design
  and ``termination={"max_fe": ...}`` for an objective budget covering
  at least that design. Surrogate predictions are internal. The
  ``archive`` contains only measured agents. The standard population
  contains the best measured agents. SACCEAMII can spend much of a
  small budget on grouping probes before it starts cooperative search.

Population search
-----------------

ACO — Ant colony optimization for directed tours
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.swarm_based.ACO.OriginalACO` implements the method of
`Dorigo and Di Caro (1999) <https://doi.org/10.1109/CEC.1999.782657>`_.

Use one ``PermutationVar``. Transition weights combine trail strength with inverse edge cost.
Every ant reinforces its closing edge. ``cost_matrix`` uses encoded node order
and defaults to equal costs. For signed costs, shift the batch before computing reciprocal
deposits.

.. literalinclude:: ../../../../examples/optimizers/run_aco_example.py
   :language: python
   :caption: run_aco_example.py

BSPGA — Binary space partition tree genetic algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.evolutionary_based.BSPGA.OriginalBSPGA` implements the method of
`Su et al. (2020) <https://doi.org/10.1016/j.ins.2019.10.016>`_.

Use ``BinaryVar`` and a deterministic objective. The tree splits leaves to distinguish
colliding bit strings and uses the best prefix to guide offspring. A packed-bit cache
prevents duplicate evaluations, including when a resident moves to another leaf.
The population must fit in the finite search space.

.. literalinclude:: ../../../../examples/optimizers/run_bspga_example.py
   :language: python
   :caption: run_bspga_example.py

FEP — Fast evolutionary programming
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.evolutionary_based.FEP.OriginalFEP` implements the method of
`Yao, Liu and Lin (1999) <https://doi.org/10.1109/4235.771163>`_.

The step uses the parent strategy and a Cauchy draw. Log-normal mutations update the strategy
passed to the child. Tournament wins reset every generation. The
number of opponents is capped at the combined pool size. Existing ``EP.OriginalEP`` uses
Gaussian mutation.

.. literalinclude:: ../../../../examples/optimizers/run_fep_example.py
   :language: python
   :caption: run_fep_example.py

FROFI — Feasibility rule with objective function information
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.evolutionary_based.FROFI.OriginalFROFI` implements the method of
`Wang et al. (2016) <https://doi.org/10.1109/TCYB.2015.2493239>`_.

FROFI uses two differential evolution strategies, a temporary archive and mutation
of infeasible candidates. Binomial crossover preserves at least one donor coordinate.
Balanced groups ordered by objective value keep selection defined for small populations.

.. literalinclude:: ../../../../examples/optimizers/run_frofi_example.py
   :language: python
   :caption: run_frofi_example.py

GPSO — Gradient-based particle swarm optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.swarm_based.GPSO.OriginalGPSO` implements the method of
`Noel (2012) <https://doi.org/10.1016/j.asoc.2011.08.037>`_.

The default ``w=1`` preserves the previous velocity. Reduce ``w`` to damp it.
By default, local search takes up to four spectral gradient steps and returns the
best point visited. It stops early if the gradient change is too small to determine
the next step size.

.. literalinclude:: ../../../../examples/optimizers/run_gpso_example.py
   :language: python
   :caption: run_gpso_example.py

OFA — Optimal foraging algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.swarm_based.OFA.OriginalOFA` implements the method of
`Zhu and Zhang (2017) <https://doi.org/10.1016/j.asoc.2016.11.047>`_.

Each forager except the leader samples a higher-ranked individual. The leader uses the
worst individual as its reference. The intake comparison depends on progress through the
evaluation budget, which includes the initial population.

.. literalinclude:: ../../../../examples/optimizers/run_ofa_example.py
   :language: python
   :caption: run_ofa_example.py

Evolutionary multitasking
-------------------------

MFEA — Multifactorial evolutionary algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.evolutionary_based.MFEA.OriginalMFEA` implements the method of
`Gupta, Ong and Feng (2016) <https://doi.org/10.1109/TEVC.2015.2458037>`_.

Assortative mating and skill inheritance operate on shared random keys. The top half of
each task population mates. Each child inherits one parental skill and receives a single
task evaluation. Selection keeps the same number of individuals for each task.

.. literalinclude:: ../../../../examples/optimizers/run_mfea_example.py
   :language: python
   :caption: run_mfea_example.py

MFEA-II — Multifactorial evolutionary algorithm II
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.evolutionary_based.MFEA.OriginalMFEAII` implements the method of
`Bali et al. (2020) <https://doi.org/10.1109/TEVC.2019.2906927>`_.

Fit independent Gaussian marginals with additional random samples and
optimize the mixture likelihood for each pair of tasks. Log densities prevent underflow. Fit on
shared dimensions only and use within-task partners when transfer is rejected.

.. literalinclude:: ../../../../examples/optimizers/run_mfeaii_example.py
   :language: python
   :caption: run_mfeaii_example.py

Expensive objectives
--------------------

EGO — Efficient global optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.math_based.EfficientGO.OriginalEfficientGO` implements the method of
`Jones, Schonlau and Welch (1998) <https://doi.org/10.1023/A:1008306431147>`_.

An internal genetic algorithm maximizes expected improvement under a Gaussian Kriging model.
Fit correlation parameters by profile likelihood and include a small diagonal regularizer. The
initial design defaults to ten times the dimension. One additional objective call is made per
round.

.. literalinclude:: ../../../../examples/optimizers/run_efficientgo_example.py
   :language: python
   :caption: run_efficientgo_example.py

L2SMEA — Linear subspace surrogate modeling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.evolutionary_based.L2SMEA.OriginalL2SMEA` implements the method of
`Si et al. (2025) <https://doi.org/10.1109/TEVC.2023.3319640>`_.

The single-objective path uses one Kriging model per line, the nearest ten or fewer
measurements and a joint NSGA-III search. The line boundaries are computed analytically. The
covariance update uses the standard CMA path scaling and expected Gaussian norm.

.. literalinclude:: ../../../../examples/optimizers/run_l2smea_example.py
   :language: python
   :caption: run_l2smea_example.py

SACC-EAM-II — Surrogate-assisted cooperative coevolution of Minamo II
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.evolutionary_based.SACCEAMII.OriginalSACCEAMII` implements the method of
`Blanchard, Beauthier and Carletti (2019) <https://doi.org/10.1109/CEC.2019.8790114>`_.

Recursive differential grouping reuses past evaluations to identify interacting variables.
Each interacting block stays together. The remaining variables form groups of at most
``group_size`` coordinates. A genetic algorithm searches each block using a multiquadric
radial basis function model. The optimizer tests improvements in a common context
and evaluates their concatenation if it changes.

.. literalinclude:: ../../../../examples/optimizers/run_sacceamii_example.py
   :language: python
   :caption: run_sacceamii_example.py

SA-COSO — Surrogate-assisted cooperative swarm optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.swarm_based.SACOSO.OriginalSACOSO` implements the method of
`Sun et al. (2017) <https://doi.org/10.1109/TEVC.2017.2675628>`_.

One swarm estimates neighboring fitness by the virtual-position equations. The other uses
social learning and a Gaussian RBF network. The social swarm trains its model on nearby
observations and adds the learned displacement to the current position.

.. literalinclude:: ../../../../examples/optimizers/run_sacoso_example.py
   :language: python
   :caption: run_sacoso_example.py

SADESammon — Sammon mapping assisted differential evolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.evolutionary_based.SADESammon.OriginalSADESammon` implements the method of
`Chen et al. (2020) <https://doi.org/10.1016/j.petrol.2019.106633>`_.

Jointly embed recent measurements and DE trials using distance-weighted Sammon stress. Merge
repeated sites and use L-BFGS to minimize stress. The lower confidence bound uses predicted
standard deviation. Each round evaluates only one trial on the true objective.

.. literalinclude:: ../../../../examples/optimizers/run_sadesammon_example.py
   :language: python
   :caption: run_sadesammon_example.py

SAMSO — Surrogate-assisted multiswarm optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.swarm_based.SAMSO.OriginalSAMSO` implements the method of
`Li et al. (2021) <https://doi.org/10.1109/TCYB.2020.2967553>`_.

Combine TLBO learners, PSO particles and bounded local minimization of a multiquadric RBF. The
learner count falls with progress. Both the standard and covariance-projected velocity
updates move particles to new positions.

.. literalinclude:: ../../../../examples/optimizers/run_samso_example.py
   :language: python
   :caption: run_samso_example.py

Numerical optimization
----------------------

SD — Steepest descent
~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.math_based.SD.OriginalSD` implements the method of
`Cauchy (1847) <https://cs.uwaterloo.ca/~y328yu/classics/cauchy-en.pdf>`_.

Move along the negative gradient and use Armijo backtracking to choose a step that
sufficiently decreases the objective.

.. literalinclude:: ../../../../examples/optimizers/run_sd_example.py
   :language: python
   :caption: run_sd_example.py

FRCG — Fletcher–Reeves conjugate gradient
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.math_based.FRCG.OriginalFRCG` implements the method of
`Fletcher and Reeves (1964) <https://doi.org/10.1093/comjnl/7.2.149>`_.

The Fletcher–Reeves coefficient is the ratio of consecutive squared gradient norms.
MEALPY uses an Armijo line search and restarts every ``n_dims`` steps, after a zero
gradient or when the direction no longer gives descent.

.. literalinclude:: ../../../../examples/optimizers/run_frcg_example.py
   :language: python
   :caption: run_frcg_example.py

BFGS — Broyden–Fletcher–Goldfarb–Shanno method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.math_based.BFGS.OriginalBFGS` implements the method of
`Shanno (1970) <https://doi.org/10.1090/S0025-5718-1970-0274029-X>`_.

The Hessian approximation determines the descent direction. MEALPY defers the rank-two
update until it needs the next gradient and skips the update if curvature is nonpositive
or numerically negligible. See also `Goldfarb (1970) <https://doi.org/10.1090/S0025-5718-1970-0258249-6>`_.

.. literalinclude:: ../../../../examples/optimizers/run_bfgs_example.py
   :language: python
   :caption: run_bfgs_example.py

Adam — Adaptive moment estimation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.math_based.Adam.OriginalAdam` implements the method of
`Kingma and Ba (2014) <https://arxiv.org/abs/1412.6980>`_.

Carry the first and second moment estimates across iterations and apply bias correction
as in Algorithm 1. The learning rate defaults to 0.001.

.. literalinclude:: ../../../../examples/optimizers/run_adam_example.py
   :language: python
   :caption: run_adam_example.py

RMSProp — Root mean square propagation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.math_based.RMSProp.OriginalRMSProp` implements the method introduced
by Tieleman and Hinton in 2012.

RMSProp scales each coordinate using a running average of squared gradients.
MEALPY adds a stabilizer of 1e-6 inside the square root. The learning rate defaults to 0.01.

.. literalinclude:: ../../../../examples/optimizers/run_rmsprop_example.py
   :language: python
   :caption: run_rmsprop_example.py

NelderMead — Nelder–Mead simplex search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.math_based.NelderMead.OriginalNelderMead` implements the method of
`Nelder and Mead (1965) <https://doi.org/10.1093/comjnl/7.4.308>`_.

The simplex uses reflection, expansion, inside or outside contraction and shrinkage.
A zero coordinate receives a perturbation based on the box width. Provide
``n_dims + 1`` starting vertices to choose a simplex explicitly.

.. literalinclude:: ../../../../examples/optimizers/run_neldermead_example.py
   :language: python
   :caption: run_neldermead_example.py

SQP — Sequential quadratic programming
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~mealpy.math_based.SQP.OriginalSQP` implements the method of
`Powell (1978) <https://doi.org/10.1007/BFb0067703>`_.

Each iteration linearizes the constraints and solves a bounded quadratic subproblem
using SciPy's SLSQP. MEALPY estimates active multipliers by nonnegative least squares,
uses an L1 merit function for line search and updates the Hessian with damped BFGS.
If the subproblem fails, the optimizer attempts a step toward feasibility.

.. literalinclude:: ../../../../examples/optimizers/run_sqp_example.py
   :language: python
   :caption: run_sqp_example.py
