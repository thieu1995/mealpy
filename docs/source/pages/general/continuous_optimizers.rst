Continuous optimization
=======================

This guide covers 68 optimizers for bounded continuous problems. Each entry
includes the MEALPY class, a research reference and a runnable example.
All methods support minimization and maximization.

Choosing a search method
------------------------

* For a local search without derivatives, start with ``HookeJeeves`` or
  ``Powell``. ``RHC`` evaluates a single Gaussian neighbor per iteration,
  while ``HC.OriginalHC`` evaluates a neighborhood.
* For a large search space, ``SNES`` learns a separate scale per variable.
  ``LMCMA`` and ``LMMAES`` also learn relationships between variables
  using a limited number of stored directions.
* For a noisy objective, ``NSA`` compares repeated measurements. For an
  expensive deterministic objective, see the surrogate methods in
  :doc:`optimizers_320`.
* For evolutionary programming with heavy-tailed mutations, ``LEP`` applies
  a stable Lévy mutation before tournament selection. The existing
  ``EP.LevyEP`` uses Lévy flights during the recovery stage.

Using the new optimizers
------------------------

Use ``FloatVar`` bounds. The implementation projects trial points into the
box before evaluation. Step sizes use decision units unless otherwise
specified. Pass one starting row for a single-point method and one per
population member otherwise. Set a seed in ``solve`` to repeat a run.

The optional ``max_fe`` budget must cover initialization. A partial last
batch can improve the recorded best without replacing the last complete
population. Use ``epoch`` to limit the number of iterations.

Use an evaluation budget to compare methods. For example, after
initialization, CoDE evaluates three trials per parent, whereas GENITOR
evaluates one child per epoch. NSA evaluates both the proposal and the
incumbent repeatedly. Its fitness estimates are sample averages.

Implementation choices
----------------------

* DCEM computes the soft elite weights for forward optimization in NumPy.
  It does not expose an automatic differentiation interface.
* ASGA estimates gradients from nearby observations by least squares.
  It projects random bounded anchors onto the requested active coordinates
  and clips the lifted points. At a boundary this can change their projection.
* COSYNE permutes selected weights independently in each column. The
  selection probability increases with rank from best to worst.
* COEA re-evaluates each coordinate population with the current collaborators.
  COCMA and HCC use consecutive blocks. Set ``block_size`` below the dimension
  to enable multiple blocks. HCC also maintains an upper-level LM-CMA search.
* LaMCTS builds the branch selected by confidence bounds on demand. It fits
  a two-cluster model and an RBF support vector classifier with at most
  ``training_size`` samples per node. Local CMA-ES proposals must satisfy
  the branch decisions. This uses NumPy and SciPy throughout.
* LMMAES caps path learning rates at one and MMES caps its geometric
  probability at 0.95 for small dimensions. R1NES uses scalar scale
  adaptation in one dimension, where there is no orthogonal complement.
* ONES fits a least-squares model with an intercept. In dimension
  ``d`` there are ``1 + d + d * (d + 1) / 2`` coefficients. Smaller
  populations use a minimum-norm solution. SNES is a lower-memory option
  for problems with independent variables.

Mathematics
-----------

CoordinateSearch — Coordinate Search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.CoordinateSearch.OriginalCoordinateSearch`

Poll both signs of each axis and accept the first improvement before advancing to the next coordinate.

`Fermi and Metropolis (1952) <https://www.osti.gov/servlets/purl/4377177>`__

.. literalinclude:: ../../../../examples/optimizers/run_coordinatesearch_example.py
   :language: python

HookeJeeves — Hooke-Jeeves Pattern Search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.HookeJeeves.OriginalHookeJeeves`

Follow a successful exploratory sweep by a pattern move along the displacement between successive bases.

`Hooke and Jeeves (1961) <https://doi.org/10.1145/321062.321069>`__

.. literalinclude:: ../../../../examples/optimizers/run_hookejeeves_example.py
   :language: python

GeneralizedPS — Generalized Pattern Search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.GeneralizedPS.OriginalGeneralizedPS`

Poll a positive spanning set opportunistically, promoting the last successful direction.

`Torczon (1997) <https://doi.org/10.1137/S1052623493250780>`__

.. literalinclude:: ../../../../examples/optimizers/run_generalizedps_example.py
   :language: python

Powell — Powell Direction Set Method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.Powell.OriginalPowell`

Minimize along a sequence of feasible lines and replace the direction of largest decrease after a successful extrapolation.

`Powell (1964) <https://doi.org/10.1093/comjnl/7.2.155>`__

.. literalinclude:: ../../../../examples/optimizers/run_powell_example.py
   :language: python

PRS — Pure Random Search
~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.PRS.OriginalPRS`

Draw independent uniform samples over the entire box, retaining the best evaluation in the history.

`Bergstra and Bengio (2012) <https://jmlr.org/papers/v13/bergstra12a.html>`__

.. literalinclude:: ../../../../examples/optimizers/run_prs_example.py
   :language: python

RHC — Random Hill Climber
~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.RHC.OriginalRHC`

Perturb the incumbent with isotropic Gaussian noise and reject uphill moves in cost.

`Russell and Norvig (2021) <https://aima.cs.berkeley.edu/>`__

.. literalinclude:: ../../../../examples/optimizers/run_rhc_example.py
   :language: python

ARHC — Annealed Random Hill Climber
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.ARHC.OriginalARHC`

Apply a fixed-temperature Metropolis test to Gaussian mutations of the current point.

`Russell and Norvig (2021) <https://aima.cs.berkeley.edu/>`__

.. literalinclude:: ../../../../examples/optimizers/run_arhc_example.py
   :language: python

SRS — Simple Random Search
~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.SRS.OriginalSRS`

Move the sampling center partway toward a random proposal or the incumbent and decay the perturbation scale.

`Rosenstein et al. (2002) <https://ieeexplore.ieee.org/abstract/document/1013595>`__

.. literalinclude:: ../../../../examples/optimizers/run_srs_example.py
   :language: python

GaussianSmoothing — Gaussian Smoothing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.GaussianSmoothing.OriginalGaussianSmoothing`

Estimate a gradient from one-sided directional differences and take a stochastic descent step.

`Gao et al. (2022) <https://proceedings.mlr.press/v162/gao22f.html>`__

.. literalinclude:: ../../../../examples/optimizers/run_gaussiansmoothing_example.py
   :language: python

BernoulliSmoothing — Bernoulli Smoothing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.BernoulliSmoothing.OriginalBernoulliSmoothing`

Estimate a gradient from one-sided directional differences and take a stochastic descent step.

`Gao et al. (2022) <https://proceedings.mlr.press/v162/gao22f.html>`__

.. literalinclude:: ../../../../examples/optimizers/run_bernoullismoothing_example.py
   :language: python

DSCEM — Dynamic Smoothing Cross-Entropy Method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.DSCEM.OriginalDSCEM`

Smooth the elite mean at a fixed rate and reduce the weight given to new standard deviations using a power schedule.

`Kroese et al. (2006) <https://link.springer.com/article/10.1007/s11009-006-9753-0>`__

.. literalinclude:: ../../../../examples/optimizers/run_dscem_example.py
   :language: python

DCEM — Differentiable Cross-Entropy Method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.DCEM.OriginalDCEM`

Use limited multi-label projection for soft elite selection. This NumPy forward pass does not propagate gradients through the optimizer.

`Amos et al. (2020) <http://proceedings.mlr.press/v119/amos20a.html>`__

.. literalinclude:: ../../../../examples/optimizers/run_dcem_example.py
   :language: python

MRAS — Model Reference Adaptive Search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.MRAS.OriginalMRAS`

Fit a Gaussian to a moving elite level by importance weighting against a defensive mixture. Grow the batch if the previous level is missed.

`Hu et al. (2007) <https://pubsonline.informs.org/doi/abs/10.1287/opre.1060.0367>`__

.. literalinclude:: ../../../../examples/optimizers/run_mras_example.py
   :language: python

LaMCTS — Latent Action Monte Carlo Tree Search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.math_based.LaMCTS.OriginalLaMCTS`

Partition the archive with two-means clustering and RBF support vector machines, descend by confidence bounds and run local CMA-ES.

`Wang et al. (2020) <https://arxiv.org/abs/2007.00708>`__

.. literalinclude:: ../../../../examples/optimizers/run_lamcts_example.py
   :language: python

Evolutionary
------------

UMDA — Univariate Marginal Distribution Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.UMDA.OriginalUMDA`

Estimate one normal distribution per coordinate from the best half of the population.

`Mühlenbein et al. (2002) <https://www.sciencedirect.com/science/article/pii/S0304397502000981>`__

.. literalinclude:: ../../../../examples/optimizers/run_umda_example.py
   :language: python

EMNA — Estimation of Multivariate Normal Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.EMNA.OriginalEMNA`

Fit the full sample covariance of selected parents before drawing an independent generation.

`Larrañaga et al. (2002) <https://link.springer.com/book/10.1007/978-1-4615-1539-5>`__

.. literalinclude:: ../../../../examples/optimizers/run_emna_example.py
   :language: python

AEMNA — Adaptive Estimation of Multivariate Normal Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.AEMNA.OriginalAEMNA`

Maintain the elite Gaussian incrementally by removing the worst selected member and inserting one successful sample.

`Larrañaga et al. (2002) <https://link.springer.com/book/10.1007/978-1-4615-1539-5>`__

.. literalinclude:: ../../../../examples/optimizers/run_aemna_example.py
   :language: python

REMNA — Reweighted Estimation of Multivariate Normal Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.REMNA.OriginalREMNA`

Expand the displacement of rare selected samples in proportion to their inverse density under the previous Gaussian.

`Teytaud et al. (2009) <https://doi.org/10.1145/1569901.1569964>`__

.. literalinclude:: ../../../../examples/optimizers/run_remna_example.py
   :language: python

RPEDA — Random Projection Estimation of Distribution Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.RPEDA.OriginalRPEDA`

Average samples from projected Gaussian models, rescale their variance and preserve the elite.

`Kabán et al. (2016) <https://direct.mit.edu/evco/article-abstract/24/2/255/1016/Toward-Large-Scale-Continuous-EDA-A-Random-Matrix>`__

.. literalinclude:: ../../../../examples/optimizers/run_rpeda_example.py
   :language: python

CoDE — Composite Differential Evolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.CoDE.OriginalCoDE`

Compete rand/1/bin, rand/2/bin and current-to-rand/1 trials for each parent. At least six parents are required.

`Wang et al. (2011) <https://doi.org/10.1109/TEVC.2010.2087271>`__

.. literalinclude:: ../../../../examples/optimizers/run_code_example.py
   :language: python

TDE — Trigonometric Differential Evolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.TDE.OriginalTDE`

Interleave conventional differential mutation with a fitness-weighted displacement around a three-parent centroid.

`Fan et al. (2003) <https://link.springer.com/article/10.1023/A:1024653025686>`__

.. literalinclude:: ../../../../examples/optimizers/run_tde_example.py
   :language: python

LEP — Lévy Evolutionary Programming
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.LEP.OriginalLEP`

Adapt coordinate scales by log-normal mutation, sample skewed stable steps and hold stochastic tournaments over parents and offspring.

`Lee et al. (2004) <https://ieeexplore.ieee.org/document/1266370>`__

.. literalinclude:: ../../../../examples/optimizers/run_lep_example.py
   :language: python

GENITOR — Genitor Steady-State Genetic Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.GENITOR.OriginalGENITOR`

Choose parents by rank and adapt the probability of arithmetic crossover according to replacement success.

`Whitley (1989) <https://dl.acm.org/doi/10.5555/93126.93169>`__

.. literalinclude:: ../../../../examples/optimizers/run_genitor_example.py
   :language: python

G3PCX — Generalized Generation Gap with Parent-Centric Crossover
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.G3PCX.OriginalG3PCX`

Generate children near the elite using axial and orthogonal perturbations, then compete with two randomly chosen incumbents.

`Deb et al. (2002) <https://direct.mit.edu/evco/article-abstract/10/4/371/1136/A-Computationally-Efficient-Evolutionary-Algorithm>`__

.. literalinclude:: ../../../../examples/optimizers/run_g3pcx_example.py
   :language: python

GL25 — Global and Local Real-Coded Genetic Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.GL25.OriginalGL25`

Switch from global to local mating after one quarter of the run. Pair a rarely selected elite with a distant mate.

`García-Martínez et al. (2008) <https://www.sciencedirect.com/science/article/abs/pii/S0377221706006308>`__

.. literalinclude:: ../../../../examples/optimizers/run_gl25_example.py
   :language: python

ASGA — Active Subspace Genetic Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.ASGA.OriginalASGA`

Estimate an active subspace by local linear regressions. Recombine projected elites and lift offspring using sampled inactive coordinates.

`Demo et al. (2021) <https://epubs.siam.org/doi/10.1137/20M1345219>`__

.. literalinclude:: ../../../../examples/optimizers/run_asga_example.py
   :language: python

RES — Rechenberg (1+1) Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.RES.OriginalRES`

Apply the one-fifth success rule to Gaussian mutations of a single incumbent.

`Rechenberg (see Auger et al., 2022) (1973) <https://dl.acm.org/doi/10.1145/3511282.3511283>`__

.. literalinclude:: ../../../../examples/optimizers/run_res_example.py
   :language: python

SAES — Self-Adaptive Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.SAES.OriginalSAES`

Recombine log-normally mutated scalar step sizes of selected offspring.

`Beyer and Schwefel (2002) <https://doi.org/10.1023/A:1015059928466>`__

.. literalinclude:: ../../../../examples/optimizers/run_saes_example.py
   :language: python

SSAES — Schwefel Self-Adaptive Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.SSAES.OriginalSSAES`

Recombine the best quarter with shared and coordinate-specific log-normal mutations.

`Schwefel (1988) <https://link.springer.com/chapter/10.1007/978-3-642-73953-8_8>`__

.. literalinclude:: ../../../../examples/optimizers/run_ssaes_example.py
   :language: python

DSAES — Derandomized Self-Adaptive Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.DSAES.OriginalDSAES`

Adapt axis lengths from the absolute components of the winning mutation and its global multiplier.

`Ostermeier et al. (1994) <https://direct.mit.edu/evco/article-abstract/2/4/369/1407/A-Derandomized-Approach-to-Self-Adaptation-of>`__

.. literalinclude:: ../../../../examples/optimizers/run_dsaes_example.py
   :language: python

CSAES — Cumulative Step-Size Adaptation Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.CSAES.OriginalCSAES`

Accumulate selected normal steps and control both marginal and overall scale using the path length.

`Ostermeier et al. (1994) <http://link.springer.com/chapter/10.1007/3-540-58484-6_263>`__

.. literalinclude:: ../../../../examples/optimizers/run_csaes_example.py
   :language: python

SAMAES — Self-Adaptive Matrix Adaptation Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.SAMAES.OriginalSAMAES`

Combine scalar step-size inheritance with a transformation fitted to selected normal directions.

`Beyer (2020) <https://dl.acm.org/doi/abs/10.1145/3377929.3389870>`__

.. literalinclude:: ../../../../examples/optimizers/run_samaes_example.py
   :language: python

MAES — Matrix Adaptation Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.MAES.OriginalMAES`

Learn a linear transformation by right multiplication with a path and weighted second-moment correction.

`Beyer and Sendhoff (2017) <https://ieeexplore.ieee.org/document/7875115>`__

.. literalinclude:: ../../../../examples/optimizers/run_maes_example.py
   :language: python

FMAES — Fast Matrix Adaptation Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.FMAES.OriginalFMAES`

Apply the MA-ES update directly as weighted outer products, avoiding a cubic matrix product.

`Beyer et al. (2020) <https://dl.acm.org/doi/abs/10.1145/3377929.3389870>`__

.. literalinclude:: ../../../../examples/optimizers/run_fmaes_example.py
   :language: python

SEPCMAES — Separable CMA-ES
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.SEPCMAES.OriginalSEPCMAES`

Use diagonal rank-one and rank-mu updates and a cumulative step-size path with linear storage.

`Ros et al. (2008) <https://link.springer.com/chapter/10.1007/978-3-540-87700-4_30>`__

.. literalinclude:: ../../../../examples/optimizers/run_sepcmaes_example.py
   :language: python

CCMAES2009 — Cholesky CMA-ES (2009)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.CCMAES2009.OriginalCCMAES2009`

Maintain an invertible covariance factor and its inverse using a rank-one evolution path update.

`Suttorp et al. (2009) <https://link.springer.com/article/10.1007/s10994-009-5102-1>`__

.. literalinclude:: ../../../../examples/optimizers/run_ccmaes2009_example.py
   :language: python

CCMAES2016 — Cholesky CMA-ES (2016)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.CCMAES2016.OriginalCCMAES2016`

Accumulate path and selected-step rank-one modifications of a triangular Cholesky factor.

`Krause et al. (2016) <https://proceedings.neurips.cc/paper/2016/hash/289dff07669d7a23de0ef88d2f7129e7-Abstract.html>`__

.. literalinclude:: ../../../../examples/optimizers/run_ccmaes2016_example.py
   :language: python

OPOC2006 — (1+1) Cholesky CMA-ES (2006)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.OPOC2006.OriginalOPOC2006`

Adapt the covariance factor directly from a successful mutation below the success threshold.

`Igel et al. (2006) <https://dl.acm.org/doi/abs/10.1145/1143997.1144082>`__

.. literalinclude:: ../../../../examples/optimizers/run_opoc2006_example.py
   :language: python

OPOC2009 — (1+1) Cholesky CMA-ES (2009)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.OPOC2009.OriginalOPOC2009`

Use a cumulated path and simultaneously update the covariance factor and its inverse.

`Suttorp et al. (2009) <https://link.springer.com/article/10.1007/s10994-009-5102-1>`__

.. literalinclude:: ../../../../examples/optimizers/run_opoc2009_example.py
   :language: python

OPOA2010 — Active (1+1) CMA-ES (2010)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.OPOA2010.OriginalOPOA2010`

Downdate the covariance along unsuccessful directions worse than the fifth most recent successful ancestor.

`Arnold et al. (2010) <https://dl.acm.org/doi/abs/10.1145/1830483.1830556>`__

.. literalinclude:: ../../../../examples/optimizers/run_opoa2010_example.py
   :language: python

OPOA2015 — Active (1+1) CMA-ES (2015)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.OPOA2015.OriginalOPOA2015`

Update a triangular factor directly with positive evolution-path updates and negative rejected steps.

`Krause et al. (2015) <https://dl.acm.org/doi/abs/10.1145/2725494.2725496>`__

.. literalinclude:: ../../../../examples/optimizers/run_opoa2015_example.py
   :language: python

R1ES — Rank-One Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.R1ES.OriginalR1ES`

Add a single evolution path to isotropic sampling and adapt the scale by weighted rank improvement.

`Li and Zhang (2018) <https://ieeexplore.ieee.org/abstract/document/8080257>`__

.. literalinclude:: ../../../../examples/optimizers/run_r1es_example.py
   :language: python

RMES — Rank-M Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.RMES.OriginalRMES`

Combine several time-separated evolution paths with geometrically decreasing weights.

`Li and Zhang (2018) <https://ieeexplore.ieee.org/abstract/document/8080257>`__

.. literalinclude:: ../../../../examples/optimizers/run_rmes_example.py
   :language: python

FCMAES — Fast Covariance Matrix Adaptation Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.FCMAES.OriginalFCMAES`

Assign each offspring a historical path alongside the current path, refreshing the archive periodically.

`Li et al. (2020) <https://ieeexplore.ieee.org/abstract/document/8533604>`__

.. literalinclude:: ../../../../examples/optimizers/run_fcmaes_example.py
   :language: python

MMES — Mixture Model-based Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.MMES.OriginalMMES`

Mirror Gaussian mixtures drawn from a geometric distribution of path ages and use paired success adaptation.

`He et al. (2021) <https://ieeexplore.ieee.org/abstract/document/9244595>`__

.. literalinclude:: ../../../../examples/optimizers/run_mmes_example.py
   :language: python

LMCMAES — Limited-Memory Covariance Matrix Adaptation Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.LMCMAES.OriginalLMCMAES`

Use mirrored Gaussian samples transformed by the full limited-memory Cholesky archive.

`Loshchilov (2014) <https://dl.acm.org/doi/abs/10.1145/2576768.2598294>`__

.. literalinclude:: ../../../../examples/optimizers/run_lmcmaes_example.py
   :language: python

LMCMA — Limited-Memory Covariance Matrix Adaptation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.LMCMA.OriginalLMCMA`

Use mirrored Rademacher vectors and random suffixes of a periodically refreshed path archive.

`Loshchilov (2017) <https://direct.mit.edu/evco/article-abstract/25/1/143/1041/LM-CMA-An-Alternative-to-L-BFGS-for-Large-Scale>`__

.. literalinclude:: ../../../../examples/optimizers/run_lmcma_example.py
   :language: python

LMMAES — Limited-Memory Matrix Adaptation Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.LMMAES.OriginalLMMAES`

Transform normal samples with a sequence of direction vectors learned at different time scales.

`Loshchilov et al. (2019) <https://ieeexplore.ieee.org/abstract/document/8410043>`__

.. literalinclude:: ../../../../examples/optimizers/run_lmmaes_example.py
   :language: python

DDCMA — Diagonal Decoding Covariance Matrix Adaptation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.DDCMA.OriginalDDCMA`

Adapt a diagonal decoder separately from the correlation matrix using active updates and condition-dependent damping.

`Akimoto and Hansen (2020) <https://direct.mit.edu/evco/article/28/3/405/94999/Diagonal-Acceleration-for-Covariance-Matrix>`__

.. literalinclude:: ../../../../examples/optimizers/run_ddcma_example.py
   :language: python

SGES — Search Gradient-based Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.SGES.OriginalSGES`

Use Gaussian log-likelihood scores and a separate variance-reducing baseline per parameter.

`Wierstra et al. (2014) <https://jmlr.org/papers/v15/wierstra14a.html>`__

.. literalinclude:: ../../../../examples/optimizers/run_sges_example.py
   :language: python

ONES — Original Natural Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.ONES.OriginalONES`

Estimate the natural gradient by least squares on the Gaussian scores, including an intercept.

`Wierstra et al. (2008) <https://ieeexplore.ieee.org/document/4631255>`__

.. literalinclude:: ../../../../examples/optimizers/run_ones_example.py
   :language: python

ENES — Exact Natural Evolution Strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.ENES.OriginalENES`

Apply the exact inverse Fisher matrix in triangular blocks, each with its own variance-reducing baseline.

`Sun et al. (2009) <https://doi.org/10.1145/1553374.1553522>`__

.. literalinclude:: ../../../../examples/optimizers/run_enes_example.py
   :language: python

SNES — Separable Natural Evolution Strategies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.SNES.OriginalSNES`

Learn independent log standard deviations with rank-shaped utilities in normalized coordinates.

`Schaul et al. (2011) <https://doi.org/10.1145/2001576.2001692>`__

.. literalinclude:: ../../../../examples/optimizers/run_snes_example.py
   :language: python

XNES — Exponential Natural Evolution Strategies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.XNES.OriginalXNES`

Exponentiate the symmetric natural gradient to update the full Gaussian transformation.

`Glasmachers et al. (2010) <https://doi.org/10.1145/1830483.1830557>`__

.. literalinclude:: ../../../../examples/optimizers/run_xnes_example.py
   :language: python

R1NES — Rank-One Natural Evolution Strategies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.R1NES.OriginalR1NES`

Learn a global scale and one principal direction, limiting the relative length of each direction update.

`Sun et al. (2011) <https://arxiv.org/abs/1106.1998>`__

.. literalinclude:: ../../../../examples/optimizers/run_r1nes_example.py
   :language: python

VDCMA — Vector-Diagonal Covariance Matrix Adaptation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.VDCMA.OriginalVDCMA`

Optimize a diagonal plus rank-one covariance with a restricted natural gradient and cumulative step control.

`Akimoto et al. (2014) <https://dl.acm.org/doi/abs/10.1145/2576768.2598258>`__

.. literalinclude:: ../../../../examples/optimizers/run_vdcma_example.py
   :language: python

VKDCMA — Adaptive Low-Rank Projection Covariance Matrix Adaptation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.VKDCMA.OriginalVKDCMA`

Project covariance updates onto an adaptive number of directions plus a diagonal and inject mirrored mean shifts.

`Akimoto and Hansen (2016) <https://link.springer.com/chapter/10.1007/978-3-319-45823-6_1>`__

.. literalinclude:: ../../../../examples/optimizers/run_vkdcma_example.py
   :language: python

COEA — Cooperative Coevolutionary Algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.COEA.OriginalCOEA`

Evolve one steady-state genetic population per coordinate and evaluate collaborators in the incumbent context.

`Potter and De Jong (2000) <https://direct.mit.edu/evco/article/8/1/1/859/Cooperative-Coevolution-An-Architecture-for>`__

.. literalinclude:: ../../../../examples/optimizers/run_coea_example.py
   :language: python

COSYNE — Cooperative Synapse Neuroevolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.COSYNE.OriginalCOSYNE`

Combine tournament crossover and mutation with independent, rank-biased permutations of each coordinate.

`Gomez et al. (2008) <https://jmlr.org/papers/v9/gomez08a.html>`__

.. literalinclude:: ../../../../examples/optimizers/run_cosyne_example.py
   :language: python

COCMA — Cooperative Coevolutionary Covariance Matrix Adaptation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.COCMA.OriginalCOCMA`

Optimize successive blocks with independent CMA-ES distributions, using the current best vector for the other variables.

`Mei et al. (2016) <https://dl.acm.org/doi/10.1145/2791291>`__

.. literalinclude:: ../../../../examples/optimizers/run_cocma_example.py
   :language: python

HCC — Hierarchical Cooperative Coevolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.evolutionary_based.HCC.OriginalHCC`

Alternate full-space LM-CMA updates with blockwise CMA-ES and feed improvements back into the upper distribution.

`Mei et al. (2016) <https://dl.acm.org/doi/10.1145/2791291>`__

.. literalinclude:: ../../../../examples/optimizers/run_hcc_example.py
   :language: python

Swarm
-----

SPSOL — Local Ring Particle Swarm Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.swarm_based.SPSOL.OriginalSPSOL`

Use the best personal record in each three-particle ring neighborhood and linearly decreasing inertia.

`Blackwell et al. (2018) <https://ieeexplore.ieee.org/abstract/document/8531770>`__

.. literalinclude:: ../../../../examples/optimizers/run_spsol_example.py
   :language: python

IPSO — Incremental Particle Swarm Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.swarm_based.IPSO.OriginalIPSO`

Start with a single particle and add one interpolated particle per sweep until the size limit is reached.

`De Oca et al. (2011) <https://ieeexplore.ieee.org/document/5582312>`__

.. literalinclude:: ../../../../examples/optimizers/run_ipso_example.py
   :language: python

CPSO — Cooperative Particle Swarm Optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.swarm_based.CPSO.OriginalCPSO`

Evolve one swarm per coordinate. Evaluate each coordinate in the current best full vector.

`Van den Bergh et al. (2004) <https://ieeexplore.ieee.org/document/1304845>`__

.. literalinclude:: ../../../../examples/optimizers/run_cpso_example.py
   :language: python

CCPSO2 — Cooperatively Coevolving Particle Swarm Optimizer 2
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.swarm_based.CCPSO2.OriginalCCPSO2`

Regroup coordinates on stagnation and sample around personal and ring bests with Cauchy and normal kernels.

`Li et al. (2012) <https://ieeexplore.ieee.org/document/5910380/>`__

.. literalinclude:: ../../../../examples/optimizers/run_ccpso2_example.py
   :language: python

Physics
-------

CoranaSA — Corana Simulated Annealing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.physics_based.CoranaSA.OriginalCoranaSA`

An epoch sweeps the axes. Tune proposal widths toward 40–60 percent acceptance and restart at the best point on cooling.

`Corana et al. (1987) <https://dl.acm.org/doi/abs/10.1145/29380.29864>`__

.. literalinclude:: ../../../../examples/optimizers/run_coranasa_example.py
   :language: python

ESA — Enhanced Simulated Annealing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.physics_based.ESA.OriginalESA`

Sweep a permutation of coordinates and adapt widths and temperature when the stage reaches its acceptance or trial quota.

`Siarry et al. (1997) <https://dl.acm.org/doi/abs/10.1145/264029.264043>`__

.. literalinclude:: ../../../../examples/optimizers/run_esa_example.py
   :language: python

NSA — Noisy Simulated Annealing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`mealpy.physics_based.NSA.OriginalNSA`

Compare fresh averages from both states. A zero sample count uses increasing Poisson replication at exponential arrival times.

`Bouttier et al. (2019) <https://www.jmlr.org/papers/v20/16-588.html>`__

.. literalinclude:: ../../../../examples/optimizers/run_nsa_example.py
   :language: python
