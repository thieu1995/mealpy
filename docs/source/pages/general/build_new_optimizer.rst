===================
Build New Optimizer
===================

The figure below shows the flow of the Optimizer class and which methods can be overridden and which methods should not be overridden to take advantage of
the Optimizer class.


.. image:: /_static/images/mealpy_flow.png


Based on this flow, we have created an example in "examples/build_new_optimizer.py" to show you how to do this in code.

The example defines a simple population-based optimizer for a Sphere problem. It shows the three parts a contributor usually implements.

1. Validate and register constructor parameters. Set ``sort_flag`` when the algorithm relies on processing the population by fitness rank.
2. Use ``initialize_variables()`` to prepare state that depends on the current problem. The base class initializes the population, including any starting solutions supplied to ``solve()``.
3. Implement ``evolve()`` to propose new solutions. The example uses random restarts and moves around the current best. Correct a proposal before passing it to ``generate_agent()`` so the fitness corresponds to the corrected solution. Compare the candidate and the current agent using the problem's optimization direction.

The final section constructs the Sphere problem, runs the optimizer with a seed, and reads the returned agent's solution and fitness.

.. literalinclude:: ../../../../examples/build_new_optimizer.py
   :language: python
   :start-at: """Implement an optimizer
