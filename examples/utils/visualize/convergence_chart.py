"""Save global and local fitness curves and per-epoch runtime.

The global-best curve records the best weighted fitness seen so far.
The local-best curve shows the best fitness in the current population at
each epoch, and can rise even on a minimization problem. The runtime
chart uses seconds per epoch and helps interpret uneven computational cost.

History.save_global_best_fitness_chart and its local counterpart accept
options such as title, color, linestyle, filename, and verbose.
"""

# Created by "Thieu" at 11:34, 11/07/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

if __package__:
    from .chart_problem import solve_chart_problem
else:
    from chart_problem import solve_chart_problem


def main():
    history = solve_chart_problem()
    history.save_global_best_fitness_chart(verbose=False)
    history.save_local_best_fitness_chart(verbose=False)
    history.save_runtime_chart(verbose=False)


if __name__ == "__main__":
    main()
