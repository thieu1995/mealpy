"""Save the individual objective curves before weighting.

The solver uses one weighted fitness to choose agents, and History
retains each objective component separately. The global and local
objective charts show how those components change for the same agents
that appear in the corresponding fitness charts. An objective component
can worsen while the weighted fitness improves.
"""

# Created by "Thieu" at 11:35, 11/07/2021 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

if __package__:
    from .chart_problem import solve_chart_problem
else:
    from chart_problem import solve_chart_problem


def main():
    history = solve_chart_problem()
    history.save_global_objectives_chart(verbose=False)
    history.save_local_objectives_chart(verbose=False)


if __name__ == "__main__":
    main()
