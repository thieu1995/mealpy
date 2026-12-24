"""Save the fitness, objective, runtime, diversity, and trajectory charts.

One weighted-objective run supplies data for all four kinds of measures.
Fitness tracks the weighted score, objectives show the individual
components, runtime measures time per epoch, and exploration and diversity
summarize population spread. The trajectory chart reads the saved
population and plots two coordinates for each selected agent.

The save methods write plot files to the working directory. Use filename
to change the destination, and verbose=True to display the chart.
"""

# Created by "Thieu" at 10:11, 16/03/2020 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

if __package__:
    from .chart_problem import solve_chart_problem
else:
    from chart_problem import solve_chart_problem


def main():
    history = solve_chart_problem(save_population=True)
    history.save_global_best_fitness_chart(verbose=False)
    history.save_local_best_fitness_chart(verbose=False)
    history.save_runtime_chart(verbose=False)
    history.save_global_objectives_chart(verbose=False)
    history.save_local_objectives_chart(verbose=False)
    history.save_exploration_exploitation_chart(verbose=False)
    history.save_diversity_chart(algorithm_name="OriginalBBO", verbose=False)
    history.save_trajectory_chart(list_agent_idx=(3, 5), selected_dimensions=(1, 2), verbose=False)


if __name__ == "__main__":
    main()
