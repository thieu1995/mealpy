"""Save the trajectories of agents 1, 3, and 5 in dimension 3.

Enable save_population so History can recover positions at every epoch.
Agent and dimension indices passed to save_trajectory_chart start at 1.
This example plots coordinate 3 for the slots numbered 1, 3, and 5.
The horizontal axis is the epoch. Pass two selected dimensions to plot
positions in a plane. Population slots refer to the order in each saved
population, which can change during the run.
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
    history = solve_chart_problem(save_population=True)
    history.save_trajectory_chart(list_agent_idx=(1, 3, 5), selected_dimensions=(3,), verbose=False)


if __name__ == "__main__":
    main()
