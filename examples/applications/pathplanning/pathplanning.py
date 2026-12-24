"""Find a short 2D route between fixed endpoints around circular obstacles.

The start and finish are fixed. The optimizer chooses only the coordinates
of interior waypoints. A quadratic spline interpolates through the
waypoints and is sampled at equally spaced parameter values. The code
estimates the route length by summing distances between neighboring samples.

For each circular obstacle, the closest sampled point determines how far
the route enters the circle. The cost adds a penalty for this penetration
and for samples beyond the map boundary. A spline can leave the map or
cross an obstacle between its waypoints, so the cost checks the sampled
path instead of only the waypoints. Sampling approximates continuous
clearance.

Background paper
https://link.springer.com/article/10.1007/s10489-018-1384-y
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

from mealpy import FloatVar, GWO


class PathPlanning:
    def __init__(self, start, end, n_waypoints, obstacles, radius=20.0):
        self.start = np.asarray(start)
        self.end = np.asarray(end)
        self.n_waypoints = n_waypoints
        self.obstacles = np.asarray(obstacles)
        self.radius = radius

    def path(self, solution):
        waypoints = np.vstack((self.start, solution.reshape(self.n_waypoints, 2), self.end))
        t = np.linspace(0, 1, len(waypoints))
        interpolate = interp1d(t, waypoints, axis=0, kind="quadratic")
        return interpolate(np.linspace(0, 1, 1 + 50 * (len(waypoints) - 1)))

    def objective(self, solution):
        path = self.path(solution)
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        # Rows are sampled path points and columns are obstacle centers.
        distances = np.linalg.norm(path[:, None, :] - self.obstacles, axis=2)
        penetration = np.maximum(0, self.radius - distances.min(axis=0))
        outside = np.maximum(0, -path) + np.maximum(0, path - 150)
        return float(length + 100 * (penetration.sum() + outside.max()))

    def plot(self, solution):
        path = self.path(solution)
        _, axes = plt.subplots()
        axes.plot(path[:, 0], path[:, 1], label="Route")
        for center in self.obstacles:
            axes.add_patch(plt.Circle(center, self.radius, color="tab:red", alpha=0.25))
        axes.set(xlim=(0, 150), ylim=(0, 150), aspect="equal", xlabel="x (m)", ylabel="y (m)")
        axes.legend()
        plt.show()


def main():
    planner = PathPlanning(start=(0, 0), end=(150, 150), n_waypoints=3, obstacles=[(50, 50), (95, 75), (100, 115)])
    problem = {
        "obj_func": planner.objective,
        "bounds": FloatVar(lb=[0.0] * (2 * planner.n_waypoints), ub=[150.0] * (2 * planner.n_waypoints)),
        "minmax": "min",
        "log_to": None,
    }
    model = GWO.OriginalGWO(epoch=60, pop_size=40)
    best = model.solve(problem, seed=42)
    print(f"Interior waypoints = {best.solution.reshape(-1, 2)}")
    print(f"Penalized route cost = {best.target.fitness:.3f}")
    planner.plot(best.solution)


if __name__ == "__main__":
    main()
