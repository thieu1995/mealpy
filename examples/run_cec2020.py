"""Exercise the five new CEC 2020 optimizers on one problem per track.

RC17 is a continuous spring design problem and runs without external data.
For the five-dimensional F1 problem, pass --input-data with the directory
containing the CEC 2020 shift_data_1.txt and M_1_D5.txt benchmark files.
"""

import argparse
from pathlib import Path
import numpy as np
from mealpy import AGSK, COLSHADE, EnMODE, EsCMAgES, FloatVar, J2020


def bent_cigar_problem(data):
    """CEC 2020 F1 in five dimensions with the supplied shift and rotation."""
    shift = np.loadtxt(data / "shift_data_1.txt").ravel()[:5]
    rotation = np.loadtxt(data / "M_1_D5.txt").reshape(5, 5)

    def objective(x):
        z = rotation @ (x - shift)
        return 100 + z[0] ** 2 + 1e6 * (z[1:] @ z[1:])

    return dict(bounds=FloatVar(lb=[-100.] * 5, ub=[100.] * 5), obj_func=objective, log_to=None)


def spring_weight(x):
    """RC17 minimizes the weight of a spring with three continuous design variables."""
    wire, coil, turns = x
    return wire ** 2 * coil * (turns + 2)


def spring_constraints(x):
    """Deflection, stress, surge frequency and diameter limits must all be met."""
    wire, coil, turns = x
    return [
        1 - coil ** 3 * turns / (71785 * wire ** 4),
        (4 * coil ** 2 - wire * coil) / (12566 * wire ** 3 * (coil - wire)) + 1 / (5108 * wire ** 2) - 1,
        1 - 140.45 * wire / (coil ** 2 * turns),
        (wire + coil) / 1.5 - 1,
    ]


def run(problem, optimizers, budget, seed):
    for cls, size in optimizers:
        model = cls(epoch=30000, pop_size=size)
        best = model.solve(problem, seed=seed, termination={"max_fe": budget})
        if model.nfe_counter != budget or not np.isclose(best.target.fitness, problem["obj_func"](best.solution)):
            raise RuntimeError(f"Check the evaluation count and objective for {cls.__name__}")
        violation = getattr(best, "violation", 0.)
        print(f"{cls.__name__}  evaluations={model.nfe_counter}  objective={best.target.fitness:.12g}  violation={violation:.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-data", type=Path, help="Directory with shift_data_1.txt and M_1_D5.txt for F1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.input_data:
        print("F1, shifted and rotated Bent Cigar")
        run(bent_cigar_problem(args.input_data), [(AGSK.OriginalAGSK, 100), (J2020.OriginalJ2020, 40)], 50000, args.seed)
    print("RC17, tension/compression spring")
    spring = dict(bounds=FloatVar(lb=[0.05, 0.25, 2.], ub=[2., 1.3, 15.]), obj_func=spring_weight,
                  constraints=spring_constraints, log_to=None)
    run(spring, [(COLSHADE.OriginalCOLSHADE, 54), (EnMODE.OriginalEnMODE, 200), (EsCMAgES.OriginalEsCMAgES, 7)], 100000, args.seed)
