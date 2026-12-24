#!/usr/bin/env python
# Created by "Thieu" at 05:05, 08/09/2022 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Run a named optimizer with an example set of constructor parameters.

Each preset shows the constructor arguments for one optimizer variant.
DEFAULTS supplies the common number of epochs and population size.
The values in a named preset override those defaults, and any remaining
parameters take their defaults from the optimizer class.

Run with --list to find a class by name, or pass its name to run that
preset on the same 30-dimensional Sphere problem. This catalog
illustrates how to configure the classes. Its values are starting points
for experimentation.
"""

import argparse

import numpy as np

from mealpy import FloatVar, get_all_optimizers


DEFAULTS = {"epoch": 20, "pop_size": 50}
PRESETS = {
    # Bio based
    "DevBBO": dict(p_m=0.01, n_elites=2),
    "OriginalBBO": dict(p_m=0.01, n_elites=2),
    "OriginalEOA": dict(p_c=0.9, p_m=0.01, n_best=2, alpha=0.98, beta=0.9, gama=0.9),
    "OriginalIWO": dict(seed_min=3, seed_max=9, exponent=3, sigma_start=0.6, sigma_end=0.01),
    "DevSBO": dict(alpha=0.9, p_m=0.05, psw=0.02),
    "OriginalSBO": dict(alpha=0.9, p_m=0.05, psw=0.02),
    "DevSMA": dict(p_t=0.03),
    "OriginalSMA": dict(p_t=0.03),
    "DevVCS": dict(lamda=0.5, sigma=0.3),
    "OriginalVCS": dict(lamda=0.5, sigma=0.3),
    "OriginalWHO": dict(
        n_explore_step=3, n_exploit_step=3, eta=0.15, p_hi=0.9, local_alpha=0.9, local_beta=0.3,
        global_alpha=0.2, global_beta=0.8, delta_w=2.0, delta_c=2.0,
    ),

    # Evolutionary based
    "OriginalCRO": dict(po=0.4, Fb=0.9, Fa=0.1, Fd=0.1, Pd=0.5, GCR=0.1, gamma_min=0.02, gamma_max=0.2, n_trials=5),
    "OCRO": dict(
        po=0.4, Fb=0.9, Fa=0.1, Fd=0.1, Pd=0.5, GCR=0.1, gamma_min=0.02, gamma_max=0.2, n_trials=5,
        restart_count=5,
    ),
    "OriginalDE": dict(wf=0.1, cr=0.9, strategy=0),
    "JADE": dict(miu_f=0.5, miu_cr=0.5, pt=0.1, ap=0.1),
    "SADE": dict(),
    "OriginalSHADE": dict(miu_f=0.5, miu_cr=0.5),
    "DevL_SHADE": dict(miu_f=0.5, miu_cr=0.5),
    "SAP_DE": dict(branch='ABS'),
    "OriginalEP": dict(bout_size=0.05),
    "LevyEP": dict(bout_size=0.05),
    "OriginalES": dict(lamda=0.75),
    "LevyES": dict(lamda=0.75),
    "OriginalFPA": dict(p_s=0.8, levy_multiplier=0.2),
    "BaseGA": dict(pc=0.9, pm=0.05),
    "SingleGA": dict(pc=0.9, pm=0.8, selection='roulette', crossover='uniform', mutation='swap'),
    "MultiGA": dict(pc=0.9, pm=0.05, selection='roulette', crossover='uniform', mutation='swap'),
    "OriginalMA": dict(pc=0.85, pm=0.15, p_local=0.5, max_local_gens=10, bits_per_param=4),

    # Human based
    "DevBRO": dict(threshold=3),
    "OriginalBRO": dict(threshold=3),
    "OriginalBSO": dict(m_clusters=5, p1=0.2, p2=0.8, p3=0.4, p4=0.5, slope=20),
    "ImprovedBSO": dict(m_clusters=5, p1=0.2, p2=0.8, p3=0.4, p4=0.5),
    "OriginalCA": dict(accepted_rate=0.15),
    "DevCHIO": dict(brr=0.15, max_age=3),
    "OriginalCHIO": dict(brr=0.15, max_age=3),
    "DevFBIO": dict(),
    "OriginalFBIO": dict(),
    "DevGSKA": dict(pb=0.1, kr=0.9),
    "OriginalGSKA": dict(pb=0.1, kf=0.5, kr=0.9, kg=5),
    "OriginalICA": dict(
        empire_count=5, assimilation_coeff=1.5, revolution_prob=0.05, revolution_rate=0.1,
        revolution_step_size=0.1, zeta=0.1,
    ),
    "DevLCO": dict(r1=2.35),
    "OriginalLCO": dict(r1=2.35),
    "ImprovedLCO": dict(),
    "DevQSA": dict(),
    "OriginalQSA": dict(),
    "OppoQSA": dict(),
    "LevyQSA": dict(),
    "ImprovedQSA": dict(),
    "DevSARO": dict(se=0.5, mu=15),
    "OriginalSARO": dict(se=0.5, mu=15),
    "OriginalSSDO": dict(),
    "ETLBO": dict(),
    "OriginalTLO": dict(),
    "ImprovedTLO": dict(n_teachers=5),

    # Math based
    "OriginalAOA": dict(alpha=5, miu=0.5, moa_min=0.2, moa_max=0.9),
    "OriginalCEM": dict(n_best=20, alpha=0.7),
    "OriginalCGO": dict(),
    "OriginalGBO": dict(pr=0.5, beta_min=0.2, beta_max=1.2),
    "OriginalHC": dict(neighbour_size=50),
    "SwarmHC": dict(neighbour_size=10),
    "OriginalPSS": dict(acceptance_rate=0.8, sampling_method='LHS'),
    "OriginalSCA": dict(),
    "DevSCA": dict(),

    # Music based
    "DevHS": dict(c_r=0.95, pa_r=0.05),
    "OriginalHS": dict(c_r=0.95, pa_r=0.05),

    # System based
    "OriginalAEO": dict(),
    "EnhancedAEO": dict(),
    "ModifiedAEO": dict(),
    "ImprovedAEO": dict(),
    "AugmentedAEO": dict(),
    "DevGCO": dict(cr=0.7, wf=1.25),
    "OriginalGCO": dict(cr=0.7, wf=1.25),
    "OriginalWCA": dict(nsr=4, wc=2.0, dmax=1e-06),

    # Physics based
    "OriginalArchOA": dict(c1=2, c2=5, c3=2, c4=0.5, acc_max=0.9, acc_min=0.1),
    "OriginalASO": dict(alpha=50, beta=0.2),
    "OriginalEFO": dict(r_rate=0.3, ps_rate=0.85, p_field=0.1, n_field=0.45),
    "DevEFO": dict(r_rate=0.3, ps_rate=0.85, p_field=0.1, n_field=0.45),
    "OriginalEO": dict(),
    "AdaptiveEO": dict(),
    "ModifiedEO": dict(),
    "OriginalHGSO": dict(n_clusters=3),
    "OriginalMVO": dict(wep_min=0.2, wep_max=1.0),
    "OriginalNRO": dict(),
    "OriginalSA": dict(temp_init=1000, step_size=0.1),
    "SwarmSA": dict(
        max_sub_iter=5, t0=1000, t1=1, move_count=5, mutation_rate=0.1, mutation_step_size=0.1,
        mutation_step_size_damp=0.99,
    ),
    "OriginalTWO": dict(),
    "OppoTWO": dict(),
    "LevyTWO": dict(),
    "EnhancedTWO": dict(),
    "OriginalWDO": dict(RT=3, g_c=0.2, alp=0.4, c_e=0.4, max_v=0.3),

    # Swarm based
    "OriginalABC": dict(n_limits=25),
    "OriginalACOR": dict(sample_count=25, intent_factor=0.5, zeta=1.0),
    "OriginalALO": dict(),
    "OriginalAO": dict(),
    "DevALO": dict(),
    "OriginalBA": dict(loudness=0.8, pulse_rate=0.95, pf_min=0.0, pf_max=10.0),
    "AdaptiveBA": dict(loudness_min=1.0, loudness_max=2.0, pr_min=0.15, pr_max=0.85, pf_min=0.0, pf_max=10.0),
    "DevBA": dict(pulse_rate=0.95, pf_min=0.0, pf_max=10.0),
    "OriginalBeesA": dict(
        selected_site_ratio=0.5, elite_site_ratio=0.4, selected_site_bee_ratio=0.1, elite_site_bee_ratio=2.0,
        dance_radius=0.1, dance_reduction=0.99,
    ),
    "ProbBeesA": dict(recruited_bee_ratio=0.1, dance_radius=0.1, dance_reduction=0.99),
    "OriginalBES": dict(a_factor=10, R_factor=1.5, alpha=2.0, c1=2.0, c2=2.0),
    "OriginalBFO": dict(Ci=0.01, Ped=0.25, Nc=5, Ns=4, d_attract=0.1, w_attract=0.2, h_repels=0.1, w_repels=10),
    "ABFO": dict(C_s=0.1, C_e=0.001, Ped=0.01, Ns=4, N_adapt=4, N_split=40),
    "OriginalBSA": dict(ff=10, pff=0.8, c1=1.5, c2=1.5, a1=1.0, a2=1.0, fc=0.5),
    "OriginalCOA": dict(n_coyotes=5),
    "OriginalCSA": dict(p_a=0.3),
    "OriginalCSO": dict(
        mixture_ratio=0.15, smp=5, spc=False, cdc=0.8, srd=0.15, c1=0.4, w_min=0.4, w_max=0.9,
        selected_strategy=1,
    ),
    "OriginalDO": dict(),
    "OriginalEHO": dict(alpha=0.5, beta=0.5, n_clans=5),
    "OriginalFA": dict(max_sparks=20, p_a=0.04, p_b=0.8, max_ea=40, m_sparks=5),
    "OriginalFFA": dict(gamma=0.001, beta_base=2, alpha=0.2, alpha_damp=0.99, delta=0.05, exponent=2),
    "OriginalFOA": dict(),
    "DevFOA": dict(),
    "WhaleFOA": dict(),
    "OriginalGOA": dict(c_min=4e-05, c_max=1.0),
    "OriginalGWO": dict(),
    "RW_GWO": dict(),
    "OriginalHGS": dict(PUP=0.08, LH=10000),
    "OriginalHHO": dict(),
    "OriginalJA": dict(),
    "DevJA": dict(),
    "LevyJA": dict(),
    "OriginalMFO": dict(),
    "OriginalMRFO": dict(somersault_range=2.0),
    "OriginalMSA": dict(n_best=5, partition=0.5, max_step_size=1.0),
    "ImprovedNMRA": dict(pb=0.75, pm=0.01),
    "OriginalNMRA": dict(pb=0.75),
    "OriginalPFA": dict(),
    "OriginalPSO": dict(c1=2.05, c2=2.05, w=0.4),
    "P_PSO": dict(),
    "HPSO_TVAC": dict(ci=0.5, cf=0.0),
    "C_PSO": dict(c1=2.05, c2=2.05, w_min=0.4, w_max=0.9),
    "CL_PSO": dict(c_local=1.2, w_min=0.4, w_max=0.9, max_flag=7),
    "OriginalSFO": dict(pp=0.1, AP=4.0, epsilon=0.0001),
    "ImprovedSFO": dict(pp=0.1),
    "OriginalSHO": dict(h_factor=5.0, n_trials=10),
    "OriginalSLO": dict(),
    "ModifiedSLO": dict(),
    "ImprovedSLO": dict(c1=1.2, c2=1.2),
    "OriginalSRSR": dict(),
    "OriginalSSA": dict(ST=0.8, PD=0.2, SD=0.1),
    "DevSSA": dict(ST=0.8, PD=0.2, SD=0.1),
    "OriginalSSO": dict(),
    "DevSSpiderA": dict(r_a=1.0, p_c=0.7, p_m=0.1),
    "OriginalSSpiderO": dict(fp_min=0.65, fp_max=0.9),
    "OriginalWOA": dict(),
    "HI_WOA": dict(feedback_max=10),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optimizer", nargs="?", default="OriginalBBO", help="Optimizer class name")
    parser.add_argument("--list", action="store_true", help="List optimizer presets")
    args = parser.parse_args()
    if args.list:
        print("\n".join(sorted(PRESETS)))
        return
    if args.optimizer not in PRESETS:
        parser.error(f"unknown optimizer preset {args.optimizer!r}. Run with --list to see all presets.")

    optimizer_class = get_all_optimizers(verbose=False)[args.optimizer]
    model = optimizer_class(**{**DEFAULTS, **PRESETS[args.optimizer]})
    problem = {
        "obj_func": lambda solution: np.sum(solution ** 2),
        "bounds": FloatVar(lb=[-10.0] * 30, ub=[10.0] * 30),
        "minmax": "min",
        "log_to": None,
    }
    best = model.solve(problem, seed=42)
    print(model)
    print(f"Best fitness = {best.target.fitness:.6g}")


if __name__ == "__main__":
    main()
