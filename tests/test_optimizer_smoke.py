"""Exercise the public solve entry point for optimizer variants."""

import numpy as np
import pytest

from mealpy import (
    ABC, ACOR, AEO, ALO, AO, AOA, ArchOA, ASO, BA, BBO, BeesA, BES, BFO, BRO, BSA, BSO, BWO, BWOA, CA, CEM,
    CGO, CHIO, COA, CRO, CSA, CSO, DandelionO, DE, DO, EFO, EHO, EO, EOA, EP, ES, FA, FBIO, FFA, FOA, FPA, GA,
    GBO, GCO, GJA, GOA, GRSA, GSKA, GWO, HC, HGS, HGSO, HHO, HS, ICA, IWO, JA, KOA, LCO, LSO, MA, MFO, MRFO,
    MSA, MVO, NMRA, NRO, OSA, PFA, PSO, PSS, QSA, SA, SARO, SBO, SBOA, SCA, SFO, SHADE, SHO, SLO, SMA, SRSR,
    SSA, SSDO, SSO, SSpiderA, SSpiderO, TLO, TS, TSeedA, TWO, VCS, WCA, WDO, WHO, WOA,
    Adam, BFGS, EfficientGO, FEP, FRCG, FROFI, GPSO, L2SMEA, NelderMead, OFA, RMSProp, SACCEAMII, SACOSO,
    SADESammon, SAMSO, SD, SQP, AGSK, COLSHADE, EnMODE, EsCMAgES, J2020, FloatVar, Optimizer,
)


def optimizer_case(optimizer, *, symmetric=False, **parameters):
    return pytest.param(optimizer, parameters, symmetric, id=optimizer.__name__)


OPTIMIZER_CASES = [
    # Bio based
    optimizer_case(BBO.OriginalBBO, epoch=10, pop_size=50, p_m=0.01, n_elites=2),
    optimizer_case(BBO.DevBBO, epoch=10, pop_size=50, p_m=0.01, n_elites=3),
    optimizer_case(EOA.OriginalEOA, epoch=10, pop_size=50, p_c=0.9, p_m=0.01, n_best=2, alpha=0.98, beta=0.9, gama=0.9),
    optimizer_case(
        IWO.OriginalIWO,
        epoch=10, pop_size=50, seed_min=2, seed_max=10, exponent=2, sigma_start=1.0, sigma_end=0.01,
    ),
    optimizer_case(SBO.OriginalSBO, symmetric=True, epoch=10, pop_size=50, alpha=0.94, p_m=0.05, psw=0.02),
    optimizer_case(SBO.DevSBO, symmetric=True, epoch=10, pop_size=50, alpha=0.94, p_m=0.05, psw=0.02),
    optimizer_case(SBOA.OriginalSBOA, symmetric=True, epoch=10, pop_size=50),
    optimizer_case(SMA.OriginalSMA, symmetric=True, epoch=10, pop_size=50, p_t=0.05),
    optimizer_case(SMA.DevSMA, symmetric=True, epoch=10, pop_size=50, p_t=0.05),
    optimizer_case(TSeedA.OriginalTSeedA, symmetric=True, epoch=10, pop_size=50, st=0.1),
    optimizer_case(VCS.OriginalVCS, symmetric=True, epoch=10, pop_size=50, lamda=0.5, sigma=0.3),
    optimizer_case(VCS.DevVCS, symmetric=True, epoch=10, pop_size=50, lamda=0.5, sigma=0.3),
    optimizer_case(
        WHO.OriginalWHO,
        symmetric=True, epoch=10, pop_size=50, n_explore_step=3, n_exploit_step=3, eta=0.15, p_hi=0.9,
        local_alpha=0.9, local_beta=0.3, global_alpha=0.2, global_beta=0.8, delta_w=2.0, delta_c=2.0,
    ),

    # Evolutionary based
    optimizer_case(EnMODE.OriginalEnMODE, epoch=5, pop_size=16),
    optimizer_case(FEP.OriginalFEP, epoch=3, pop_size=12),
    optimizer_case(FROFI.OriginalFROFI, epoch=3, pop_size=12),
    optimizer_case(L2SMEA.OriginalL2SMEA, epoch=2, pop_size=12, n_lines=3, inner_epoch=3),
    optimizer_case(SACCEAMII.OriginalSACCEAMII, epoch=2, group_size=2, inner_epoch=3),
    optimizer_case(SADESammon.OriginalSADESammon, epoch=2, pop_size=12),
    optimizer_case(BWOA.OriginalBWOA, epoch=10, pop_size=50, pp=0.6, cr=0.44, pm=0.4),
    optimizer_case(
        CRO.OriginalCRO,
        epoch=10, pop_size=50, po=0.4, Fb=0.9, Fa=0.1, Fd=0.1, Pd=0.1, GCR=0.1, gamma_min=0.02, gamma_max=0.2,
        n_trials=5,
    ),
    optimizer_case(
        CRO.OCRO,
        epoch=10, pop_size=50, po=0.4, Fb=0.9, Fa=0.1, Fd=0.1, Pd=0.1, GCR=0.1, gamma_min=0.02, gamma_max=0.2,
        n_trials=5, restart_count=3,
    ),
    optimizer_case(DE.OriginalDE, epoch=10, pop_size=50, wf=0.1, cr=0.9, strategy=5),
    optimizer_case(DE.JADE, epoch=20, pop_size=50, miu_f=0.5, miu_cr=0.5, pt=0.1, ap=0.1),
    optimizer_case(DE.SADE, epoch=20, pop_size=50),
    optimizer_case(DE.SAP_DE, epoch=20, pop_size=50, branch='ABS'),
    optimizer_case(EP.OriginalEP, epoch=10, pop_size=50, bout_size=0.2),
    optimizer_case(EP.LevyEP, epoch=20, pop_size=50, bout_size=0.2),
    optimizer_case(ES.OriginalES, epoch=10, pop_size=50, lamda=0.7),
    optimizer_case(ES.LevyES, epoch=20, pop_size=50, lamda=0.7),
    optimizer_case(FPA.OriginalFPA, epoch=10, pop_size=50, p_s=0.8, levy_multiplier=0.2),
    optimizer_case(GA.BaseGA, epoch=10, pop_size=50, pc=0.9, pm=0.01),
    optimizer_case(
        MA.OriginalMA,
        epoch=10, pop_size=50, pc=0.85, pm=0.15, p_local=0.5, max_local_gens=20, bits_per_param=4,
    ),
    optimizer_case(SHADE.OriginalSHADE, epoch=20, pop_size=50, miu_f=0.5, miu_cr=0.5),
    optimizer_case(SHADE.L_SHADE, epoch=20, pop_size=50, miu_f=0.5, miu_cr=0.5),

    # CEC 2020 podium entries
    optimizer_case(AGSK.OriginalAGSK, epoch=5, pop_size=24),
    optimizer_case(COLSHADE.OriginalCOLSHADE, epoch=5, pop_size=16),
    optimizer_case(EsCMAgES.OriginalEsCMAgES, epoch=5, pop_size=12),
    optimizer_case(J2020.OriginalJ2020, epoch=5, pop_size=24),

    # Human based
    optimizer_case(BRO.OriginalBRO, epoch=100, pop_size=50, threshold=1),
    optimizer_case(BRO.DevBRO, epoch=10, pop_size=50, threshold=1),
    optimizer_case(BSO.OriginalBSO, epoch=100, pop_size=50, m_clusters=5, p1=0.25, p2=0.5, p3=0.75, p4=0.5),
    optimizer_case(BSO.ImprovedBSO, epoch=10, pop_size=50, m_clusters=5, p1=0.25, p2=0.5, p3=0.75, p4=0.5, slope=30),
    optimizer_case(CA.OriginalCA, epoch=10, pop_size=50, accepted_rate=0.15),
    optimizer_case(CHIO.OriginalCHIO, epoch=10, pop_size=50, brr=0.15, max_age=2),
    optimizer_case(CHIO.DevCHIO, epoch=10, pop_size=50, brr=0.15, max_age=1),
    optimizer_case(FBIO.OriginalFBIO, epoch=10, pop_size=50),
    optimizer_case(FBIO.DevFBIO, epoch=10, pop_size=50),
    optimizer_case(GSKA.OriginalGSKA, epoch=10, pop_size=50, pb=0.1, kf=0.5, kr=0.9, kg=2),
    optimizer_case(GSKA.DevGSKA, epoch=10, pop_size=50, pb=0.1, kr=0.7),
    optimizer_case(
        ICA.OriginalICA,
        epoch=10, pop_size=50, empire_count=5, assimilation_coeff=1.5, revolution_prob=0.05, revolution_rate=0.1,
        revolution_step_size=0.1, zeta=0.1,
    ),
    optimizer_case(LCO.OriginalLCO, epoch=10, pop_size=50, r1=2.35),
    optimizer_case(LCO.DevLCO, epoch=10, pop_size=50, r1=2.35),
    optimizer_case(LCO.ImprovedLCO, epoch=10, pop_size=50),
    optimizer_case(QSA.DevQSA, epoch=10, pop_size=50),
    optimizer_case(QSA.OriginalQSA, epoch=10, pop_size=50),
    optimizer_case(QSA.OppoQSA, epoch=10, pop_size=50),
    optimizer_case(QSA.LevyQSA, epoch=10, pop_size=50),
    optimizer_case(QSA.ImprovedQSA, epoch=10, pop_size=50),
    optimizer_case(SARO.DevSARO, epoch=10, pop_size=50, se=0.5, mu=5),
    optimizer_case(SARO.OriginalSARO, epoch=10, pop_size=50, se=0.5, mu=25),
    optimizer_case(SSDO.OriginalSSDO, epoch=10, pop_size=50),
    optimizer_case(TLO.ETLBO, epoch=10, pop_size=50, elite_size=3),
    optimizer_case(TLO.OriginalTLO, epoch=10, pop_size=50),
    optimizer_case(TLO.ImprovedTLO, epoch=10, pop_size=50, n_teachers=5),

    # Math based
    optimizer_case(Adam.OriginalAdam, epoch=5),
    optimizer_case(BFGS.OriginalBFGS, epoch=5),
    optimizer_case(EfficientGO.OriginalEfficientGO, epoch=2, pop_size=12, inner_evals=50),
    optimizer_case(FRCG.OriginalFRCG, epoch=5),
    optimizer_case(NelderMead.OriginalNelderMead, epoch=5),
    optimizer_case(RMSProp.OriginalRMSProp, epoch=5),
    optimizer_case(SD.OriginalSD, epoch=5),
    optimizer_case(SQP.OriginalSQP, epoch=5),
    optimizer_case(AOA.OriginalAOA, epoch=100, pop_size=50, alpha=5, miu=0.5, moa_min=0.2, moa_max=0.9),
    optimizer_case(CEM.OriginalCEM, epoch=100, pop_size=50, n_best=25, alpha=0.7),
    optimizer_case(CGO.OriginalCGO, epoch=100, pop_size=50),
    optimizer_case(GBO.OriginalGBO, epoch=100, pop_size=50),
    optimizer_case(HC.OriginalHC, epoch=100, pop_size=50, neighbour_size=5),
    optimizer_case(HC.SwarmHC, epoch=100, pop_size=50, neighbour_size=10),
    optimizer_case(PSS.OriginalPSS, epoch=100, pop_size=50, acceptance_rate=0.9, sampling_method='LHS'),
    optimizer_case(SCA.OriginalSCA, epoch=100, pop_size=50),
    optimizer_case(SCA.DevSCA, epoch=100, pop_size=50),
    optimizer_case(TS.OriginalTS, epoch=100, pop_size=2, tabu_size=5, neighbour_size=10, perturbation_scale=0.05),

    # Music based
    optimizer_case(HS.OriginalHS, epoch=100, pop_size=50),
    optimizer_case(HS.DevHS, epoch=100, pop_size=50),

    # Physics based
    optimizer_case(ASO.OriginalASO, epoch=100, pop_size=50, alpha=50, beta=0.2),
    optimizer_case(ArchOA.OriginalArchOA, epoch=100, pop_size=50, c1=2, c2=6, c3=2, c4=0.5, acc_max=0.9, acc_min=0.1),
    optimizer_case(EFO.DevEFO, epoch=100, pop_size=50, r_rate=0.3, ps_rate=0.85, p_field=0.1, n_field=0.45),
    optimizer_case(EFO.OriginalEFO, epoch=100, pop_size=50, r_rate=0.3, ps_rate=0.85, p_field=0.1, n_field=0.45),
    optimizer_case(EO.OriginalEO, epoch=100, pop_size=50),
    optimizer_case(EO.ModifiedEO, epoch=100, pop_size=50),
    optimizer_case(EO.AdaptiveEO, epoch=100, pop_size=50),
    optimizer_case(GRSA.OriginalGRSA, epoch=100, pop_size=50, n_geometry=5, w_max=0.9, w_min=0.1, g_max=0.5, g_min=0.1),
    optimizer_case(HGSO.OriginalHGSO, epoch=100, pop_size=50, n_clusters=3),
    optimizer_case(KOA.OriginalKOA, epoch=25, pop_size=15, tc=3, lamda=15, mu0=0.1),
    optimizer_case(LSO.OriginalLSO, epoch=100, pop_size=50, Ps=0.05, Pe=0.6, Ph=0.4, B=0.05),
    optimizer_case(LSO.DevLSO, epoch=100, pop_size=50, Ps=0.05, Pe=0.6, B=0.05),
    optimizer_case(MVO.DevMVO, epoch=100, pop_size=50, wep_min=0.2, wep_max=1.0),
    optimizer_case(MVO.OriginalMVO, epoch=100, pop_size=50, wep_min=0.2, wep_max=1.0),
    optimizer_case(NRO.OriginalNRO, epoch=100, pop_size=50),
    optimizer_case(SA.OriginalSA, epoch=100, pop_size=50),
    optimizer_case(SA.GaussianSA, epoch=100, pop_size=20),
    optimizer_case(SA.SwarmSA, epoch=100, pop_size=50),
    optimizer_case(TWO.OriginalTWO, epoch=100, pop_size=50),
    optimizer_case(TWO.OppoTWO, epoch=100, pop_size=50),
    optimizer_case(TWO.LevyTWO, epoch=100, pop_size=50),
    optimizer_case(TWO.EnhancedTWO, epoch=100, pop_size=50),
    optimizer_case(WDO.OriginalWDO, epoch=100, pop_size=50, RT=3, g_c=0.2, alp=0.4, c_e=0.4, max_v=0.3),

    # Swarm based
    optimizer_case(GPSO.OriginalGPSO, epoch=3, pop_size=12),
    optimizer_case(OFA.OriginalOFA, epoch=3, pop_size=12),
    optimizer_case(SACOSO.OriginalSACOSO, epoch=3, pop_size=12, n_fes=4),
    optimizer_case(SAMSO.OriginalSAMSO, epoch=3, pop_size=12),
    optimizer_case(ABC.OriginalABC, epoch=10, pop_size=50, n_limits=50),
    optimizer_case(ACOR.OriginalACOR, epoch=10, pop_size=50, sample_count=25, intent_factor=0.5, zeta=1.0),
    optimizer_case(ALO.OriginalALO, epoch=10, pop_size=50),
    optimizer_case(AO.OriginalAO, epoch=10, pop_size=50),
    optimizer_case(BA.OriginalBA, epoch=10, pop_size=50, loudness=0.8, pulse_rate=0.95, pf_min=0.1, pf_max=10.0),
    optimizer_case(
        BA.AdaptiveBA,
        epoch=10, pop_size=50, loudness_min=1.0, loudness_max=2.0, pr_min=0.15, pr_max=0.85, pf_min=-2.5,
        pf_max=10.0,
    ),
    optimizer_case(BA.DevBA, epoch=10, pop_size=50, pulse_rate=0.95, pf_min=0.0, pf_max=10.0),
    optimizer_case(BES.OriginalBES, epoch=10, pop_size=50, a_factor=10, R_factor=1.5, alpha=2.0, c1=2.0, c2=2.0),
    optimizer_case(
        BFO.OriginalBFO,
        epoch=10, pop_size=50, Ci=0.01, Ped=0.25, Nc=5, Ns=4, d_attract=0.1, w_attract=0.2, h_repels=0.1,
        w_repels=10,
    ),
    optimizer_case(BFO.ABFO, epoch=10, pop_size=50, C_s=0.1, C_e=0.001, Ped=0.01, Ns=4, N_adapt=2, N_split=40),
    optimizer_case(BSA.OriginalBSA, epoch=10, pop_size=50, ff=10, pff=0.8, c1=1.5, c2=1.5, a1=1.0, a2=1.0, fc=0.5),
    optimizer_case(BWO.OriginalBWO, epoch=10, pop_size=50),
    optimizer_case(
        BeesA.ProbBeesA,
        epoch=10, pop_size=10, recruited_bee_ratio=0.1, dance_radius=0.1, dance_reduction=0.99,
    ),
    optimizer_case(
        BeesA.OriginalBeesA,
        epoch=10, pop_size=10, selected_site_ratio=0.5, elite_site_ratio=0.4, selected_site_bee_ratio=0.1,
        elite_site_bee_ratio=2.0, dance_radius=0.1, dance_reduction=0.99,
    ),
    optimizer_case(COA.OriginalCOA, epoch=10, pop_size=50, n_coyotes=5),
    optimizer_case(CSA.OriginalCSA, epoch=10, pop_size=50, p_a=0.3),
    optimizer_case(
        CSO.OriginalCSO,
        epoch=10, pop_size=50, mixture_ratio=0.15, smp=5, spc=False, cdc=0.8, srd=0.15, c1=0.4, w_min=0.4,
        w_max=0.9,
    ),
    optimizer_case(DO.OriginalDO, epoch=10, pop_size=50),
    optimizer_case(DandelionO.OriginalDandelionO, epoch=10, pop_size=50),
    optimizer_case(DandelionO.DevDandelionO, epoch=10, pop_size=20),
    optimizer_case(EHO.OriginalEHO, epoch=10, pop_size=50, alpha=0.5, beta=0.5, n_clans=5),
    optimizer_case(FA.OriginalFA, epoch=10, pop_size=50, max_sparks=50, p_a=0.04, p_b=0.8, max_ea=40, m_sparks=50),
    optimizer_case(
        FFA.OriginalFFA,
        epoch=10, pop_size=50, gamma=0.001, beta_base=2, alpha=0.2, alpha_damp=0.99, delta=0.05, exponent=2,
    ),
    optimizer_case(FOA.OriginalFOA, epoch=10, pop_size=50),
    optimizer_case(FOA.DevFOA, epoch=10, pop_size=50),
    optimizer_case(FOA.WhaleFOA, epoch=10, pop_size=50),
    optimizer_case(GJA.OriginalGJA, epoch=10, pop_size=50),
    optimizer_case(GOA.OriginalGOA, epoch=10, pop_size=50),
    optimizer_case(GWO.OriginalGWO, epoch=10, pop_size=50),
    optimizer_case(GWO.RW_GWO, epoch=10, pop_size=50),
    optimizer_case(GWO.IGWO, epoch=10, pop_size=50, a_min=0.01, a_max=1.5),
    optimizer_case(HGS.OriginalHGS, epoch=10, pop_size=50, PUP=0.08, LH=10000),
    optimizer_case(HHO.OriginalHHO, epoch=10, pop_size=50),
    optimizer_case(JA.DevJA, epoch=10, pop_size=50),
    optimizer_case(JA.OriginalJA, epoch=10, pop_size=50),
    optimizer_case(JA.LevyJA, epoch=10, pop_size=50),
    optimizer_case(MFO.OriginalMFO, epoch=10, pop_size=50),
    optimizer_case(MRFO.OriginalMRFO, epoch=10, pop_size=50),
    optimizer_case(MSA.OriginalMSA, epoch=10, pop_size=50, n_best=5, partition=0.5, max_step_size=1.0),
    optimizer_case(NMRA.OriginalNMRA, epoch=10, pop_size=50, pb=0.75),
    optimizer_case(NMRA.ImprovedNMRA, epoch=10, pop_size=50, pb=0.75, pm=0.01),
    optimizer_case(OSA.OriginalOSA, epoch=10, pop_size=50, beta_max=1.9, alpha_max=0.5),
    optimizer_case(PFA.OriginalPFA, epoch=10, pop_size=50),
    optimizer_case(PSO.OriginalPSO, epoch=100, pop_size=50, c1=2.05, c2=2.05, w_min=0.4, w_max=0.9),
    optimizer_case(PSO.C_PSO, epoch=10, pop_size=50, c1=2.05, c2=2.05, w_min=0.4, w_max=0.9),
    optimizer_case(PSO.CL_PSO, epoch=10, pop_size=50, c_local=1.2, w_min=0.4, w_max=0.9, max_flag=7),
    optimizer_case(PSO.P_PSO, epoch=10, pop_size=50),
    optimizer_case(PSO.HPSO_TVAC, epoch=10, pop_size=50, ci=0.5, cf=0.2),
    optimizer_case(SFO.OriginalSFO, epoch=10, pop_size=50, pp=0.1, AP=4, epxilon=0.0001),
    optimizer_case(SFO.ImprovedSFO, epoch=10, pop_size=50, pp=0.1),
    optimizer_case(SHO.OriginalSHO, epoch=10, pop_size=50, h_factor=5, rand_v=(-0.5, 1), N_tried=10),
    optimizer_case(SLO.OriginalSLO, epoch=10, pop_size=50),
    optimizer_case(SLO.ModifiedSLO, epoch=10, pop_size=50),
    optimizer_case(SLO.ImprovedSLO, epoch=10, pop_size=50, c1=1.2, c2=1.2),
    optimizer_case(SRSR.OriginalSRSR, epoch=10, pop_size=50),
    optimizer_case(SSA.OriginalSSA, epoch=10, pop_size=50, ST=0.8, PD=0.2, SD=0.1),
    optimizer_case(SSA.DevSSA, epoch=10, pop_size=50, ST=0.8, PD=0.2, SD=0.1),
    optimizer_case(SSO.OriginalSSO, epoch=10, pop_size=50),
    optimizer_case(SSpiderA.DevSSpiderA, epoch=10, pop_size=50, r_a=1, p_c=0.7, p_m=0.1),
    optimizer_case(SSpiderO.OriginalSSpiderO, epoch=10, pop_size=50, fp=(0.65, 0.9)),
    optimizer_case(WOA.OriginalWOA, epoch=10, pop_size=50),
    optimizer_case(WOA.HI_WOA, epoch=10, pop_size=50, feedback_max=5),

    # System based
    optimizer_case(AEO.AugmentedAEO, epoch=100, pop_size=50),
    optimizer_case(AEO.OriginalAEO, epoch=10, pop_size=50),
    optimizer_case(AEO.ModifiedAEO, epoch=10, pop_size=50),
    optimizer_case(AEO.EnhancedAEO, epoch=10, pop_size=50),
    optimizer_case(AEO.ImprovedAEO, epoch=10, pop_size=50),
    optimizer_case(GCO.OriginalGCO, epoch=10, pop_size=50, cr=0.7, wf=1.25),
    optimizer_case(GCO.DevGCO, epoch=10, pop_size=50, cr=0.7, wf=1.25),
    optimizer_case(WCA.OriginalWCA, epoch=10, pop_size=50, cr=0.7, wf=1.25),
]


@pytest.mark.parametrize("optimizer, parameters, symmetric", OPTIMIZER_CASES)
def test_optimizer_solves_sphere(optimizer, parameters, symmetric, sphere_problem):
    if symmetric:
        sphere_problem["bounds"] = FloatVar(lb=[-10] * 5, ub=[10] * 5)

    model = optimizer(**parameters)
    best = model.solve(sphere_problem, seed=42)

    assert isinstance(model, Optimizer)
    assert isinstance(best.solution, np.ndarray)
    assert best.solution.shape == model.problem.lb.shape
