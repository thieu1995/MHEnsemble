"""Audited MEALPY 3.2.0 classes and their mutable epoch state.

Membership is by exact class. A subclass may introduce per-agent state,
a new lifecycle hook or a different evaluation schedule.
"""

from types import MappingProxyType

import mealpy as m

PARTICLE_SWARMS = (
    m.PSO.OriginalPSO,
    m.PSO.AIW_PSO,
    m.PSO.LDW_PSO,
    m.PSO.P_PSO,
    m.PSO.HPSO_TVAC,
    m.PSO.C_PSO,
    m.PSO.CL_PSO,
    m.PSO.QDPSO,
)

BOUNDED_CLASSES = (
    *PARTICLE_SWARMS,
    m.DE.OriginalDE,
    m.GWO.OriginalGWO,
    m.WOA.OriginalWOA,
    m.GA.OriginalGA,
    m.ABC.OriginalABC,
    m.HHO.OriginalHHO,
    m.SCA.OriginalSCA,
    m.DE.JADE,
    m.SHADE.OriginalSHADE,
)

# Only these classes have a confirmed upper bound of three calls per
# population member in a single epoch. Other classes use a checkpoint every step.
BOUNDED_EPOCHS = frozenset(BOUNDED_CLASSES)

WOLF_AND_WHALE_VARIANTS = (
    m.GWO.CG_GWO,
    m.GWO.ChaoticGWO,
    m.GWO.DevGWO,
    m.GWO.ER_GWO,
    m.GWO.ExGWO,
    m.GWO.FuzzyGWO,
    m.GWO.GWO_WOA,
    m.GWO.IGWO,
    m.GWO.IOBL_GWO,
    m.GWO.IncrementalGWO,
    m.GWO.OGWO,
    m.GWO.RW_GWO,
    m.WOA.DevWOA,
    m.WOA.DevWOAmM,
    m.WOA.HI_WOA,
    m.WOA.OriginalWOAmM,
)

EVOLUTIONARY_VARIANTS = (
    m.BWOA.OriginalBWOA,
    m.DE.SADE,
    m.EP.LevyEP,
    m.EP.OriginalEP,
    m.ES.CMA_ES,
    m.ES.LevyES,
    m.ES.OriginalES,
    m.ES.Simple_CMA_ES,
    m.FEP.OriginalFEP,
    m.FPA.OriginalFPA,
    m.GA.BaseGA,
    m.GA.EliteMultiGA,
    m.GA.EliteSingleGA,
    m.GA.MultiGA,
    m.GA.SingleGA,
    m.MDE.DevMDE,
    m.MDE.OriginalMDE,
    m.SHADE.DevL_SHADE,
    m.SHADE.DevSHADE,
    m.SHADE.OriginalL_SHADE,
)

BIO_AND_ECOSYSTEM = (
    m.AAA.OriginalAAA,
    m.AEO.AugmentedAEO,
    m.AEO.EnhancedAEO,
    m.AEO.ImprovedAEO,
    m.AEO.ModifiedAEO,
    m.AEO.OriginalAEO,
    m.AOO.OriginalAOO,
    m.APO.OriginalAPO,
    m.BBO.DevBBO,
    m.BBO.OriginalBBO,
    m.BBOA.OriginalBBOA,
    m.BMO.OriginalBMO,
    m.EAO.OriginalEAO,
    m.EOA.OriginalEOA,
    m.IWO.OriginalIWO,
    m.SBO.DevSBO,
    m.SBO.OriginalSBO,
    m.SBOA.OriginalSBOA,
    m.SMA.DevSMA,
    m.SMA.OriginalSMA,
    m.SOA.DevSOA,
    m.SOA.OriginalSOA,
    m.SOS.OriginalSOS,
    m.StarfishOA.OriginalStarfishOA,
    m.TSA.OriginalTSA,
    m.TSeedA.OriginalTSeedA,
    m.VCS.DevVCS,
    m.VCS.OriginalVCS,
    m.WHO.OriginalWHO,
)

HUMAN_BASED = (
    m.BRO.DevBRO,
    m.BRO.OriginalBRO,
    m.CA.OriginalCA,
    m.CHOA.OriginalCHOA,
    m.DOA.OriginalDOA,
    m.DRA.OriginalDRA,
    m.FBIO.DevFBIO,
    m.FBIO.OriginalFBIO,
    m.GSKA.DevGSKA,
    m.GSKA.OriginalGSKA,
    m.LCO.DevLCO,
    m.LCO.ImprovedLCO,
    m.LCO.OriginalLCO,
    m.MGOA.OriginalMGOA,
    m.QSA.DevQSA,
    m.QSA.ImprovedQSA,
    m.QSA.LevyQSA,
    m.QSA.OppoQSA,
    m.QSA.OriginalQSA,
    m.SPBO.DevSPBO,
    m.SPBO.OriginalSPBO,
    m.SSDO.OriginalSSDO,
    m.TLO.ETLBO,
    m.TLO.OriginalTLO,
    m.TOA.OriginalTOA,
    m.WarSO.OriginalWarSO,
)

MATH_AND_HARMONY = (
    m.AOA.OriginalAOA,
    m.CEM.OriginalCEM,
    m.CGO.OriginalCGO,
    m.CircleSA.OriginalCircleSA,
    m.FNO.OriginalFNO,
    m.GBO.OriginalGBO,
    m.GMO.OriginalGMO,
    m.HC.OriginalHC,
    m.HC.SwarmHC,
    m.HS.DevHS,
    m.HS.OriginalHS,
    m.INFO.OriginalINFO,
    m.QIO.OriginalQIO,
    m.RUN.OriginalRUN,
    m.SCA.DevSCA,
    m.SCA.QleSCA,
    m.SHIO.OriginalSHIO,
)

STATEFUL_CLASSES = (
    *MATH_AND_HARMONY,
    *HUMAN_BASED,
    *BIO_AND_ECOSYSTEM,
    *EVOLUTIONARY_VARIANTS,
    *BOUNDED_CLASSES,
    *WOLF_AND_WHALE_VARIANTS,
)


# Additional fields that may change before a budget stop inside evolve().
_SHADE_MEMORY = ("dyn_pop_archive", "dyn_miu_cr", "dyn_miu_f", "k_counter")
EPOCH_STATE = MappingProxyType(
    {
        m.DE.SADE: ("ns1", "ns2", "nf1", "nf2", "crm", "p1", "dyn_list_cr"),
        m.SHADE.DevSHADE: _SHADE_MEMORY,
        m.SHADE.DevL_SHADE: (*_SHADE_MEMORY, "dyn_pop_size"),
        m.SHADE.OriginalL_SHADE: (*_SHADE_MEMORY, "dyn_pop_size"),
        m.ES.CMA_ES: ("x_step", "x_mean", "ps", "pc", "sigma", "C"),
        m.MDE.DevMDE: ("noise",),
        m.MDE.OriginalMDE: ("noise",),
        m.AAA.OriginalAAA: ("starvation", "alg_size_matrix"),
        m.SMA.DevSMA: ("weights",),
        m.SMA.OriginalSMA: ("weights",),
        m.EOA.OriginalEOA: ("dyn_beta",),
        m.SBO.DevSBO: ("sigma",),
        m.SBO.OriginalSBO: ("sigma",),
        m.BRO.DevBRO: ("dyn_delta",),
        m.BRO.OriginalBRO: ("dyn_delta",),
        m.CA.OriginalCA: ("dyn_belief_space",),
        m.WarSO.OriginalWarSO: ("wl", "wg"),
        m.DRA.OriginalDRA: ("group_ids", "missionary_indices"),
        m.CEM.OriginalCEM: ("means", "stdevs"),
        m.HS.OriginalHS: ("dyn_fw",),
        m.HS.DevHS: ("dyn_fw",),
        m.PSO.P_PSO: ("dyn_delta_list", "v_max"),
        m.PSO.C_PSO: ("dyn_lb", "dyn_ub"),
        m.PSO.CL_PSO: ("flags",),
        m.ABC.OriginalABC: ("trials",),
        m.GWO.OriginalGWO: ("leaders",),
        m.GWO.ChaoticGWO: ("chao_value",),
        m.WOA.HI_WOA: ("dyn_feedback_count",),
        m.WOA.OriginalWOAmM: ("_stall_count", "_stall_fit"),
        m.WOA.DevWOAmM: ("_stall_count", "_stall_fit"),
        m.DE.JADE: ("dyn_pop_archive", "dyn_miu_cr", "dyn_miu_f"),
        m.SHADE.OriginalSHADE: _SHADE_MEMORY,
    }
)
