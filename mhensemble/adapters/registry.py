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

STATEFUL_CLASSES = (*BOUNDED_CLASSES, *WOLF_AND_WHALE_VARIANTS)


# Additional fields that may change before a budget stop inside evolve().
EPOCH_STATE = MappingProxyType(
    {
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
        m.SHADE.OriginalSHADE: ("dyn_pop_archive", "dyn_miu_cr", "dyn_miu_f", "k_counter"),
    }
)
