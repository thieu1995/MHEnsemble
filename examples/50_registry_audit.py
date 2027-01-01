"""Check the installed release and choose an execution interface before solving."""

import mealpy as m

from mhensemble.adapters import MULTITASK_CLASSES, STATEFUL_CLASSES, capabilities

if __name__ == "__main__":
    installed = set(m.get_all_optimizers(verbose=False).values())
    print("MEALPY", m.__version__, len(installed), "classes")
    print(
        len(STATEFUL_CLASSES),
        "single-objective classes",
        len(MULTITASK_CLASSES),
        "multitask classes",
    )
    for model in (m.HCC.OriginalHCC(), m.MFEA.OriginalMFEAII(), m.GWO.DS_GWO()):
        support = capabilities(model)
        if support.stateful:
            interface = "MealpyStepAdapter"
        elif support.multitask_stateful:
            interface = "MealpyMultitaskStepAdapter"
        else:
            interface = support.unsupported_reason
        print(type(model).__name__, interface)
