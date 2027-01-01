Compatibility and FAQ
=====================

Reference environment
---------------------

Local verification uses CPython 3.12.13, MEALPY 3.2.0 from PyPI, NumPy
2.6.0, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2, scikit-learn 1.10.0,
OPFUNU 1.2.0 and ENOPPY 1.0.0. The core test environment uses CPython
3.10.20, MEALPY 3.2.0, NumPy 2.2.6, SciPy 1.15.3, pandas 2.3.3 and
Matplotlib 3.10.9. The `CI matrix <https://github.com/thieu1995/MHEnsemble/actions/workflows/ci.yml>`_
covers Python 3.10 through 3.14.
MEALPY declares Python >=3.8. MHEnsemble uses Python >=3.10 syntax and APIs.

* Independent, weighted, sequential and stacking use ``black_box`` by default
  and support ``stateful`` execution for registered optimizers at every level.
* Cooperative, island, adaptive, bandit and learned support ``stateful``
  (default) and explicit ``restart``.
* Outer threads can run independent, weighted and stacking base searches,
  or advance cooperative and island populations. Both support synchronous
  and asynchronous exchange in stateful and restart modes.
  Cooperative and island searches can also use persistent spawned processes
  with ``parallel_backend="process"``. See :doc:`execution` for serialization
  requirements. Sequential, adaptive, bandit and learned decisions require
  one worker.

Stateful registry
-----------------

The installed 3.2.0 release lists 401 distinct optimizer classes through
``mealpy.get_all_optimizers(verbose=False)``. The 398 classes below passed
the tests in the verification scope. They include algorithm variants.
Two additional classes require the dedicated multitask adapter. One class,
``GWO.DS_GWO``, has no native evolution step in this release. The read-only
``mhensemble.adapters.STATEFUL_BY_NAME`` mapping uses the exact names
below. An arbitrary dotted import path is never executed.

.. list-table::
   :header-rows: 1

   * - MEALPY class
     - Equivalent single-mode steps
     - Injection handling
   * - PSO.OriginalPSO
     - Tested
     - Fresh velocity and personal best
   * - DE.OriginalDE
     - Tested
     - New evaluated agent
   * - GWO.OriginalGWO
     - Tested
     - New evaluated agent
   * - WOA.OriginalWOA
     - Tested
     - New evaluated agent
   * - GA.OriginalGA
     - Tested
     - New evaluated agent
   * - ABC.OriginalABC
     - Tested
     - Reset trial count
   * - HHO.OriginalHHO
     - Tested
     - New evaluated agent
   * - SCA.OriginalSCA
     - Tested
     - New evaluated agent
   * - DE.JADE
     - Tested
     - Preserve archive and adaptive means
   * - SHADE.OriginalSHADE
     - Tested
     - Preserve archive and parameter memories

Additional particle swarms
^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``PSO.AIW_PSO``, ``PSO.LDW_PSO`` and ``PSO.HPSO_TVAC`` receive a native
  velocity and independent copies of the incoming position and target.
* ``PSO.P_PSO`` also samples a new phase for the replaced slot.
  ``PSO.CL_PSO`` resets only that particle's learning flag.
* ``PSO.C_PSO`` expands its contracted bounds just enough to contain the
  new particle. ``PSO.QDPSO`` needs personal memory only, without velocity.

Grey wolf and whale variants
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``GWO.CG_GWO``, ``GWO.ChaoticGWO``, ``GWO.DevGWO``, ``GWO.ER_GWO``, ``GWO.ExGWO``,
``GWO.FuzzyGWO``, ``GWO.GWO_WOA``, ``GWO.IGWO``, ``GWO.IOBL_GWO``,
``GWO.IncrementalGWO``, ``GWO.OGWO``, ``GWO.RW_GWO``, ``WOA.DevWOA``,
``WOA.DevWOAmM``, ``WOA.HI_WOA``, ``WOA.OriginalWOAmM``.

OriginalGWO merges each accepted migrant into its historical leader pool.
The chaotic map in ChaoticGWO continues across exchanges. OGWO evaluates
an opposition population at initialization, so its initial allocation is
twice the configured population size. HI_WOA requires a feedback interval
in the native range for short runs. It was tested with ``feedback_max=2``.
Stateful migration keeps replacement slots stable until the last incoming
edge has been processed, then restores the required fitness ordering.
DS_GWO inherits the empty base evolution method in this release and is
excluded from stateful registration. Native single-mode tests on a sphere
observe exactly the initial population's calls over multiple epochs.
Both ensemble modes reject it before spending the budget. Inspect
``capabilities(model).unsupported_reason`` for the diagnostic.

Evolutionary variants
^^^^^^^^^^^^^^^^^^^^^

``BWOA.OriginalBWOA``, ``DE.SADE``, ``EP.LevyEP``, ``EP.OriginalEP``, ``ES.CMA_ES``,
``ES.LevyES``, ``ES.OriginalES``, ``ES.Simple_CMA_ES``, ``FEP.OriginalFEP``,
``FPA.OriginalFPA``, ``GA.BaseGA``, ``GA.EliteMultiGA``, ``GA.EliteSingleGA``,
``GA.MultiGA``, ``GA.SingleGA``, ``MDE.DevMDE``, ``MDE.OriginalMDE``,
``SHADE.DevL_SHADE``, ``SHADE.DevSHADE``, ``SHADE.OriginalL_SHADE``.

ES, EP and FEP use fresh native mutation strategies for migrants. EP
starts a new tournament record. CMA_ES represents the arrival as a
standardized step relative to the current mean and scale. A subsequent
native trial at the same location consumes a fresh evaluation. Paths
and covariance remain local to the recipient.

SHADE retains parameter memories and archives. OriginalL_SHADE shrinks
its actual population down to four members. Select slots using the live
population length. DevL_SHADE reduces its internal selection range instead.
DevSHADE needs at least ten agents for its native sampling interval.
MDE uses three equally sized groups and requires a compatible population
size. These tests use twelve agents.

Biological and ecosystem optimizers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``AAA.OriginalAAA``, ``AEO.AugmentedAEO``, ``AEO.EnhancedAEO``, ``AEO.ImprovedAEO``,
``AEO.ModifiedAEO``, ``AEO.OriginalAEO``, ``AOO.OriginalAOO``, ``APO.OriginalAPO``,
``BBO.DevBBO``, ``BBO.OriginalBBO``, ``BBOA.OriginalBBOA``, ``BMO.OriginalBMO``,
``EAO.OriginalEAO``, ``EOA.OriginalEOA``, ``IWO.OriginalIWO``, ``SBO.DevSBO``,
``SBO.OriginalSBO``, ``SBOA.OriginalSBOA``, ``SMA.DevSMA``, ``SMA.OriginalSMA``,
``SOA.DevSOA``, ``SOA.OriginalSOA``, ``SOS.OriginalSOS``,
``StarfishOA.OriginalStarfishOA``, ``TSA.OriginalTSA``, ``TSeedA.OriginalTSeedA``,
``VCS.DevVCS``, ``VCS.OriginalVCS``, ``WHO.OriginalWHO``.

OriginalAAA starts each new colony with zero starvation and its native
initial greatness at the time of arrival. Other colonies retain their
sizes. Slime mould weights are recomputed by MEALPY at each epoch.
SBO computes its mutation width during evolution. Incomplete epochs
restore these fields to their prior values, including an absent width.

The short IWO runs use ``seed_max=5`` to fit twelve members. Methods such
as WHO and AAA can spend many evaluations per generation. Inspect actual
call counts when setting exchange intervals. TSA uses NumPy's deprecated
``fix`` on NumPy 2.6 and can emit a warning.

Human-based optimizers
^^^^^^^^^^^^^^^^^^^^^^

``BRO.DevBRO``, ``BRO.OriginalBRO``, ``CA.OriginalCA``, ``CHOA.OriginalCHOA``,
``DOA.OriginalDOA``, ``DRA.OriginalDRA``, ``FBIO.DevFBIO``, ``FBIO.OriginalFBIO``,
``GSKA.DevGSKA``, ``GSKA.OriginalGSKA``, ``LCO.DevLCO``, ``LCO.ImprovedLCO``,
``LCO.OriginalLCO``, ``MGOA.OriginalMGOA``, ``QSA.DevQSA``, ``QSA.ImprovedQSA``,
``QSA.LevyQSA``, ``QSA.OppoQSA``, ``QSA.OriginalQSA``, ``SPBO.DevSPBO``,
``SPBO.OriginalSPBO``, ``SSDO.OriginalSSDO``, ``TLO.ETLBO``, ``TLO.OriginalTLO``,
``TOA.OriginalTOA``, ``WarSO.OriginalWarSO``.

DRA preserves community membership and elects representatives again
after each insertion. WarSO resets the incoming member's weight and
win counter. BRO initializes damage to zero. SSDO receives a fresh
velocity and a private copy of the position as local memory.

OriginalCA requires at least one accepted agent per generation
(``accepted_rate * pop_size >= 1``). The short OriginalGSKA test uses
``kg=2``. DRA evaluates two trials per epoch in the tested configuration.
It may reach its epoch limit with budget left over.

Mathematical optimizers and harmony search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``AOA.OriginalAOA``, ``CEM.OriginalCEM``, ``CGO.OriginalCGO``,
``CircleSA.OriginalCircleSA``, ``FNO.OriginalFNO``, ``GBO.OriginalGBO``,
``GMO.OriginalGMO``, ``HC.OriginalHC``, ``HC.SwarmHC``, ``HS.DevHS``,
``HS.OriginalHS``, ``INFO.OriginalINFO``, ``QIO.OriginalQIO``, ``RUN.OriginalRUN``,
``SCA.DevSCA``, ``SCA.QleSCA``, ``SHIO.OriginalSHIO``.

OriginalHC starts with ``pop_size`` members and then retains
``neighbour_size`` trials. Only an improved incumbent changes the search
center. The short SwarmHC and CEM runs use ``neighbour_size=5`` and
``n_best=4``, respectively. GMO initializes the migrant's personal best
and QleSCA starts a fresh Q-table. Keep diversity in QleSCA populations.
Its native density divides by the population diameter.

A run-local identifier attached to each new migrant distinguishes equal
positions from different sources. MEALPY copies that data during selection.
The controller checks both position and fitness before attributing a
surviving migrant to its source. Harmony search keeps its bandwidth schedule.

Physics-based search
^^^^^^^^^^^^^^^^^^^^

``ASO.OriginalASO``, ``ArchOA.OriginalArchOA``, ``CDO.OriginalCDO``,
``CEO.OriginalCEO``, ``EFO.DevEFO``, ``EFO.OriginalEFO``, ``EO.AdaptiveEO``,
``EO.ModifiedEO``, ``EO.OriginalEO``, ``ESO.OriginalESO``, ``EVO.OriginalEVO``,
``FDA.OriginalFDA``, ``KLA.OriginalKLA``, ``KOA.OriginalKOA``, ``LSO.DevLSO``,
``LSO.OriginalLSO``, ``MSO.OriginalMSO``, ``MVO.DevMVO``, ``MVO.OriginalMVO``,
``NRO.OriginalNRO``, ``RIME.OriginalRIME``, ``SA.GaussianSA``, ``SA.OriginalSA``,
``SA.SwarmSA``, ``SOO.OriginalSOO``, ``SRA.OriginalSRA``, ``TWO.EnhancedTWO``,
``TWO.LevyTWO``, ``TWO.OppoTWO``, ``TWO.OriginalTWO``, ``WDO.OriginalWDO``.

ASO and ArchOA use native agent construction for all additional fields.
KOA samples orbital parameters and zeros the new velocity. WDO draws a
velocity from its initial distribution. TWO recomputes weights over the
live population. With P initial members, OppoTWO evaluates another
floor(P/2) positions and EnhancedTWO another P.

OriginalSA and GaussianSA keep only two slots after the first epoch.
The second slot sets the current chain state. A better guide in the
first slot can also redirect the chain without resetting cooling.
SwarmSA retains its full population. OriginalEFO and the two single-chain
annealers perform only one trial per epoch. Epoch limits therefore matter
even when the evaluation cap is high.

Swarms with native population updates
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ACOR.OriginalACOR``, ``ALO.DevALO``, ``ALO.OriginalALO``, ``AO.AAO``,
``AO.OriginalAO``, ``ARO.IARO``, ``ARO.LARO``, ``ARO.OriginalARO``,
``AVOA.OriginalAVOA``, ``BES.OriginalBES``, ``BWO.OriginalBWO``,
``BeesA.CleverBookBeesA``, ``CFOA.OriginalCFOA``, ``CSA.OriginalCSA``,
``ChOA.OriginalChOA``, ``CoatiOA.OriginalCoatiOA``,
``CrayfishOA.OriginalCrayfishOA``, ``DandelionO.DevDandelionO``,
``DandelionO.OriginalDandelionO``, ``EEFO.OriginalEEFO``, ``EGO.OriginalEGO``,
``FA.OriginalFA``, ``FFA.MLFA_GD``, ``FFO.OriginalFFO``, ``FHO.OriginalFHO``,
``GJO.OriginalGJO``, ``GOA.OriginalGOA``, ``GSO.OriginalGSO``, ``HO.OriginalHO``,
``JA.DevJA``, ``JA.LevyJA``, ``JA.OriginalJA``, ``MFO.OriginalMFO``,
``MGO.OriginalMGO``, ``MO.OriginalMO``, ``MSA.OriginalMSA``, ``NGO.OriginalNGO``,
``NMRA.ImprovedNMRA``, ``NMRA.OriginalNMRA``, ``NWOA.OriginalNO``,
``OOA.OriginalOOA``, ``ORCA.OriginalOrcaPA``, ``OSA.OriginalOSA``,
``PFA.OriginalPFA``, ``POA.OriginalPOA``, ``RFO.OriginalRFO``, ``RSA.OriginalRSA``,
``SFOA.OriginalSFOA``, ``SHO.OriginalSHO``, ``SLO.OriginalSLO``, ``SSA.DevSSA``,
``SSA.OriginalSSA``, ``SSO.OriginalSSO``, ``STO.OriginalSTO``,
``ServalOA.OriginalServalOA``, ``TDO.OriginalTDO``, ``WaOA.OriginalWaOA``,
``ZOA.OriginalZOA``.

These variants construct migrants using the native empty-agent factory
and the evaluated target. They need no persistent slot memory beyond
the agent. Sorted variants are reordered after all incoming edges have
been processed. Several variants generate multiple trials per member.
A matching epoch count does not imply matching evaluation cost.

Multi-phase swarms
^^^^^^^^^^^^^^^^^^

``AGTO.MGTO``, ``AGTO.OriginalAGTO``, ``GTO.Matlab101GTO``, ``GTO.Matlab102GTO``,
``GTO.OriginalGTO``, ``MRFO.OriginalMRFO``, ``MRFO.WMQIMRFO``.

These swarms can update the best and worst history entries inside an
epoch. On a budget stop the adapter restores the four affected history
tails, population, random streams and algorithm state. Earlier history
is not copied. The ledger retains every completed evaluation, including
any improvement after the checkpoint. Standalone adapters can resume
under a larger call cap before finalization.

Swarms with individual memory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``AHA.OriginalAHA``, ``AHO.OriginalAHO``, ``BA.AdaptiveBA``, ``BA.DevBA``,
``BA.OriginalBA``, ``BFO.ABFO``, ``BFO.OriginalBFO``, ``BSA.OriginalBSA``,
``CSO.OriginalCSO``, ``CompSO.OriginalCompSO``, ``DBO.OriginalDBO``,
``DMOA.DevDMOA``, ``DMOA.OriginalDMOA``, ``ESOA.OriginalESOA``, ``FDO.OriginalFDO``,
``HGS.OriginalHGS``, ``MShOA.DevMShOA``, ``MShOA.OriginalMShOA``,
``SLO.ImprovedSLO``, ``SLO.ModifiedSLO``, ``SRSR.OriginalSRSR``,
``SSpiderA.DevSSpiderA``.

The AHA recipient starts with an empty visit row. Other hummingbirds see
a new food source via the native column update. DBO tracks the incoming
position through the final sort. DevBA clears velocity. AHO and DMOA
clear counters. FDO clears pace and MShOA draws a new strategy. Native
agent construction initializes pulse parameters, nutrient records, masks
and search flags. BSA was exercised with ``ff=4``.

ModifiedSLO and ImprovedSLO evaluate an opposite point for each initial
member, for a total of twice the population size. During migration the
incoming observation itself starts personal memory. Migration does not
trigger another opposition trial. A raw vector still costs one evaluation.

Swarm schedules and variable trial counts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``BeesA.OriginalBeesA``, ``BeesA.ProbBeesA``, ``EPC.DevEPC``, ``FOX.DevFOX``,
``FOX.OriginalFOX``, ``HBA.OriginalHBA``, ``MPA.OriginalMPA``,
``NWOA.OriginalNWOA``, ``OFA.OriginalOFA``, ``ORCA.OriginalOrcaOA``,
``SCSO.OriginalSCSO``, ``SeaHO.OriginalSeaHO``, ``SquirrelSA.OriginalSquirrelSA``,
``TSO.OriginalTSO``, ``WSO.OriginalWSO``.

These optimizers retain population-wide schedules and native control
parameters across exchanges. WSO resets the incoming slot's motion.
DevEPC moves only towards strictly better solutions. A flat population
can therefore complete epochs with zero calls while its heat schedule
continues. These steps count as elapsed epochs and spend no budget.

OriginalOrcaOA retains P minus one members after an epoch in MEALPY
3.2.0. Use a nonnegative radius and ``p_percent * pop_size >= 1``
so later sampling stays within the live population. OriginalSquirrelSA
requires ``2 <= n_food_sources <= pop_size - 3`` for its sampling ranges.

Nested groups and secondary populations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``BCO.OriginalBCO``, ``BSO.ImprovedBSO``, ``BSO.OriginalBSO``,
``COA.OriginalCOA``, ``EHO.OriginalEHO``, ``FLA.OriginalFLA``,
``HGSO.OriginalHGSO``, ``SFO.ImprovedSFO``, ``SFO.OriginalSFO``, ``SMO.DevSMO``,
``THRO.OriginalTHRO``, ``TLO.ImprovedTLO``.

COA, EHO, BSO, HGSO and DevSMO locate each recipient by actual group
length. The adapter refreshes affected centers or leaders. FLA and THRO
update their paired populations. ImprovedTLO keeps teacher and student
roles, including shuffled initial assignments. Its population must be
divisible by the number of teachers. BCO resets personal memory.

SFO migration targets sailfish only. The independent sardine population
costs floor(P/pp) additional calls at initialization. The short runs use
two clusters, clans or teachers where applicable and pp = 0.5 for SFO.
Interrupted epochs restore auxiliary populations and leader state.

Hierarchies, reefs and special initialization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``CLCO.OriginalCLCO``, ``CRO.OCRO``, ``CRO.OriginalCRO``, ``DO.OriginalDO``,
``HCO.OriginalHCO``, ``ICA.OriginalICA``, ``SARO.DevSARO``, ``SARO.OriginalSARO``,
``SSpiderO.OriginalSSpiderO``, ``TPO.DevTPO``, ``WCA.OriginalWCA``.

WCA and ICA locate the recipient in native rivers or empires even
after sorting. SSpiderO updates a parental group and its weights.
CRO occupies a vacant slot when a coral arrives. DO uses the measured
point for the corresponding displacement agent. SARO preserves the
second half as memory and remaps active failure counts after migration.

DO and SARO start with 2P evaluations. HCO needs at least 2P calls and
its rejection sampling may require more. DevTPO evaluates P branches of
floor(sqrt(P)) + 1 leaves each. A migrant replaces the best leaf of the
chosen branch and the best remaining leaf represents it. OriginalCLCO
evaluates a central ion and P ligands. DevTPO and OriginalCLCO overwrite
native starts. For staged transfer or restarted exchanges, opt into
post-initialization injection as described in :doc:`execution`.
Both accept migration after initialization. Short tests use three empires,
SARO mu = 4 and OCRO restart_count = 2 with at least four epochs.

Cooperative subspaces and incremental swarms
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``CCPSO2.OriginalCCPSO2``, ``COCMA.OriginalCOCMA``, ``COEA.OriginalCOEA``,
``COSYNE.OriginalCOSYNE``, ``CPSO.OriginalCPSO``, ``GPSO.OriginalGPSO``,
``HCC.OriginalHCC``, ``IPSO.OriginalIPSO``, ``SPSOL.OriginalSPSOL``.

Use FloatVar bounds. Incoming full vectors reset per-component scores to
infinity until evaluated in context. COEA resets the corresponding gene
rates. An improved record translates local CMA means while retaining each
block's covariance, paths and age. HCC also replaces the upper-level slot.
IPSO starts with one particle and grows toward capacity. GPSO's initial
gradient refinement uses additional, data-dependent objective calls.
The stated population size is only a lower bound for this setup.

Distribution adaptation and single-parent strategies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``CCMAES2009.OriginalCCMAES2009``, ``CCMAES2016.OriginalCCMAES2016``,
``CSAES.OriginalCSAES``, ``DDCMA.OriginalDDCMA``, ``DSAES.OriginalDSAES``,
``ENES.OriginalENES``, ``FCMAES.OriginalFCMAES``, ``FMAES.OriginalFMAES``,
``LMCMA.OriginalLMCMA``, ``LMCMAES.OriginalLMCMAES``, ``LMMAES.OriginalLMMAES``,
``MAES.OriginalMAES``, ``MMES.OriginalMMES``, ``ONES.OriginalONES``,
``OPOA2010.OriginalOPOA2010``, ``OPOA2015.OriginalOPOA2015``,
``OPOC2006.OriginalOPOC2006``, ``OPOC2009.OriginalOPOC2009``,
``R1ES.OriginalR1ES``, ``R1NES.OriginalR1NES``, ``RES.OriginalRES``,
``RMES.OriginalRMES``, ``SAES.OriginalSAES``, ``SAMAES.OriginalSAMAES``,
``SEPCMAES.OriginalSEPCMAES``, ``SGES.OriginalSGES``, ``SNES.OriginalSNES``,
``SSAES.OriginalSSAES``, ``VDCMA.OriginalVDCMA``, ``VKDCMA.OriginalVKDCMA``,
``XNES.OriginalXNES``.

For FloatVar search distributions a strictly improved migrant translates
the sampling mean to the new record. Step sizes, factors, paths and success
statistics remain those of the recipient. Other accepted transfers only
replace the requested slot. Single-parent strategies draw from that slot
directly. The four OPO variants also clear obsolete parental cost histories.
These are MHEnsemble migration policies. With no migration the adapters
execute the native generational updates unchanged.

Dimension-dependent designs and surrogate populations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``EfficientGO.OriginalEfficientGO``, ``L2SMEA.OriginalL2SMEA``,
``NelderMead.OriginalNelderMead``, ``SACCEAMII.OriginalSACCEAMII``,
``SACOSO.OriginalSACOSO``, ``SADESammon.OriginalSADESammon``,
``SAMSO.OriginalSAMSO``.

Call ``step.initialization_cost_for(problem)`` to resolve a native design
before scheduling. Nelder-Mead uses a sorted simplex of dimension plus one.
The six surrogate optimizers fit their models to actual observations. Imported
measurements join the native archive and SACCEAMII group databases. SACOSO
separates its two normalized swarms by slot and SAMSO updates a live particle.
Predictions never become measured fitness. SACCEAMII spends extra calls to
discover interacting variables and seed group models. Its design size is a
lower bound. Checkpoints include these growing archives and can be expensive.
Use small inner search budgets for quick experiments.

Elections, heaps, local memories and indexed swarms
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``AFT.OriginalAFT``, ``CCO.OriginalCCO``, ``CDDO.OriginalCDDO``, ``CHIO.DevCHIO``,
``CHIO.OriginalCHIO``, ``CO.OriginalCO``, ``ChameleonSA.IChameleonSA``,
``ChameleonSA.OriginalChameleonSA``, ``DSO.OriginalDSO``, ``FFA.OriginalFFA``,
``FOA.DevFOA``, ``FOA.OriginalFOA``, ``FOA.WhaleFOA``, ``GCO.DevGCO``,
``GCO.OriginalGCO``, ``GJA.OriginalGJA``, ``GRSA.OriginalGRSA``,
``HBO.OriginalHBO``, ``ILA.OriginalILA``, ``PO.OriginalPO``, ``PSS.OriginalPSS``,
``TS.OriginalTS``.

PO interprets constructor size n as an n by n election grid. Migration
refreshes historical positions, party leaders and constituency winners.
HBO rebuilds its heap. ILA retains group assignments until its next native
clustering phase and refreshes expert measurements. CHIO keeps the cohort
and resets age. Native OriginalCHIO can fail if a required cohort becomes
empty, especially in small populations. Use sufficiently large populations
or DevCHIO. TS keeps its limited tabu window, FFA appends historical guides
and PSS always generates its own grid. PSS rejects explicit starting rows
and allows migration or explicit transfer after initialization.

Population models, active subspaces and genetic records
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``AEMNA.OriginalAEMNA``, ``ASGA.OriginalASGA``, ``CoDE.OriginalCoDE``,
``DCEM.OriginalDCEM``, ``DSCEM.OriginalDSCEM``, ``EMNA.OriginalEMNA``,
``G3PCX.OriginalG3PCX``, ``GENITOR.OriginalGENITOR``, ``GL25.OriginalGL25``,
``LEP.OriginalLEP``, ``LaMCTS.OriginalLaMCTS``, ``MRAS.OriginalMRAS``,
``PRS.OriginalPRS``, ``REMNA.OriginalREMNA``, ``RPEDA.OriginalRPEDA``,
``TDE.OriginalTDE``, ``UMDA.OriginalUMDA``.

Use FloatVar bounds. After simultaneous transfers AEMNA ranks all recipients
once and recomputes elite moments before the next incremental update. ASGA
and LaMCTS add measured records to their training sets. DCEM, DSCEM and
MRAS translate the mean on a record improvement. Other models fit from
the population on their next native step. GL25, GENITOR and LEP initialize
recipient-specific fields. PRS records imported incumbents but continues
to draw independent uniform batches. MRAS can increase its batch size.

Single-point search, annealing and local derivatives
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ARHC.OriginalARHC``, ``Adam.OriginalAdam``, ``BFGS.OriginalBFGS``,
``BernoulliSmoothing.OriginalBernoulliSmoothing``,
``CoordinateSearch.OriginalCoordinateSearch``, ``CoranaSA.OriginalCoranaSA``,
``ESA.OriginalESA``, ``FRCG.OriginalFRCG``,
``GaussianSmoothing.OriginalGaussianSmoothing``,
``GeneralizedPS.OriginalGeneralizedPS``, ``HookeJeeves.OriginalHookeJeeves``,
``NSA.OriginalNSA``, ``Powell.OriginalPowell``, ``RHC.OriginalRHC``,
``RMSProp.OriginalRMSProp``, ``SD.OriginalSD``, ``SQP.OriginalSQP``,
``SRS.OriginalSRS``.

Each chain has a single active position. Accepted moves reset point-specific
gradient memories, secant pairs and Hessian approximations. Epoch counters,
temperatures, step schedules and adapted search directions continue. Adam
uses the native epoch for bias correction. Numerical gradient probes and
line-search candidates count as objective evaluations. A user-supplied
analytical gradient must not call the objective outside the wrapper.
Use scalar box problems. SQP rejects separate constraint callbacks because
the shared archive ranks scalar fitness only. Encode feasibility through a
repair function or an objective penalty.

Adaptive populations and split differential evolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``AGSK.OriginalAGSK``, ``COLSHADE.OriginalCOLSHADE``, ``DE.SAP_DE``,
``EnMODE.OriginalEnMODE``, ``EsCMAgES.OriginalEsCMAgES``, ``FROFI.OriginalFROFI``,
``IMODE.OriginalIMODE``, ``J2020.OriginalJ2020``,
``LSHADEcnEpSin.OriginalLSHADEcnEpSin``, ``MA.OriginalMA``, ``SHADE.L_SHADE``.

SAP_DE restores its configured starting size after a previous run. J2020
retains both pools and initializes new control parameters. AGSK assigns a
fresh knowledge rate. MA keeps the exact measured point and encodes its
nearest chromosome for reproduction only. Offspring require fresh evaluations.
The four feasibility-aware classes support scalar box objectives here. As
with SQP, separate constraint callbacks are rejected. Use a scalar penalty
or repair. EsCMAgES can restart internally and translates its local mean on
improvement. L_SHADE is a deprecated MEALPY alias for DevL_SHADE.

Discrete tours and binary partitions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``ACO.OriginalACO``, ``BSPGA.OriginalBSPGA``.

ACO requires one PermutationVar. Supply encoded integer indices, including
when labels are strings. A migrant reinforces each directed edge by the
reciprocal of its one-based rank in the receiving population, with no extra
evaporation. This deposit is an MHEnsemble policy. BSPGA needs BinaryVar,
a deterministic objective and at least as many possible strings as agents.
Incoming observations populate the native visited set and prefix tree without
a second call. Duplicate starts and exhausted finite spaces can reduce the
number of evaluations. Use valid encodings and avoid changing the strings or
routes in a custom repair callback. Discrete tests use homogeneous islands,
ten-dimensional tours or bit strings and both objective directions.

Multifactorial tasks
--------------------

``MFEA.OriginalMFEA`` and ``MFEA.OriginalMFEAII`` require at least two
problems. These classes are registered separately in ``MULTITASK_CLASSES``.
Inspect ``capabilities(model).multitask_stateful``. A single portfolio
cannot rank incumbents belonging to different objectives.

Use :class:`mhensemble.adapters.MealpyMultitaskStepAdapter` with a sequence
of problem dictionaries or Problem objects. Each has an independent
objective context. T tasks of size P need TP initialization calls and
T times floor(P/2) calls per full epoch. One limit spans all tasks.
A partial epoch preserves the previous populations and reports the best
actual evaluation for each task. Partial initialization can leave later
tasks unobserved, with a result of ``None``. Task order follows the input.

Optional starts have shape (T, P, D) where D is the largest dimension.
Each element is a unit coordinate. Transfer uses ``get_chromosomes(i)``
and ``inject_chromosomes(j, rows)``. The native decoder maps the rows to
destination j. The objective is evaluated there and the best P are kept.
No objective value is copied between tasks. Tests compare odd and even
parent pools, mixed objective directions, three unequal FloatVar tasks,
the learned mating matrix and the complete native task trajectories.
See :doc:`portfolios` for a two-task example.

Verification scope
------------------

Tests exercise black-box population extraction and independent outer threads
for the single-objective registry. Explicit starts and restarted islands
are tested where supported. DevTPO, OriginalCLCO and OriginalPSS reject
native starting rows. The capability ``post_initialization_transfer``
marks their separately tested ``native_transfer="inject"`` path.
The discrete and multitask suites
use the problem types described above.

For the 396 real-valued cases the equivalence test uses four-dimensional
Sphere, seed 32 and five epochs in each objective direction. Most use
12 agents. See ``tests/conftest.py`` for class-specific parameters. Tests
compare every trial vector and objective value in order. Each class also
exchanges migrants in both directions with a DE island on a shifted
quadratic with unequal coordinate bounds. An additional test interrupts
each black-box solve two calls beyond the nominal design size and matches
every exported pair against an independent objective log. JADE needs
``pop_size * pt >= 1``. These cases establish compatibility for tested
configurations. They cannot certify every dimension or parameter choice.

The reconstruction helper ``_new_with_parameters`` is release-specific.
Recheck it and the full lifecycle before lifting the dependency pin.

Run ``python -m pytest -q tests/test_repeated_migration.py`` to exercise
repeated batch transfers for the 138 real-valued classes added during
the second registry expansion. Three dimension and seed combinations
cover minimization and maximization. Seven rounds target distinct first,
middle and last slots where available. After each round the test matches
all population members to actual objective calls. A final step checks
that the updated state can produce the next generation.

When a black-box search stops mid-generation, the population exported by
OriginalTWO, EnhancedTWO, MLFA_GD, ICA, SSpiderO, PO, both ChameleonSA
variants, DSO and unverified classes can consist of
completed observations. See :doc:`execution` for the exact rule and its
metadata. Under some inputs LARO issues a divide-by-zero warning in its
native rank calculation. The observed trial values remained finite in
the verification runs. MEALPY emits a version-change warning for
OriginalSHADE and deprecation warnings for L_SHADE and NumPy fix in TSA.
The Python 3.10 run also reported matrix multiplication warnings inside
evolution strategies, distribution models, LaMCTS, L2SMEA and MEALPY
surrogate utilities. Their measured trials remained finite. MHEnsemble
leaves these warnings enabled.

Variable types
--------------

Independent and sequential position transfers use the native encoding for
FloatVar, integer, binary, categorical, permutation and mixed bounds when
the backend supports them. Elite and archive starts use encoded vectors too.
Cooperation, islands and online policies transfer encoded positions but
distance metrics assume numeric coordinates. Encoded distances can be
misleading for categories. Continuous arithmetic, opposition, perturbations,
weight optimization and blocks require plain FloatVar. Weighted selection
of an existing best is safe. Custom aggregation on other spaces requires
explicit repair. Multi-objective targets, non-unit objective weights and
custom get_target overrides are unsupported.

Frequently asked questions
--------------------------

**Why can actual calls differ from the cap?** Native searches can finish
early. An explicit stage or island allocation can leave unused calls.
Specify enough epochs and inspect actual costs before comparing methods.

**Can a partial epoch resume?** A standalone ``MealpyStepAdapter``
can finish interrupted initialization or evolution under a larger
cumulative evaluation budget. Inspect
``can_resume`` before calling ``resume``. A shared budget is controlled
by the ensemble. See :doc:`execution` for the replay checks. For a planned
pause in a single-worker ensemble or ordered asynchronous island run use
:doc:`checkpoints` with the original final budget.

**Why is there a progress bar with logging disabled?** MEALPY 3.2.0 uses
tqdm in its native solver. Set ``TQDM_DISABLE=1`` before starting Python
if desired. MHEnsemble does not change global logging or warning filters.

**Does a fixed seed reproduce runtime?** Only numerical observations are
candidates for reproducibility. Time, external randomness and thread order
vary. No automatic objective caching is performed.
