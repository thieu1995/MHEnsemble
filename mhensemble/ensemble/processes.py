"""Persistent spawned island workers with call-by-call coordinator accounting."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pickle import PicklingError
from threading import Lock
from traceback import format_exc

from ..adapters import MealpyAdapter
from ..core.archive import Candidate
from ..core.base import Run, WorkerLostError
from ..core.budget import BudgetExhausted, EvaluationBudget
from ..core.checkpoint import CheckpointPause
from ..core.evaluator import ObjectiveEvaluator
from .engine import Engine


class _WorkerBudget(EvaluationBudget):
    """Keep local source counts, asking the parent before every objective invocation."""

    def __init__(self, link: Connection, config, start: float):
        super().__init__(config.max_evaluations, config.max_time)
        self.start = start
        self.link = link

    def reserve(
        self, source: str, ceiling: int | None, proposal: tuple
    ) -> tuple[int, float | None]:
        self.link.send(("claim", (source, ceiling, *proposal)))
        reply = self.link.recv()
        if reply is None:
            raise CheckpointPause
        if isinstance(reply, str):
            raise BudgetExhausted(reply)
        self.nfe += 1
        self.counts[source] += 1
        return reply

    def claim(self, source: str, ceiling: int | None = None) -> int:
        return self.reserve(source, ceiling, ())[0]


class _WorkerEvaluator(ObjectiveEvaluator):
    """Stream measurements immediately, even when an epoch ends prematurely."""

    def __init__(self, problem, budget: _WorkerBudget, checkpointing: bool):
        super().__init__(problem, budget, archive_size=1, save_history=False)
        self.link = budget.link
        self.checkpointing = checkpointing

    def reserve(self, name, ceiling, x, provenance):
        proposal = (x, provenance) if self.checkpointing else ()
        return self.budget.reserve(name, ceiling, proposal)

    def record_observation(self, name, call, x, fit, provenance, stage=None) -> None:
        self.link.send(("observation", (call, x, fit, provenance)))
        super().record_observation(name, call, x, fit, provenance, stage)

    def record_failure(self, name: str) -> None:
        self.link.send(("failure", None))
        super().record_failure(name)


def _restore(points: list[Candidate], context: object) -> list[Candidate]:
    """Rebind trusted snapshots from this run and restore read-only array flags."""
    return [replace(p, context=context) for p in points]


_REPORTS = ("seeds", "native_convergence", "interrupted_transfers", "native_transfers")


def _advance(engine: Engine, name: str, amount: int, epochs: int, starts: list | None):
    run = engine.run
    if starts:
        run.population[name] = _restore(starts, run.ev.context)
    run.metadata["seeds"][name] = []
    engine.advance(name, amount, epochs=epochs)
    return (
        run.population.get(name, []),
        engine.live(name),
        engine.completed[name],
        run.metadata.pop("partial_initialization", False),
        run.last_stop.pop(name, None),
        {key: run.metadata.get(key, {}).pop(name, []) for key in _REPORTS},
    )


def _worker(
    link: Connection, config, problem, adapters, streams, samplers, limits, start, checkpointing
):
    """Own all native state for this worker's islands until the parent closes the pipe."""
    with link, ExitStack() as batch:
        try:
            budget = _WorkerBudget(link, config, start)
            run = Run(
                config,
                problem,
                adapters,
                evaluator=_WorkerEvaluator(problem, budget, checkpointing),
            )
            run.streams.update(streams)
            run.restart_samplers.update(samplers)
            engine = Engine(run, limits)
            link.send(("ready", None))
        except Exception:
            link.send(("error", format_exc()))
            return

        while True:
            try:
                command, name, args = link.recv()
            except EOFError:
                return
            try:
                if command == "advance":
                    value = _advance(engine, name, *args)
                elif command == "begin":
                    batch.enter_context(engine.migration_batch(name))
                    value = None
                elif command == "inject":
                    point, index, reevaluate = args
                    value = engine.inject(
                        name, replace(point, context=run.ev.context), index, reevaluate
                    )
                elif command == "end":
                    batch.close()
                    value = run.population[name]
                elif command == "finish":
                    engine.steps[name].finalize()
                    value = None
                else:
                    raise RuntimeError(f"Unknown island command {command!r}")
            except CheckpointPause:
                link.send(("paused", None))
            except Exception:
                # A failed first call still consumed the optimizer's random stream.
                seeds = run.metadata["seeds"].get(name, []) if command == "advance" else []
                link.send(("error", (format_exc(), seeds)))
            else:
                link.send(("result", value))


class ProcessEngine(Engine):
    """Route each island to one long-lived worker. Policies stay in the parent."""

    def __init__(self, run: Run, limits=None):
        super().__init__(run, limits)
        self._channels = []
        self._stopped = set()

    @contextmanager
    def session(self):
        """Start fresh workers and wait for every initialization before issuing any search."""
        ctx = get_context("spawn")
        run = self.run
        # Do not pickle user factories, callbacks, past results or previous MEALPY histories.
        config = replace(
            run.config,
            optimizers=[],
            topology="ring",
            selection="best",
            replacement="worst",
            acceptance=None,
            island_budgets=None,
            async_order="arrival",
            async_schedule=None,
            n_jobs=1,
            error_policy="raise",
            seed=run.metadata["entropy"],
        )
        try:
            for slot in range(run.workers):
                names = [k for k in run.names if self.slots[k] == slot]
                adapters = {}
                for name in names:
                    adapter = run.adapters[name]
                    adapters[name] = (
                        MealpyAdapter(adapter.fresh())
                        if isinstance(adapter, MealpyAdapter)
                        else adapter
                    )
                streams = {k: run.streams[k] for k in names}
                samplers = {k: run.restart_samplers[k] for k in names if k in run.restart_samplers}
                limits = {k: self.limits[k] for k in names}
                parent, child = ctx.Pipe()
                process = ctx.Process(
                    target=_worker,
                    args=(
                        child,
                        config,
                        run.problem,
                        adapters,
                        streams,
                        samplers,
                        limits,
                        run.budget.start,
                        run.ev.journal is not None,
                    ),
                    name=f"mhensemble-{slot}",
                )
                try:
                    process.start()
                except (AttributeError, TypeError, PicklingError, RuntimeError) as exc:
                    parent.close()
                    raise ValueError(
                        "Process execution requires a picklable problem and optimizer. "
                        "Use importable module-level objectives and a guarded main entry point."
                    ) from exc
                finally:
                    child.close()
                self._channels.append((process, parent, Lock()))
            for _, link, _ in self._channels:
                try:
                    status, detail = link.recv()
                except (EOFError, OSError) as exc:
                    raise WorkerLostError(
                        "Island worker failed at startup. Use an importable main module and "
                        "picklable objectives, repairs and adapters."
                    ) from exc
                if status != "ready":
                    raise RuntimeError(f"Island worker initialization failed\n{detail}")
            run.metadata["worker_pids"] = {
                name: self._channels[slot][0].pid for name, slot in self.slots.items()
            }
            yield
        finally:
            for _, link, _ in self._channels:
                link.close()
            for process, _, _ in self._channels:
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
                    process.join()
                process.close()
            self._channels.clear()

    def _request(self, name: str, command: str, *args):
        _, link, lock = self._channels[self.slots[name]]
        with lock:
            try:
                link.send((command, name, args))
                return self._collect(link, name)
            except (EOFError, OSError) as exc:
                raise WorkerLostError(
                    f"Worker for {name} disconnected during {command}. "
                    "The run cannot be accounted for reliably."
                ) from exc

    def _collect(self, link: Connection, name: str):
        """Allow at most one outstanding objective invocation per worker."""
        run = self.run
        ticket = None
        abort = None
        while True:
            event, payload = link.recv()
            if event == "claim" and ticket is None and payload[0] == name:
                cap = self.limits[name]
                if payload[1] is not None:
                    cap = min(cap, payload[1])
                try:
                    if run.ev.journal is None:
                        ticket, restored = run.budget.claim(name, cap), None
                    else:
                        ticket, restored = run.ev.reserve(name, cap, *payload[2:])
                except BudgetExhausted as exc:
                    link.send(str(exc))
                except Exception as exc:
                    # Drain the worker's pause acknowledgement before unwinding a
                    # migration batch. Its final command uses this same pipe.
                    abort = exc
                    link.send(None)
                else:
                    link.send((ticket, restored))
            elif event == "paused" and ticket is None and abort is not None:
                raise abort
            elif event == "observation" and ticket is not None and payload[0] == ticket:
                run.ev.record_observation(name, *payload)
                if run.ev.journal is not None and restored is None:
                    _, x, fitness, provenance = payload
                    run.ev.journal.append(name, x, provenance, fitness)
                ticket = None
            elif event == "failure" and ticket is not None:
                run.ev.record_failure(name)
                ticket = None
            elif event == "error" and ticket is None:
                detail, seeds = payload
                run.metadata["seeds"][name].extend(seeds)
                raise RuntimeError(f"Island {name} failed in a spawned worker\n{detail}")
            elif event == "result" and ticket is None:
                return payload
            else:
                raise WorkerLostError(f"Inconsistent worker ledger for {name} during {event}")

    def live(self, name: str) -> bool:
        return name not in self._stopped

    def advance(self, name: str, amount: int, *, epochs: int = 1, reserve: int = 0) -> int:
        run = self.run
        self.completed[name] = False
        before = run.count(name)
        amount = min(amount, self.limits[name] - before, run.budget.remaining - reserve)
        if amount <= 0 or run.budget.reason:
            return 0
        starts = None if self.stateful else run.population.get(name)
        kind = "initialize" if epochs == 0 else "step"
        if not self.stateful:
            kind = "restart_injection" if starts and self.restart_setup[name] else "solve"
        with run.segment(name, amount, kind):
            pop, live, completed, partial, stop, reports = self._request(
                name, "advance", amount, epochs, starts
            )
            self.completed[name] = completed
            if not live:
                self._stopped.add(name)
            if partial:
                run.metadata["partial_initialization"] = True
            for key, values in reports.items():
                if values:
                    run.metadata.setdefault(key, {}).setdefault(name, []).extend(values)
            run.observe(name, _restore(pop, run.ev.context))
            if stop is not None:
                # Forward the native solver's stop through the parent segment as well.
                raise BudgetExhausted(stop)
        return run.count(name) - before

    @contextmanager
    def migration_batch(self, name: str):
        if not self.stateful:
            yield
            return
        self._request(name, "begin")
        try:
            yield
        finally:
            pop = self._request(name, "end")
            self.run.population[name] = _restore(pop, self.run.ev.context)

    def inject(self, name: str, point: Candidate, index: int, reevaluate: bool) -> Candidate | None:
        if not point.evaluated_for(self.run.ev.context):
            raise ValueError("Remote transfer requires a measurement from this run")
        value = self._request(name, "inject", point, index, reevaluate)
        return None if value is None else replace(value, context=self.run.ev.context)

    def finish(self) -> None:
        for name in self.steps:
            if name not in self.run.failed and self.run.count(name):
                self._request(name, "finish")
