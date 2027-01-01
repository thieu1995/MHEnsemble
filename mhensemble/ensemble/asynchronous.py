"""Event-driven island scheduling with one bounded inbox entry per directed edge."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from queue import SimpleQueue

import numpy as np

from ..core.archive import Candidate
from ..core.base import diversity
from ..migration import MigrationPacket
from .engine import Engine


class AsynchronousMigration:
    """Advance independent workers and deliver messages only to idle recipients.

    Only the coordinator touches inboxes, schedules work, selects migrants and
    runs the replacement policy. A worker can own several islands but never
    advances two of them at once.
    """

    def __init__(self, engine: Engine, edges: np.ndarray, interval: int):
        self.engine = engine
        self.run = run = engine.run
        self.policy = run.config
        self.interval = interval
        self.destinations = {
            k: [run.names[j] for j in np.flatnonzero(edges[i])] for i, k in enumerate(run.names)
        }
        self.inbox: dict[str, dict[str, MigrationPacket]] = {k: {} for k in run.names}
        self.open = set(engine.active())
        self.initializing = self.open.copy() if engine.stateful else set()
        self.cycles = dict.fromkeys(run.names, 0)
        self.stale = dict.fromkeys(run.names, 0)
        self.stats = dict(sent=0, delivered=0, superseded=0, expired=0, peak_pending=0)
        self.pending = 0
        self.queues = [deque() for _ in range(run.workers)]
        for name in run.names:
            if name in self.open:
                self.queues[engine.slots[name]].append(name)
        self.done: SimpleQueue[Future] = SimpleQueue()
        self.running: dict[Future, tuple[str, bool, Candidate | None]] = {}

    def _retire(self, name: str) -> None:
        """Drop pending messages when no further interval can start."""
        self.open.discard(name)
        self.pending -= len(self.inbox[name])
        self.stats["expired"] += len(self.inbox[name])
        self.inbox[name].clear()

    def _trigger(self, name: str, before: Candidate | None) -> str | None:
        """Use progress and population quality at the source's own boundary."""
        best = self.run.ev.bests.get(name)
        unchanged = before is not None and best is not None and before.fitness == best.fitness
        self.stale[name] = self.stale[name] + 1 if unchanged else 0
        if self.policy.stagnation is not None and self.stale[name] >= self.policy.stagnation:
            return "stagnation"
        threshold = self.policy.diversity_threshold
        pop = self.run.population.get(name)
        if threshold is not None and pop and diversity(pop) <= threshold:
            return "diversity"
        if not self.engine.stateful or self.cycles[name] % self.interval == 0:
            return "periodic"
        return None

    def _publish(self, name: str, before: Candidate | None) -> None:
        """Keep the most recent snapshot on each edge to avoid unbounded queues."""
        self.cycles[name] += 1
        if self.run.budget.reason:
            return
        trigger = self._trigger(name, before)
        if trigger is None:
            return
        self.stale[name] = 0
        targets = [dest for dest in self.destinations[name] if dest in self.open]
        if not targets:
            return
        packet = self.policy._packet(self.run, name, self.cycles[name], trigger)
        if packet is None:
            return
        for dest in targets:
            if name in self.inbox[dest]:
                self.stats["superseded"] += 1
            else:
                self.pending += 1
            self.inbox[dest][name] = packet
            self.stats["sent"] += 1
        self.stats["peak_pending"] = max(self.stats["peak_pending"], self.pending)

    def _deliver(self, name: str) -> None:
        """Consume one frozen batch in source order before dispatching the recipient."""
        box = self.inbox[name]
        if not box or not self.run.population.get(name):
            return
        packets = [box[k] for k in self.run.names if k in box]
        with self.engine.migration_batch(name):
            self.policy._receive(self.engine, name, packets, destination_cycle=self.cycles[name])
        self.stats["delivered"] += len(box)
        self.pending -= len(box)
        box.clear()

    def _dispatch(self, pool: ThreadPoolExecutor, slot: int) -> None:
        queue = self.queues[slot]
        while queue and not self.run.budget.reason:
            name = queue.popleft()
            initialize = name in self.initializing
            if not initialize and self.engine.eligible(name):
                self._deliver(name)
            if not self.engine.eligible(name):
                self._retire(name)
                continue
            before = self.run.ev.bests.get(name)
            future = pool.submit(self.engine.advance_island, name, self.interval, initialize)
            self.running[future] = (name, initialize, before)
            future.add_done_callback(self.done.put)
            return

    def execute(self, pool: ThreadPoolExecutor) -> None:
        """Reschedule the worker that finished without waiting for its peers."""
        for slot in range(len(self.queues)):
            self._dispatch(pool, slot)
        while self.running:
            future = self.done.get()
            name, initialized, before = self.running.pop(future)
            future.result()
            if initialized:
                self.initializing.discard(name)
            elif self.engine.completed[name]:
                self._publish(name, before)
            slot = self.engine.slots[name]
            if self.engine.eligible(name):
                self.queues[slot].append(name)
            else:
                self._retire(name)
            self._dispatch(pool, slot)
        for name in tuple(self.open):
            self._retire(name)
        self.run.metadata["asynchronous"] = dict(self.stats, cycles=self.cycles)
