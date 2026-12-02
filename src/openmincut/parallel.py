"""Run independent tasks in parallel processes, within a memory budget.

The solver is single-threaded, so several cuts (sample x axis) run side by side, each in its own
worker process. Their number is limited twice:

- by ``jobs``, the number of worker processes (default: the number of CPUs), and
- by ``memory``, a budget in bytes for the estimated peak memory of all running tasks together
  (default: 90 % of the memory that is available when the run starts). A task starts only if it
  fits next to those already running, so a few large volumes run with fewer jobs than many small
  ones.

The smallest tasks (by ``Task.size``, then memory) start first, so quick results come early. As
tasks finish, more start within the available memory and worker limits. A task larger than the
whole budget runs alone, after the others have finished. If a worker process dies, e.g. killed by
the operating system for lack of memory, only its task fails and a new worker takes its place.
With ``jobs=1`` the tasks run one after another in this process.

A long task shows no progress of its own. ``heartbeat`` is called from this process when no task has
finished for ``HEARTBEAT_SECONDS``, with the tasks that are running and for how long (not with
``jobs=1``, where the task occupies this process).
"""

from __future__ import annotations

import ctypes
import itertools
import multiprocessing
import os
import pickle
import queue
import sys
import time
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any

MEMORY_SHARE = 0.9
"""Default budget: this share of the memory that is available when the run starts."""
TOTAL_MEMORY_SHARE = 0.7
"""Default budget where the available memory is unknown: this share of the physical memory."""
HEARTBEAT_SECONDS = 600.0
"""Default time without a finished task after which ``heartbeat`` is called, and then again."""


@dataclass(frozen=True)
class Task:
    key: Hashable
    function: Callable[..., Any]
    """Called as function(*args) in a worker: a module-level function, so that it can be sent."""
    args: tuple = ()
    memory: int = 0
    """Estimated peak memory in bytes."""
    priority: int = 0
    """Higher runs first; within one priority, smaller size first, then less memory."""
    size: int = 0
    """Expected amount of work in any unit, e.g. the bytes of the input file."""


@dataclass(frozen=True)
class Done:
    task: Task
    value: Any = None
    error: str | None = None
    worker_died: bool = field(default=False)

    @property
    def ok(self) -> bool:
        return self.error is None


def default_jobs() -> int:
    """The number of CPUs this process may use."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


class _MemoryStatus(ctypes.Structure):  # MEMORYSTATUSEX of Windows
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong)
        for name in ("total", "available", "page_total", "page_free", "virtual_total",
                     "virtual_free", "extended")
    ]  # fmt: skip


def _windows_memory() -> tuple[int, int] | None:
    """(physical memory, available physical memory) in bytes from GlobalMemoryStatusEx. Its
    ullAvailPhys counts the standby memory (cached files, which Windows gives up when a program
    asks for memory) as available."""
    status = _MemoryStatus()
    status.length = ctypes.sizeof(_MemoryStatus)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return int(status.total), int(status.available)
    return None


def _meminfo_available(text: str) -> int | None:
    """MemAvailable of /proc/meminfo in bytes: what a program can get without swapping."""
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024  # in kB
    return None


def total_memory() -> int | None:
    """Physical memory of this computer in bytes, or None if unknown."""
    try:
        if sys.platform.startswith("win"):
            status = _windows_memory()
            return None if status is None else status[0]
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None


def available_memory() -> int | None:
    """Memory in bytes that programs can use now without swapping, or None where that is not known
    (every system but Windows and Linux)."""
    try:
        if sys.platform.startswith("win"):
            status = _windows_memory()
            return None if status is None else status[1]
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="ascii") as meminfo:
                return _meminfo_available(meminfo.read())
    except (AttributeError, OSError, ValueError):
        pass
    return None


def default_memory() -> tuple[int | None, str]:
    """The default memory budget in bytes and how it was found, e.g. "90 % of 57.9 GB available":
    ``MEMORY_SHARE`` of the memory available now, or, where that is unknown, ``TOTAL_MEMORY_SHARE``
    of the physical memory. (None, "") if neither is known: no limit."""
    for share, memory, kind in (
        (MEMORY_SHARE, available_memory(), "available"),
        (TOTAL_MEMORY_SHARE, total_memory(), "in total"),
    ):
        if memory is not None:
            return int(share * memory), f"{100 * share:.0f} % of {memory / 1e9:.1f} GB {kind}"
    return None, ""


def run_tasks(
    tasks: Iterable[Task],
    jobs: int,
    memory: int | None,
    on_done: Callable[[Done], Iterable[Task] | None] | None = None,
    *,
    heartbeat: Callable[[list[tuple[Task, float]]], None] | None = None,
    heartbeat_every: float = HEARTBEAT_SECONDS,
) -> list[Done]:
    """Run every task and return their outcomes in the order they finished.

    ``on_done`` is called in this process after each task and may return new tasks, e.g. a step
    that needs several finished tasks. ``memory=None`` means no memory limit. ``heartbeat`` gets
    the running tasks with their run time in seconds, every ``heartbeat_every`` seconds in which
    no task finishes (e.g. to print that a long run is still going).
    """
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, got {jobs}")
    scheduler = _Scheduler(list(tasks), jobs, memory, on_done, heartbeat, heartbeat_every)
    return scheduler.run_here() if jobs == 1 else scheduler.run_in_workers()


class _Scheduler:
    def __init__(
        self, tasks, jobs, memory, on_done, heartbeat=None, heartbeat_every=HEARTBEAT_SECONDS
    ):
        self.pending: list[Task] = tasks
        self.jobs, self.memory, self.on_done = jobs, memory, on_done
        self.heartbeat, self.heartbeat_every = heartbeat, heartbeat_every
        self.finished: list[Done] = []

    def _next(self, running: Iterable[Task]) -> Task | None:
        """The first waiting task, smallest first, that fits next to the running ones."""
        self.pending.sort(key=lambda t: (-t.priority, t.size, t.memory))
        running = list(running)
        if not self.pending or len(running) >= self.jobs:
            return None
        used = sum(t.memory for t in running)
        for task in self.pending:
            if self.memory is None or used + task.memory <= self.memory:
                break
        else:
            if running:
                return None
            task = self.pending[0]  # larger than the whole budget: alone
        self.pending.remove(task)
        return task

    def _record(self, done: Done) -> None:
        self.finished.append(done)
        if self.on_done is not None:
            self.pending.extend(self.on_done(done) or ())

    def run_here(self) -> list[Done]:
        while (task := self._next(())) is not None:
            try:
                done = Done(task, task.function(*task.args))
            except Exception as exc:  # report and go on with the other tasks
                done = Done(task, error=f"{type(exc).__name__}: {exc}")
            self._record(done)
        return self.finished

    def run_in_workers(self) -> list[Done]:
        context = multiprocessing.get_context("spawn")  # the same on every platform
        results = context.Queue()
        workers: dict[int, tuple[Any, Any]] = {}  # id -> (process, inbox)
        running: dict[int, Task] = {}
        started: dict[int, float] = {}  # id -> when its task started (monotonic seconds)
        quiet_since = time.monotonic()  # the last finished task or heartbeat
        idle: list[int] = []
        ids = itertools.count()
        try:
            while self.pending or running:
                while (task := self._next(running.values())) is not None:
                    if not idle:
                        wid, inbox = next(ids), context.Queue()
                        process = context.Process(
                            target=_work, args=(wid, inbox, results), daemon=True
                        )
                        process.start()
                        workers[wid] = (process, inbox)
                        idle.append(wid)
                    wid = idle.pop()
                    workers[wid][1].put(task)
                    running[wid] = task
                    started[wid] = time.monotonic()
                try:
                    wid, payload, error = results.get(timeout=0.2)
                except queue.Empty:
                    for wid in [w for w in running if not workers[w][0].is_alive()]:
                        code = workers.pop(wid)[0].exitcode
                        error = (f"the worker process stopped (exit code {code}), "
                                 "probably for lack of memory")  # fmt: skip
                        started.pop(wid)
                        self._record(Done(running.pop(wid), error=error, worker_died=True))
                        quiet_since = time.monotonic()
                    now = time.monotonic()
                    if self.heartbeat and running and now - quiet_since >= self.heartbeat_every:
                        quiet_since = now
                        self.heartbeat([(t, now - started[w]) for w, t in running.items()])
                    continue
                task = running.pop(wid)
                started.pop(wid)
                quiet_since = time.monotonic()
                idle.append(wid)
                self._record(Done(task, None if error else pickle.loads(payload), error))
        finally:
            for _, inbox in workers.values():
                inbox.put(None)
            for process, _ in workers.values():
                process.join(timeout=5)
                if process.is_alive():
                    process.terminate()
        return self.finished


def _work(wid: int, inbox, results) -> None:
    """Worker process: run tasks from ``inbox`` until it sends None."""
    while (task := inbox.get()) is not None:
        try:
            results.put((wid, pickle.dumps(task.function(*task.args)), None))
        except Exception as exc:
            results.put((wid, None, f"{type(exc).__name__}: {exc}"))
