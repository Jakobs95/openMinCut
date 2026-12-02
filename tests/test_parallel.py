"""The parallel task runner: which task starts when, failures, and worker processes that die."""

import os
import sys
import time

import pytest

from openmincut import parallel
from openmincut.parallel import Done, Task, _Scheduler, run_tasks


def _square(x):
    return x * x


def _fail(message):
    raise ValueError(message)


def _sleep(seconds):
    time.sleep(seconds)
    return seconds


def _die(code):
    os._exit(code)  # like a process killed by the operating system for lack of memory


def _tasks(*memories, priority=0):
    return [Task(m, _square, (m,), memory=m, priority=priority) for m in memories]


def _start_order(scheduler, running=()):
    """Start tasks until nothing more fits; return the memories of the started ones."""
    running, started = list(running), []
    while (task := scheduler._next(running)) is not None:
        running.append(task)
        started.append(task.memory)
    return started


def test_smallest_first_within_the_memory_budget():
    scheduler = _Scheduler(_tasks(3, 8, 1, 5, 4), jobs=4, memory=10, on_done=None)
    assert _start_order(scheduler) == [1, 3, 4]  # 5 and 8 do not fit in the remaining 2
    assert [t.memory for t in scheduler.pending] == [5, 8]
    assert _start_order(scheduler, running=_tasks(4)) == [5]  # refill after 1 and 3 finish
    assert _start_order(scheduler, running=_tasks(4, 5)) == []
    assert _start_order(scheduler) == [8]  # larger cuts follow once memory is available


def test_never_more_than_jobs_tasks():
    scheduler = _Scheduler(_tasks(1, 1, 1, 1, 1), jobs=2, memory=None, on_done=None)
    assert _start_order(scheduler) == [1, 1]


def test_a_task_larger_than_the_budget_runs_alone_at_the_end():
    scheduler = _Scheduler(_tasks(20, 2), jobs=4, memory=10, on_done=None)
    assert _start_order(scheduler) == [2]  # the others first
    assert _start_order(scheduler, running=_tasks(2)) == []  # waits until they have finished
    assert _start_order(scheduler) == [20]  # then alone, nothing next to it
    assert scheduler.pending == []


def test_higher_priority_starts_first():
    scheduler = _Scheduler(_tasks(1) + _tasks(9, priority=1), jobs=1, memory=10, on_done=None)
    assert _start_order(scheduler) == [9]


def test_smaller_size_starts_first_then_less_memory():
    tasks = [Task(m, _square, (m,), memory=m, size=s) for m, s in [(1, 9), (5, 2), (3, 2), (4, 0)]]
    scheduler = _Scheduler(tasks, jobs=4, memory=None, on_done=None)
    assert _start_order(scheduler) == [4, 3, 5, 1]


@pytest.mark.parametrize("jobs", [1, 3])
def test_results_errors_and_follow_up_tasks(jobs):
    def follow_up(done: Done):
        if done.task.key == 3:
            return [Task("follow-up", _square, (7,))]
        return None

    tasks = [*_tasks(1, 2, 3), Task("bad", _fail, ("broken input",))]
    done = {d.task.key: d for d in run_tasks(tasks, jobs, memory=None, on_done=follow_up)}
    assert {k: d.value for k, d in done.items() if d.ok} == {1: 1, 2: 4, 3: 9, "follow-up": 49}
    assert done["bad"].error == "ValueError: broken input"


def test_a_dead_worker_fails_only_its_own_task():
    tasks = [*_tasks(1, 2, 3, 4), Task("dies", _die, (3,), memory=5)]
    done = {d.task.key: d for d in run_tasks(tasks, jobs=2, memory=None)}
    assert done["dies"].worker_died and "exit code 3" in done["dies"].error
    assert {k: d.value for k, d in done.items() if d.ok} == {1: 1, 2: 4, 3: 9, 4: 16}


def test_jobs_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        run_tasks([], jobs=0, memory=None)


def test_a_long_task_is_reported_while_it_runs():
    beats = []
    tasks = [Task("slow", _sleep, (2.0,)), Task("fast", _square, (3,))]
    done = run_tasks(tasks, jobs=2, memory=None, heartbeat=beats.append, heartbeat_every=0.3)
    assert {d.task.key: d.value for d in done} == {"slow": 2.0, "fast": 9}
    assert len(beats) >= 2
    ((task, seconds),) = beats[-1]  # the fast task has finished by then
    assert task.key == "slow" and seconds >= 0.3


def test_a_short_run_is_quiet():
    beats = []
    run_tasks(_tasks(1, 2, 3), jobs=2, memory=None, heartbeat=beats.append)  # every 10 minutes
    assert beats == []


def test_the_default_budget_is_90_percent_of_the_available_memory(monkeypatch):
    monkeypatch.setattr(parallel, "available_memory", lambda: 100 * 10**9)
    monkeypatch.setattr(parallel, "total_memory", lambda: 128 * 10**9)  # not what counts
    assert parallel.default_memory() == (90 * 10**9, "90 % of 100.0 GB available")
    monkeypatch.setattr(parallel, "available_memory", lambda: 57_900_000_000)
    memory, basis = parallel.default_memory()
    assert memory == 52_110_000_000 and basis == "90 % of 57.9 GB available"


def test_without_the_available_memory_the_budget_is_70_percent_of_the_total(monkeypatch):
    monkeypatch.setattr(parallel, "available_memory", lambda: None)
    monkeypatch.setattr(parallel, "total_memory", lambda: 64 * 10**9)
    assert parallel.default_memory() == (44_800_000_000, "70 % of 64.0 GB in total")
    monkeypatch.setattr(parallel, "total_memory", lambda: None)
    assert parallel.default_memory() == (None, "")  # no limit


def test_the_available_memory_of_linux_is_read_from_memavailable():
    meminfo = (
        "MemTotal:       16384000 kB\nMemFree:          500000 kB\n"
        "MemAvailable:    8192000 kB\nBuffers:          100000 kB\n"
    )
    assert parallel._meminfo_available(meminfo) == 8192000 * 1024
    assert parallel._meminfo_available("MemTotal: 16384000 kB\n") is None


def test_the_memory_of_this_computer_is_plausible():
    total, available = parallel.total_memory(), parallel.available_memory()
    assert total is None or total > 2**28
    if sys.platform.startswith(("win", "linux")):
        assert total is not None and available is not None
        assert 0 < available <= total
        memory, basis = parallel.default_memory()
        assert 0 < memory <= 0.9 * total  # the available memory may change between the calls
        assert basis.startswith("90 % of ") and basis.endswith(" GB available")
