import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Coroutine, List

MAX_IDLE_LOOPS = 8

_idle_loops: List[asyncio.AbstractEventLoop] = []


def _close_idle_loops() -> None:
    """Close every idle loop, so a forked process shares none with its parent."""
    while _idle_loops:
        _idle_loops.pop().close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_close_idle_loops)


def _cancel_remaining_tasks(loop: asyncio.AbstractEventLoop) -> None:
    """Cancel the tasks a run left on its loop and wait for them to end.

    Args:
        loop (asyncio.AbstractEventLoop): The loop, which must not be running.
    """
    tasks = asyncio.all_tasks(loop)
    for task in tasks:
        task.cancel()
    if tasks:
        loop.run_until_complete(asyncio.wait(tasks))


def run_on_reused_loop(coroutine: Coroutine, max_workers: int) -> Any:
    """Run a coroutine like asyncio.run, but keep the loop open for a later run.

    Provider clients keep their connections per event loop, so a run on a reused
    loop skips the TCP and TLS setup. The loop runs in the calling thread and
    serves one run at a time, so runs in different threads never share one.

    Args:
        coroutine (Coroutine): The coroutine to run.
        max_workers (int): Most threads for the blocking steps of this run.

    Returns:
        Any: What the coroutine returns.

    Raises:
        BaseException: Whatever the coroutine raises, or an interrupt.
    """
    try:
        loop = _idle_loops.pop()
    except IndexError:
        loop = asyncio.new_event_loop()

    executor = ThreadPoolExecutor(max_workers=max_workers)
    loop.set_default_executor(executor)
    task = loop.create_task(coroutine)
    finished = False
    try:
        loop.run_until_complete(asyncio.wait([task]))
        finished = True
        return task.result()
    finally:
        try:
            _cancel_remaining_tasks(loop)
        finally:
            executor.shutdown()
            if finished and len(_idle_loops) < MAX_IDLE_LOOPS:
                _idle_loops.append(loop)
            else:
                loop.close()
