import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Coroutine, List

_idle_loops: List[asyncio.AbstractEventLoop] = []


def _close_idle_loops() -> None:
    """Close every idle loop, so a forked process shares none with its parent."""
    while _idle_loops:
        _idle_loops.pop().close()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_close_idle_loops)


async def _cancel_other_tasks() -> None:
    """Cancel every other task on the running loop and wait for them to end."""
    tasks = asyncio.all_tasks() - {asyncio.current_task()}
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.wait(tasks)


async def _end_run(executor: ThreadPoolExecutor) -> None:
    """Leave nothing of a finished run on its loop or in its threads.

    The loop keeps running while the threads end, because one may be waiting
    for a callback on it. That can start new tasks, so they are cancelled twice.

    Args:
        executor (ThreadPoolExecutor): The pool the run used.
    """
    await asyncio.sleep(0)
    await _cancel_other_tasks()

    helper = ThreadPoolExecutor(max_workers=1)
    drained = asyncio.get_running_loop().run_in_executor(
        helper, executor.shutdown
    )
    helper.shutdown(wait=False)
    await drained
    await _cancel_other_tasks()


def run_on_reused_loop(coroutine: Coroutine, max_workers: int) -> Any:
    """Run a coroutine like asyncio.run, but keep the loop open for a later run.

    Provider clients keep their connections per event loop, so a run on a reused
    loop skips the TCP and TLS setup. The loop runs in the calling thread and
    serves one run at a time, so runs in different threads never share one. A
    failed or interrupted run closes its loop, and with it the streams it left
    open.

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
    reusable = False
    try:
        loop.run_until_complete(asyncio.wait([task]))
        loop.run_until_complete(_end_run(executor))
        result = task.result()
        reusable = True
        return result
    finally:
        if reusable:
            _idle_loops.append(loop)
        else:
            try:
                loop.run_until_complete(_end_run(executor))
                loop.run_until_complete(loop.shutdown_asyncgens())
            finally:
                loop.close()
