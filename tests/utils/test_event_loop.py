import asyncio
import threading

import pytest

from swarms import Agent, ConcurrentWorkflow
from swarms.utils import event_loop
from swarms.utils.event_loop import run_on_reused_loop
from swarms.utils.litellm_wrapper import LiteLLM


@pytest.fixture(autouse=True)
def no_idle_loops():
    event_loop._close_idle_loops()
    yield
    event_loop._close_idle_loops()


def test_concurrent_workflow_reuses_loops_without_sharing_a_running_one(
    monkeypatch, tmp_path
):
    """Clients keep connections per loop, so a new loop per run reopens them (#4823)."""
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
    both_threads = threading.Barrier(2, timeout=10)
    loops = {"one": [], "two": []}

    async def fake_arun(self, *args, **kwargs):
        both_threads.wait()
        loops[threading.current_thread().name].append(
            asyncio.get_running_loop()
        )
        return "an answer"

    monkeypatch.setattr(LiteLLM, "arun", fake_arun)

    def run_twice():
        workflow = ConcurrentWorkflow(
            agents=[
                Agent(
                    agent_name="Alpha",
                    model_name="gpt-5.4-mini",
                    max_loops=1,
                    print_on=False,
                )
            ]
        )
        workflow.run("first task")
        workflow.run("second task")

    threads = [
        threading.Thread(target=run_twice, name=name)
        for name in loops
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    first_one, second_one = loops["one"]
    first_two, second_two = loops["two"]
    assert {second_one, second_two} == {first_one, first_two}
    assert first_one is not first_two
    assert second_one is not second_two


def test_a_run_ends_its_leftover_tasks_before_it_returns():
    ended = []

    async def slow():
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0)
            ended.append("slow")

    async def run():
        asyncio.ensure_future(slow())
        await asyncio.sleep(0)
        raise ValueError("failed")

    with pytest.raises(ValueError, match="failed"):
        run_on_reused_loop(run(), max_workers=1)

    assert ended == ["slow"]


def test_a_failed_run_ends_while_a_thread_still_calls_its_loop():
    """An agent's thread waits on the loop for each token of an async callback."""
    failed = threading.Event()
    answers = []

    async def callback():
        return "token sent"

    def stream(loop):
        failed.wait(timeout=10)
        answers.append(
            asyncio.run_coroutine_threadsafe(callback(), loop).result(
                timeout=10
            )
        )

    async def run():
        asyncio.ensure_future(
            asyncio.to_thread(stream, asyncio.get_running_loop())
        )
        await asyncio.sleep(0.05)
        asyncio.get_running_loop().call_later(0.1, failed.set)
        raise ValueError("failed")

    with pytest.raises(ValueError, match="failed"):
        run_on_reused_loop(run(), max_workers=1)

    assert answers == ["token sent"]


def test_an_interrupted_run_does_not_keep_its_loop():
    async def run():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_on_reused_loop(run(), max_workers=1)

    assert event_loop._idle_loops == []


@pytest.mark.parametrize("stored", [True, False])
def test_a_stream_left_open_by_an_error_is_closed(stored):
    """An open stream keeps its provider connection in use."""
    closed = []

    async def stream():
        try:
            yield "a"
            yield "b"
        finally:
            await asyncio.sleep(0)
            closed.append("stream")

    async def agent():
        async for _ in stream():
            raise ValueError("callback failed")

    async def run():
        await asyncio.gather(agent(), return_exceptions=stored)

    if stored:
        run_on_reused_loop(run(), max_workers=1)
    else:
        with pytest.raises(ValueError, match="callback failed"):
            run_on_reused_loop(run(), max_workers=1)

    assert closed == ["stream"]
