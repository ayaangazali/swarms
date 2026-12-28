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


def test_concurrent_workflow_runs_share_a_loop_but_threads_do_not(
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
    assert first_one is second_one
    assert first_two is second_two
    assert first_one is not first_two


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
