"""total_duration and load_duration of the answers. A fake clock moves only in the load, in the
tokenization and in the wait for the worker."""
import json

import pytest

from test_request_log import FINISHED, LOOP_IDS, LOOPS, EmbeddingPipe, ScriptedManager, ScriptedPipe, run_loop, sm  # noqa: F401  (sm is a fixture)

SECOND = 1_000_000_000
TOKENIZE = 3
RUN = 2


class ClockManager(ScriptedManager):
    """A load takes ``load`` seconds, and the wait for the first message of the worker takes RUN seconds."""

    def __init__(self, clock, load):
        super().__init__(["a", "b"], "finished", (FINISHED, 7, 2, 10, 20))
        self.clock = clock
        self.load = load

    def load_and_begin_request(self, *args, **kwargs):
        self.clock[0] += self.load
        return super().load_and_begin_request(*args, **kwargs)

    def inference(self, *args, **kwargs):
        self.clock[0] += RUN
        return ScriptedPipe(self.tokens, self.ending, self.final)

    def embedding(self, *args, **kwargs):
        self.clock[0] += RUN
        return EmbeddingPipe([], self.ending)


@pytest.fixture
def clock(sm, monkeypatch):  # noqa: F811
    clock = [1000.0]
    monkeypatch.setattr(sm.time, "monotonic", lambda: clock[0])
    prepare_prompt = sm.EndpointHandler.prepare_prompt

    def slow_prepare_prompt(*args, **kwargs):
        clock[0] += TOKENIZE
        return prepare_prompt(*args, **kwargs)

    monkeypatch.setattr(sm.EndpointHandler, "prepare_prompt", staticmethod(slow_prepare_prompt))
    return clock


@pytest.mark.parametrize("name, stream", LOOPS, ids=LOOP_IDS)
@pytest.mark.parametrize("load", [5, 0.25], ids=["loads-the-model", "model-is-loaded"])
def test_the_durations_of_chat_and_generate_start_before_the_load(sm, clock, name, stream, load):  # noqa: F811
    result = run_loop(sm, name, stream, ClockManager(clock, load))
    answer = json.loads(result[-1]) if stream else json.loads(result[0].get_data())

    assert answer["load_duration"] == load * SECOND
    assert answer["total_duration"] == (load + TOKENIZE + RUN) * SECOND
    # The times of the worker
    assert (answer["prompt_eval_duration"], answer["eval_duration"]) == (10, 20)


@pytest.mark.parametrize("load", [5, 0.25], ids=["loads-the-model", "model-is-loaded"])
def test_the_durations_of_embed_start_before_the_load(sm, clock, load):  # noqa: F811
    sm.variables.worker_manager_rkllm = ClockManager(clock, load)
    response, _ = sm.EmbedEndpointHandler.handle_request("qwen-test", "text")
    answer = json.loads(response.get_data())

    assert answer["load_duration"] == load * SECOND
    assert answer["total_duration"] == (load + RUN) * SECOND
