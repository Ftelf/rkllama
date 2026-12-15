"""
Off-device regression tests for the prompt-cache load and save paths of a run (issues #139, #225).

RKLLM.run set rkllm_infer_params.prompt_cache_params only when the run had a cache
file, and the infer params live as long as the model. So after one chat with a cache
file, every later run on the same model without one (/api/generate, /v1/completions,
the embeddings, the reset run after an embedding) still asked the runtime to save the
prompt cache over that chat's next cache file.

The REAL rkllm.py runs with a fake runtime (test_prompt_context._real_rkllm): the fake
rkllm_run records the prompt-cache parameters each run hands to the runtime.

Issue #225: RKLLM.run discarded the return of rkllm_load_prompt_cache, so a cache file
that failed to load left no log line. The tests at the end pin the log line of each load
and of each missing file.
"""
import logging
import os
import sys

import pytest

from test_prompt_context import _real_rkllm


def test_only_a_run_with_a_cache_file_saves_a_prompt_cache(monkeypatch, tmp_path):
    model, _, _ = _real_rkllm(monkeypatch, tmp_path, max_context=4096)
    classes = sys.modules["rkllama.api.classes"]
    model.has_vision_encoder = False
    model.rkllm_load_prompt_cache = lambda handle, path: 0
    seen = []

    def fake_rkllm_run(handle, rkllm_input, infer_params, userdata):
        params = infer_params._obj.prompt_cache_params
        if params:
            seen.append((params.contents.save_prompt_cache, params.contents.prompt_cache_path.decode("utf-8")))
        else:
            seen.append(None)
        return 0

    model.rkllm_run = fake_rkllm_run
    generate = classes.RKLLMInferMode.RKLLM_INFER_GENERATE
    hidden_layer = classes.RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER
    token = classes.RKLLMInputType.RKLLM_INPUT_TOKEN
    prompt = classes.RKLLMInputType.RKLLM_INPUT_PROMPT

    model.run(generate, token, ([1, 2, 3], "chatA_001"), {})       # chat with a cache file
    model.run(generate, token, ([1, 2, 3, 4], None), {})           # /api/generate
    model.run(hidden_layer, token, ([0, 0], None), None)           # reset run after an embedding
    model.run(hidden_layer, prompt, ("some text", None), {})       # embedding
    model.run(generate, token, ([1, 2, 3, 4, 5], "chatB_005"), {})  # another chat

    assert seen == [
        (1, f"{tmp_path}/chatA_003"),
        None,
        None,
        None,
        (1, f"{tmp_path}/chatB_007"),
    ]


# Issue #156: after the run, RKLLM.run removed "<dir>/<prompt_cache_file>" in every case:
# also "<dir>/None" on a run without a cache file, and the chat's only cache file when
# the run failed or was aborted and no successor was saved. The old file may go only
# once its successor exists.

def _cache_run(monkeypatch, tmp_path, ret, save_successor):
    """The REAL rkllm.py with a fake rkllm_run that returns `ret` and, when
    `save_successor` is set, writes the prompt-cache file the run asked for."""
    model, _, _ = _real_rkllm(monkeypatch, tmp_path, max_context=4096)
    classes = sys.modules["rkllama.api.classes"]
    model.has_vision_encoder = False
    model.rkllm_load_prompt_cache = lambda handle, path: 0

    def fake_rkllm_run(handle, rkllm_input, infer_params, userdata):
        params = infer_params._obj.prompt_cache_params
        if params and save_successor:
            with open(params.contents.prompt_cache_path.decode("utf-8"), "w") as f:
                f.write("successor")
        return ret

    model.rkllm_run = fake_rkllm_run

    def run(prompt_cache_file):
        model.run(classes.RKLLMInferMode.RKLLM_INFER_GENERATE, classes.RKLLMInputType.RKLLM_INPUT_TOKEN,
                  ([1, 2, 3], prompt_cache_file), {})

    return run


def test_run_without_cache_file_removes_nothing(monkeypatch, tmp_path):
    run = _cache_run(monkeypatch, tmp_path, ret=0, save_successor=True)
    (tmp_path / "None").write_text("not a prompt cache of this run")

    run(None)

    assert (tmp_path / "None").exists(), "a run without a cache file removed <cache dir>/None"


def test_failed_run_without_successor_keeps_old_cache_file(monkeypatch, tmp_path):
    run = _cache_run(monkeypatch, tmp_path, ret=-1, save_successor=False)
    (tmp_path / "chatA_001").write_text("old")

    run("chatA_001")

    assert not (tmp_path / "chatA_003").exists()
    assert (tmp_path / "chatA_001").exists(), "the chat's only prompt cache file was removed without a successor"


@pytest.mark.parametrize("ret", [0, -1])
def test_run_with_saved_successor_removes_old_cache_file(monkeypatch, tmp_path, ret):
    run = _cache_run(monkeypatch, tmp_path, ret=ret, save_successor=True)
    (tmp_path / "chatA_001").write_text("old")

    run("chatA_001")

    assert (tmp_path / "chatA_003").exists()
    assert not (tmp_path / "chatA_001").exists(), f"the old prompt cache file stayed although its successor exists (ret={ret})"


# Issue #214: cache file names are a hash of the first two messages plus the message count, so
# another chat that opens the same way can have left a file at the successor path. The old
# file may go only when THIS run saved the successor, not merely because a file is there.

def _foreign_successor(tmp_path):
    """Another chat's file at the successor path, dated in the past so that a coarse file-system
    clock cannot give this run's write the same modification time. Same length as the run's
    write ("successor"), so only the modification time (or inode) shows the overwrite."""
    foreign = tmp_path / "chatA_003"
    foreign.write_text("foreign!!")
    assert len("foreign!!") == len("successor")
    os.utime(foreign, ns=(1_000_000_000, 1_000_000_000))
    return foreign


@pytest.mark.parametrize("ret", [0, -1])
def test_run_that_saves_nothing_keeps_old_cache_beside_a_foreign_successor(monkeypatch, tmp_path, ret):
    run = _cache_run(monkeypatch, tmp_path, ret=ret, save_successor=False)
    (tmp_path / "chatA_001").write_text("old")
    foreign = _foreign_successor(tmp_path)

    run("chatA_001")

    assert foreign.read_text() == "foreign!!"
    assert (tmp_path / "chatA_001").exists(), \
        f"the chat's prompt cache file was removed because another chat's file sits at the successor path (ret={ret})"


def test_run_that_overwrites_a_foreign_successor_removes_old_cache(monkeypatch, tmp_path):
    run = _cache_run(monkeypatch, tmp_path, ret=0, save_successor=True)
    (tmp_path / "chatA_001").write_text("old")
    foreign = _foreign_successor(tmp_path)

    run("chatA_001")

    assert foreign.read_text() == "successor"
    assert not (tmp_path / "chatA_001").exists(), "the old prompt cache file stayed although this run saved its successor"


def test_run_during_which_the_foreign_successor_vanishes_keeps_old_cache(monkeypatch, tmp_path):
    # The expiry sweep (or the other chat) removes the file at the successor path during the
    # run, and this run saves nothing: no file after the run is no successor (issue #156)
    run = _cache_run(monkeypatch, tmp_path, ret=-1, save_successor=False)
    (tmp_path / "chatA_001").write_text("old")
    foreign = _foreign_successor(tmp_path)
    original_stat = os.stat
    calls = []

    def stat_then_vanish(path, *args, **kwargs):
        result = original_stat(path, *args, **kwargs)
        if str(path) == str(foreign) and not calls:
            calls.append(path)
            os.remove(foreign)  # gone right after the stamp before the run
        return result

    monkeypatch.setattr(os, "stat", stat_then_vanish)

    run("chatA_001")

    assert calls, "the successor path was never stamped"
    assert not foreign.exists()
    assert (tmp_path / "chatA_001").exists(), "the old prompt cache file was removed although no successor exists"


def test_overwrite_seen_by_size_when_the_clock_gives_the_same_mtime(monkeypatch, tmp_path):
    # A coarse file-system clock can give the run's write the same modification time as the
    # foreign file it overwrote (same inode, written in place): the size still shows the write
    model, _, _ = _real_rkllm(monkeypatch, tmp_path, max_context=4096)
    classes = sys.modules["rkllama.api.classes"]
    model.has_vision_encoder = False
    model.rkllm_load_prompt_cache = lambda handle, path: 0
    (tmp_path / "chatA_001").write_text("old")
    foreign = _foreign_successor(tmp_path)
    mtime = os.stat(foreign).st_mtime_ns

    def fake_rkllm_run(handle, rkllm_input, infer_params, userdata):
        path = infer_params._obj.prompt_cache_params.contents.prompt_cache_path.decode("utf-8")
        with open(path, "w") as f:
            f.write("a longer successor")
        os.utime(path, ns=(mtime, mtime))
        return 0

    model.rkllm_run = fake_rkllm_run
    model.run(classes.RKLLMInferMode.RKLLM_INFER_GENERATE, classes.RKLLMInputType.RKLLM_INPUT_TOKEN,
              ([1, 2, 3], "chatA_001"), {})

    assert os.stat(foreign).st_mtime_ns == mtime
    assert not (tmp_path / "chatA_001").exists(), "the overwrite with an equal modification time was missed"


# Issue #225: RKLLM.run discarded the return of rkllm_load_prompt_cache (rkllm.h: 0 for
# success, non-zero for failure), so a cache file that failed to load left no log line.
# Every load now logs its outcome. A missing file on a first turn (1 or 2 messages) is
# the normal case and logs INFO. From 3 messages up it logs a WARNING: the file of an
# earlier turn is missing (another turn count, the expiry sweep, a failed save), or the
# first request of the chat already carried 3 or more messages.

def _load_run(monkeypatch, tmp_path, load_ret):
    """The REAL rkllm.py with a fake load that returns `load_ret`; records the loads and the
    prompt-cache save path of each rkllm_run."""
    model, _, _ = _real_rkllm(monkeypatch, tmp_path, max_context=4096)
    classes = sys.modules["rkllama.api.classes"]
    model.has_vision_encoder = False
    loads, runs = [], []

    def fake_load(handle, path):
        loads.append(path.value.decode("utf-8"))
        return load_ret

    def fake_rkllm_run(handle, rkllm_input, infer_params, userdata):
        params = infer_params._obj.prompt_cache_params
        runs.append(params.contents.prompt_cache_path.decode("utf-8") if params else None)
        return 0

    model.rkllm_load_prompt_cache = fake_load
    model.rkllm_run = fake_rkllm_run

    def run(prompt_cache_file):
        model.run(classes.RKLLMInferMode.RKLLM_INFER_GENERATE, classes.RKLLMInputType.RKLLM_INPUT_TOKEN,
                  ([1, 2, 3], prompt_cache_file), {})

    return run, loads, runs


def _cache_records(caplog, path):
    return [(r.levelname, r.getMessage()) for r in caplog.records
            if r.name == "rkllama.rkllm" and str(path) in r.getMessage()]


@pytest.mark.parametrize("load_ret, level", [(0, "INFO"), (-1, "WARNING"), (1, "WARNING")])
def test_every_prompt_cache_load_logs_its_return(monkeypatch, tmp_path, caplog, load_ret, level):
    caplog.set_level(logging.DEBUG, logger="rkllama.rkllm")
    run, loads, runs = _load_run(monkeypatch, tmp_path, load_ret)
    cache = tmp_path / "chatA_003"
    cache.write_text("old")

    run("chatA_003")

    assert loads == [str(cache)]
    records = [(lv, msg) for lv, msg in _cache_records(caplog, cache) if lv in ("INFO", "WARNING")]
    assert len(records) == 1, records
    assert records[0][0] == level
    assert f"returned {load_ret}" in records[0][1]
    # The runtime prints "Loaded prompt cache" itself, and rk-sbox api-e2e-pcache counts that
    # line as evidence, so rkllama's own line must not contain it
    assert "Loaded prompt cache" not in records[0][1]
    # The run goes on as before: one rkllm_run that asks to save the successor, and the old
    # file stays because this fake run saves nothing
    assert runs == [f"{tmp_path}/chatA_005"]
    assert cache.exists()


@pytest.mark.parametrize("prompt_cache_file, level", [
    ("chatA_001", "INFO"),     # first turn: user message only
    ("chatA_002", "INFO"),     # first turn: system + user message
    ("chatA_003", "WARNING"),  # later turn: the earlier run's file is missing
    ("chatA_005", "WARNING"),
])
def test_missing_prompt_cache_warns_only_after_the_first_turn(monkeypatch, tmp_path, caplog, prompt_cache_file, level):
    caplog.set_level(logging.DEBUG, logger="rkllama.rkllm")
    run, loads, runs = _load_run(monkeypatch, tmp_path, 0)

    run(prompt_cache_file)

    assert loads == []
    path = tmp_path / prompt_cache_file
    records = [(lv, msg) for lv, msg in _cache_records(caplog, path) if lv in ("INFO", "WARNING")]
    assert [lv for lv, _ in records] == [level], records
    message = records[0][1]
    assert "!!!" not in message
    if level == "INFO":
        assert message.startswith("No prompt cache exists yet (first turn of the chat)"), message
    else:
        assert message.startswith("Not found expected prompt cache file"), message
    assert len(runs) == 1
