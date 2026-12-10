"""
Off-device regression test for the prompt-cache save path of a run (issue #139).

RKLLM.run set rkllm_infer_params.prompt_cache_params only when the run had a cache
file, and the infer params live as long as the model. So after one chat with a cache
file, every later run on the same model without one (/api/generate, /v1/completions,
the embeddings, the reset run after an embedding) still asked the runtime to save the
prompt cache over that chat's next cache file.

The REAL rkllm.py runs with a fake runtime (test_prompt_context._real_rkllm): the fake
rkllm_run records the prompt-cache parameters each run hands to the runtime.
"""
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
