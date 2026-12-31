import os
import time
import types
from datetime import datetime, timedelta

import pytest

from test_dead_worker import _dead_fake_worker
from test_model_loading import env, _loaded  # noqa: F401  (env: fixture)
from test_unload_busy import _expire, stops  # noqa: F401  (stops: fixture)

HOUR = 3600


@pytest.fixture
def models(env, monkeypatch, tmp_path):
    monkeypatch.setattr(env.worker_mod.rkllama.config, "get_path", lambda key: {"models": str(tmp_path)}[key])
    return tmp_path


class _SecondRound(BaseException):
    """Not an Exception, because the monitor catches each Exception."""


def _run_one_round(env, monkeypatch, after_early_wake=lambda: None):
    """The monitor loop runs in this thread, with a clock that moves only in its waits. The first wait ends
    after 3 s, as if a model changed. The loop ends at its third wait, or at its fourth round."""
    limits, rounds, clock = [], [], [100.0]
    unload_expired_models = env.manager.unload_expired_models

    def wait(limit):
        limits.append(limit)
        if len(limits) == 2:
            after_early_wake()
        if len(limits) == 3:
            raise _SecondRound
        clock[0] += 3 if len(limits) == 1 else limit

    def unload():
        rounds.append(None)
        if len(rounds) == 4:
            raise _SecondRound
        unload_expired_models()

    monkeypatch.setattr(env.manager, "_wait_for_expired_model", wait)
    monkeypatch.setattr(env.manager, "unload_expired_models", unload)
    monkeypatch.setattr(env.worker_mod, "time", types.SimpleNamespace(time=time.time, monotonic=lambda: clock[0]))
    monkeypatch.setattr(env.worker_mod, "threading", types.SimpleNamespace(
        Thread=lambda target, daemon: types.SimpleNamespace(start=target)))
    with pytest.raises(_SecondRound):
        env.start_models_monitor(env.manager, interval=7)
    assert limits == [7, 4, 7]


def test_a_new_manager_starts_one_monitor(env):
    assert env.monitor_starts == [env.manager]


def test_a_round_of_the_monitor_removes_dead_and_idle_models_and_old_cache_files(env, stops, models, monkeypatch):
    dead = env.manager.workers["dead"] = _dead_fake_worker("dead")
    dead.worker_model_info.expires_at = datetime.now() + timedelta(minutes=30)
    _loaded(env, "idle", 2, 5)
    _expire(env, "idle")
    _loaded(env, "used", 3, 5)

    monkeypatch.setattr(env.worker_mod.rkllama.config, "get", lambda section, key: {"max_days_prompt_cache": "1"}[key])
    cache = models / "m" / "cache"
    cache.mkdir(parents=True)
    old, new, model = cache / "old", cache / "new", models / "m" / "m.rkllm"
    for path, age in ((old, 48 * HOUR), (new, 12 * HOUR), (model, 48 * HOUR)):
        path.touch()
        os.utime(path, (time.time() - age,) * 2)

    def after_early_wake():
        assert set(env.manager.workers) == {"dead", "used"} and old.exists()

    _run_one_round(env, monkeypatch, after_early_wake)

    assert set(env.manager.workers) == {"used"}
    assert stops == [("idle", "idle")]
    assert [path.name for path in (old, new, model) if path.exists()] == ["new", "m.rkllm"]


def test_a_failed_cleanup_waits_for_the_next_round(env, monkeypatch):
    def cleanup():
        raise OSError("no models folder")

    monkeypatch.setattr(env.manager, "clear_old_cache_prompts", cleanup)
    _run_one_round(env, monkeypatch)


def test_the_size_of_a_model_counts_only_its_model_files(env, models):
    for name, size in {"m.rkllm": 1, "vision/e.rknn": 20, "a/b/g.gguf": 300, "decoder.onnx": 4000, "m.rkllm.part": 50000}.items():
        path = models / "m" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * size)
    assert (env.worker_mod.get_model_size("m"), env.worker_mod.get_model_size("missing")) == (321, 0)
