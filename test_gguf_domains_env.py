"""
Off-device tests: the NPU domains of a GGUF worker reach llama-server as a clean list (issue #251).

Before: run_llama_cpp_model_server built RKNPU_DOMAINS with ','.join(str(base_domain_id))
on a LIST, so [9] became "[,9,]" and [10] became "[,1,0,]". rk-llama.cpp reads every comma
token with strtol, so "[" and "]" counted as domain 0 and "10" as the domains 1 and 0
(rk-llama.cpp, ggml/src/ggml-rknpu2/ggml-rknpu2.cpp: parse_domain_list). A GGUF worker also used domain 0, the one
rkllama keeps for RKNN models, and its /api/ps entry said otherwise.

Now: one domain id per token, "9", "9,8", "10". A RKNPU_DOMAINS in the [ENV] section of the
model's config.ini is still ignored; other [ENV] variables still pass through.

No llama-server runs: Popen is a recorder, wait_for_service is scripted, and both the
subprocess module and the 3 s warm-up sleep are replaced inside the worker module only
(never the global subprocess.Popen or time.sleep: other tests run threads and fork).
"""
import types

import pytest

from test_model_loading import _fresh_worker_module

MODEL = "tiny-gguf"


@pytest.fixture
def launched(monkeypatch, tmp_path):
    """(worker module, list of the environments llama-server was started with).
    wait_for_service answers from `results` (default: started fine)."""
    _, worker_mod = _fresh_worker_module()
    envs = []

    class FakePopen:
        pid = 4242

        def __init__(self, cmd, env=None, **kwargs):
            envs.append(env)

        def kill(self):
            pass

        def wait(self, timeout=None):
            pass

    results = []
    # a private "subprocess" for the worker module: the global subprocess.Popen stays real
    monkeypatch.setattr(worker_mod, "subprocess", types.SimpleNamespace(
        Popen=FakePopen, PIPE=worker_mod.subprocess.PIPE, STDOUT=worker_mod.subprocess.STDOUT))
    monkeypatch.setattr(worker_mod, "wait_for_service", lambda *args, **kwargs: results.pop(0) if results else (True, None))
    # a private "time" for the worker module: the global time.sleep stays real (other tests run threads)
    monkeypatch.setattr(worker_mod, "time", types.SimpleNamespace(sleep=lambda seconds: None, monotonic=worker_mod.time.monotonic))
    monkeypatch.setattr(worker_mod.rkllama.config, "get_path", lambda *args, **kwargs: "/fake/bin")
    workers = []

    def new_worker(domain=9):
        """A Worker whose task queue is closed when the test ends."""
        worker = worker_mod.Worker(MODEL, domain)
        workers.append(worker)
        return worker

    yield types.SimpleNamespace(module=worker_mod, envs=envs, results=results, model_dir=tmp_path, new_worker=new_worker)
    for worker in workers:
        worker.task_queue.close()
        worker.task_queue.join_thread()


def _run(launched, domains):
    return launched.module.run_llama_cpp_model_server(
        MODEL, str(launched.model_dir), str(launched.model_dir / "m.gguf"), 19990, domains)


@pytest.mark.parametrize("domains, expected", [
    ([9], "9"),
    ([9, 8], "9,8"),
    ([10], "10"),       # a two-digit id was split into the domains 1 and 0
    ([9, 8, 10], "9,8,10"),
])
def test_domains_reach_llama_server_as_one_id_per_token(launched, domains, expected):
    _run(launched, domains)

    assert launched.envs[0]["RKNPU_DOMAINS"] == expected


def test_a_custom_domain_in_the_model_config_is_ignored_and_other_variables_pass(launched):
    (launched.model_dir / "config.ini").write_text("[ENV]\nRKNPU_DOMAINS = 0\nLD_LIBRARY_PATH = /fake/lib\n")

    _run(launched, [9])

    env = launched.envs[0]
    assert env["RKNPU_DOMAINS"] == "9"
    assert env["LD_LIBRARY_PATH"] == "/fake/lib"


def test_the_retry_with_more_domains_sends_a_longer_clean_list(launched, monkeypatch):
    """llama-server answers 'out of memory in the allowed domains' once: the worker asks again with two domains."""
    launched.results.extend([(False, True), (True, None)])
    monkeypatch.setattr(launched.module, "get_model_size", lambda name: 0)
    monkeypatch.setattr(launched.module, "is_gguf_model", lambda name: True)
    worker = launched.new_worker()

    assert worker.create_worker_process([9, 8, 7], str(launched.model_dir / "m.gguf"), str(launched.model_dir))

    assert [env["RKNPU_DOMAINS"] for env in launched.envs] == ["9", "9,8"]
    assert worker.worker_model_info.base_domain_id == [9, 8]
