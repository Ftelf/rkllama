import io
import logging
import types

import pytest

from test_model_loading import _fresh_worker_module

MODEL = "tiny-gguf"


@pytest.fixture
def launched(monkeypatch, tmp_path):
    """`results` holds the next answers of wait_for_service: (started, weights did not fit the
    domains). If it is empty, llama-server starts."""
    _, worker_mod = _fresh_worker_module()
    envs = []
    cmds = []

    class FakePopen:
        pid = 4242

        def __init__(self, cmd, env=None, **kwargs):
            self.stdout = io.StringIO()
            envs.append(env)
            cmds.append(cmd)

        def kill(self):
            pass

        def wait(self, timeout=None):
            pass

    results = []
    # Replaced only inside the worker module, because threads of other test files can still run and
    # need the real subprocess and time
    monkeypatch.setattr(worker_mod, "subprocess", types.SimpleNamespace(
        Popen=FakePopen, PIPE=worker_mod.subprocess.PIPE, STDOUT=worker_mod.subprocess.STDOUT))
    monkeypatch.setattr(worker_mod, "wait_for_service", lambda *args, **kwargs: results.pop(0) if results else (True, None))
    monkeypatch.setattr(worker_mod, "time", types.SimpleNamespace(sleep=lambda seconds: None, monotonic=worker_mod.time.monotonic))
    monkeypatch.setattr(worker_mod.rkllama.config, "get_path", lambda *args, **kwargs: "/fake/bin")
    workers = []

    def new_worker(domain=9):
        worker = worker_mod.Worker(MODEL, domain)
        workers.append(worker)
        return worker

    yield types.SimpleNamespace(module=worker_mod, envs=envs, cmds=cmds, results=results, model_dir=tmp_path, new_worker=new_worker)
    for worker in workers:
        worker.task_queue.close()
        worker.task_queue.join_thread()


def _run(launched, domains):
    return launched.module.run_llama_cpp_model_server(
        MODEL, str(launched.model_dir), str(launched.model_dir / "m.gguf"), 19990, domains)


@pytest.mark.parametrize("domains, expected", [
    ([9], "9"),
    ([9, 8], "9,8"),
    ([10], "10"),
    ([9, 8, 10], "9,8,10"),
])
def test_domains_reach_llama_server_as_one_id_per_token(launched, domains, expected):
    """rk-llama.cpp reports no error for a wrong list: it reads a token that is no number, such as "[",
    as domain 0 (ggml/src/ggml-rknpu2/ggml-rknpu2.cpp, parse_domain_list)."""
    _run(launched, domains)

    assert launched.envs[0]["RKNPU_DOMAINS"] == expected


def test_a_custom_domain_in_the_model_config_is_ignored_and_other_variables_pass(launched):
    (launched.model_dir / "config.ini").write_text("[ENV]\nRKNPU_DOMAINS = 0\nLD_LIBRARY_PATH = /fake/lib\n")

    _run(launched, [9])

    env = launched.envs[0]
    assert env["RKNPU_DOMAINS"] == "9"
    assert env["LD_LIBRARY_PATH"] == "/fake/lib"


def test_llama_server_gets_the_mark_that_the_orphan_cleanup_looks_for(launched):
    _run(launched, [9])

    assert "LLAMA_SERVER_OF_RKLLAMA" in launched.envs[0]


def test_llama_server_starts_with_one_slot(launched):
    _run(launched, [9])

    assert launched.envs[0]["LLAMA_ARG_N_PARALLEL"] == "1"


@pytest.mark.parametrize("key", ["LLAMA_ARG_N_PARALLEL", "llama_arg_n_parallel"])
def test_the_model_config_replaces_the_slot_default(launched, key):
    (launched.model_dir / "config.ini").write_text(f"[ENV]\n{key} = 4\n")

    _run(launched, [9])

    assert launched.envs[0]["LLAMA_ARG_N_PARALLEL"] == "4"


def test_parallel_in_the_model_config_reaches_the_command_line(launched):
    """llama-server applies its command line after its environment (rk-llama.cpp, common/arg.cpp,
    common_params_parse_ex), so the argument wins over the slot default."""
    (launched.model_dir / "config.ini").write_text("[ARGS]\nparallel = -1\n")

    _run(launched, [9])

    cmd = launched.cmds[0]
    assert cmd[cmd.index("--parallel") + 1] == "-1"


def test_an_argument_without_a_value_becomes_a_flag(launched):
    (launched.model_dir / "config.ini").write_text("[ARGS]\nkv-unified =\nparallel = 4\n")

    _run(launched, [9])

    assert launched.cmds[0][-3:] == ["--kv-unified", "--parallel", "4"]


def test_a_percent_sign_in_the_model_config_reaches_llama_server_as_written(launched):
    (launched.model_dir / "config.ini").write_text(
        "[ENV]\nLD_LIBRARY_PATH = /lib/100%x\n[ARGS]\nmmproj = 50%.gguf\napi-key-file = /k/%%/%(mmproj)s\n")

    _run(launched, [9])

    assert launched.envs[0]["LD_LIBRARY_PATH"] == "/lib/100%x"
    assert launched.cmds[0][-4:] == ["--mmproj", str(launched.model_dir / "50%.gguf"), "--api-key-file", "/k/%%/%(mmproj)s"]


def test_variables_of_the_server_process_do_not_reach_llama_server(launched, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_N_PARALLEL", "4")
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "512")

    _run(launched, [9])

    assert launched.envs[0]["LLAMA_ARG_N_PARALLEL"] == "1"
    assert "LLAMA_ARG_CTX_SIZE" not in launched.envs[0]


def test_the_model_config_cannot_replace_the_port_the_model_and_the_cpus(launched):
    (launched.model_dir / "config.ini").write_text("[ARGS]\nport = 1\nmodel = other.gguf\ncpu-list = 0\nparallel = 4\n")

    _run(launched, [9])

    cmd = launched.cmds[0]
    assert cmd[cmd.index("--port") + 1] == "19990"
    assert cmd[cmd.index("--model") + 1] == str(launched.model_dir / "m.gguf")
    assert [cmd.count(arg) for arg in ("--port", "--model", "--cpu-list", "--parallel")] == [1, 1, 1, 1]


def test_the_model_config_cannot_replace_the_model_name_of_the_answers(launched):
    (launched.model_dir / "config.ini").write_text(
        "[ENV]\nLLAMA_ARG_ALIAS = other\n\n[ARGS]\nalias = other\n--alias = other\nparallel = 4\n")

    _run(launched, [9])

    cmd = launched.cmds[0]
    assert cmd[cmd.index("--alias") + 1] == MODEL
    assert [cmd.count(arg) for arg in ("--alias", "other", "--parallel")] == [1, 0, 1]
    assert "LLAMA_ARG_ALIAS" not in launched.envs[0]


def test_only_a_relative_file_argument_gets_the_model_folder(launched):
    (launched.model_dir / "config.ini").write_text(
        "[ARGS]\nmmproj = mmproj.gguf\nlog-file = llama.log\nmodel-draft = /drafts/a.gguf\nspec-draft-model = b.gguf\n")

    _run(launched, [9])

    folder = launched.model_dir
    assert launched.cmds[0][-8:] == [
        "--mmproj", str(folder / "mmproj.gguf"), "--log-file", str(folder / "llama.log"),
        "--model-draft", "/drafts/a.gguf", "--spec-draft-model", str(folder / "b.gguf")]


def test_llama_server_starts_with_one_memory_arena(launched):
    _run(launched, [9])

    assert launched.envs[0]["MALLOC_ARENA_MAX"] == "1"


def test_the_model_config_replaces_the_arena_default(launched):
    (launched.model_dir / "config.ini").write_text("[ENV]\nMALLOC_ARENA_MAX = 8\n")

    _run(launched, [9])

    assert launched.envs[0]["MALLOC_ARENA_MAX"] == "8"


def test_the_retry_with_more_domains_sends_a_longer_clean_list(launched, monkeypatch):
    launched.results.extend([(False, True), (True, None)])
    monkeypatch.setattr(launched.module, "get_model_size", lambda name: 0)
    monkeypatch.setattr(launched.module, "is_gguf_model", lambda name: True)
    worker = launched.new_worker()

    assert worker.create_worker_process([9, 8, 7], str(launched.model_dir / "m.gguf"), str(launched.model_dir))

    assert [env["RKNPU_DOMAINS"] for env in launched.envs] == ["9", "9,8"]
    assert worker.worker_model_info.base_domain_id == [9, 8]


def _worker_and_offer(launched, monkeypatch):
    monkeypatch.setattr(launched.module, "get_model_size", lambda name: 0)
    monkeypatch.setattr(launched.module, "is_gguf_model", lambda name: True)
    return launched.new_worker()


def test_a_load_whose_every_try_runs_out_of_memory_fails(launched, monkeypatch, caplog):
    launched.results.extend([(False, True), (False, True)])
    worker = _worker_and_offer(launched, monkeypatch)

    with caplog.at_level("ERROR", logger="rkllama.worker"):
        loaded = worker.create_worker_process([9, 8], str(launched.model_dir / "m.gguf"), str(launched.model_dir))

    assert loaded is False
    assert [env["RKNPU_DOMAINS"] for env in launched.envs] == ["9", "9,8"]
    assert any(MODEL in record.getMessage() and "do not fit" in record.getMessage() for record in caplog.records)


def test_a_single_offered_domain_that_is_too_small_fails_the_load(launched, monkeypatch):
    """The case of max_number_models_loaded_in_memory = 1, or of only one free domain."""
    launched.results.append((False, True))
    worker = _worker_and_offer(launched, monkeypatch)

    assert worker.create_worker_process([1], str(launched.model_dir / "m.gguf"), str(launched.model_dir)) is False
    assert [env["RKNPU_DOMAINS"] for env in launched.envs] == ["1"]


def test_success_on_the_last_offered_domain_still_loads(launched, monkeypatch):
    launched.results.extend([(False, True), (True, None)])
    worker = _worker_and_offer(launched, monkeypatch)

    assert worker.create_worker_process([9, 8], str(launched.model_dir / "m.gguf"), str(launched.model_dir)) is True
    assert worker.worker_model_info.base_domain_id == [9, 8]


def test_the_launch_log_has_the_names_of_the_model_config_but_no_value(launched, caplog):
    caplog.set_level(logging.DEBUG)
    (launched.model_dir / "config.ini").write_text(
        "[ENV]\nHF_TOKEN = marked-env\n[ARGS]\napi-key = marked-arg\nmmproj = marked-file.gguf\n")

    _run(launched, [9])

    assert launched.envs[0]["HF_TOKEN"] == "marked-env"
    assert launched.cmds[0][-4:] == ["--api-key", "marked-arg", "--mmproj", str(launched.model_dir / "marked-file.gguf")]
    for text in ("HF_TOKEN", "--api-key", "--mmproj", "/fake/bin/llama-server", str(launched.model_dir / "m.gguf"),
                 "--port 19990", "domain [9]"):
        assert text in caplog.text
    assert "marked" not in caplog.text
