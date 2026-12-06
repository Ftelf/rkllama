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
import sys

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
