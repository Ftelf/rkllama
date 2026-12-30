import hashlib
import json
import sys

import pytest

from test_tool_calls import (
    JSON_CALL, JSON_TEMPLATE, PARIS_CALL, THINK_PROMPT, WEATHER_TOOLS, XML_CALL, XML_TEMPLATE, _load_format_utils, _server_utils, route_answer,
    without_id_and_index,
)

Q = [{"role": "user", "content": "q"}]


def _drop_volatile(obj):
    if isinstance(obj, dict):
        return {k: _drop_volatile(v) for k, v in obj.items()
                if k not in ("created_at", "created", "id") and "duration" not in k}
    if isinstance(obj, list):
        return [_drop_volatile(v) for v in obj]
    return obj


def run(monkeypatch, tokens, *, kind="chat", stream=False, openai=False, tools=None, thinking=False,
        format_spec=None, prompt_text="prompt", volatile=False):
    """Returns the body of the answer, or for a stream the list of its chunks without [DONE]."""
    template = XML_TEMPLATE if "<function=" in "".join(tokens) else JSON_TEMPLATE
    server_utils = _server_utils(monkeypatch, tokens, prompt_text, template=template)
    is_chat = kind == "chat"
    if is_chat:
        answer = server_utils.ChatEndpointHandler.handle_request(
            "qwen-test", [dict(m) for m in Q], stream=stream, tools=tools, format_spec=format_spec,
            enable_thinking=thinking, api="openai" if openai else "ollama")
    else:
        answer = server_utils.GenerateEndpointHandler.handle_request(
            "qwen-test", "q", stream=stream, format_spec=format_spec,
            enable_thinking=thinking, api="openai" if openai else "ollama")
    result = route_answer(answer, openai, stream, is_chat=is_chat)
    if not stream:
        response, code = result
        assert code == 200
        out = json.loads(response.get_data())
    else:
        lines = [line for line in result.response]
        if openai:
            payloads = [line[len("data: "):].strip() for line in lines]
            out = [json.loads(p) for p in payloads if p != "[DONE]"]
        else:
            out = [json.loads(line) for line in lines]
    return out if volatile else _drop_volatile(out)


OFF_TOKENS = {
    "plain": ["Hello", " world", "!"],
    "tags-as-text": ["<think>", "hmm", "</think>", "\n\n", "Answer"],
    "lone-end-think": ["Hello ", "wor", "</think>", "ld ", "again "],
    "end-think-first": ["</think>", "x"],
    "end-think-then-call": ["</think>", JSON_CALL[:11], JSON_CALL[11:]],
    "json-call": [JSON_CALL[:11], JSON_CALL[11:]],
    "xml-call": ["Let me check.\n", XML_CALL],
    "long": [f"w{i} " for i in range(105)],
    "json-answer": ['{"a": ', "1}"],
}

OFF_MODES = {
    "chat-complete": dict(kind="chat"),
    "chat-complete-tools": dict(kind="chat", tools=WEATHER_TOOLS),
    "chat-stream": dict(kind="chat", stream=True),
    "chat-stream-tools": dict(kind="chat", stream=True, tools=WEATHER_TOOLS),
    "v1-chat-complete-tools": dict(kind="chat", openai=True, tools=WEATHER_TOOLS),
    "v1-chat-stream-tools": dict(kind="chat", openai=True, stream=True, tools=WEATHER_TOOLS),
    "chat-complete-json": dict(kind="chat", format_spec="json"),
    "generate-complete": dict(kind="generate"),
    "generate-stream": dict(kind="generate", stream=True),
    "v1-completion": dict(kind="generate", openai=True),
    "v1-completion-stream": dict(kind="generate", openai=True, stream=True),
    "generate-complete-json": dict(kind="generate", format_spec="json"),
}


def off_answer(monkeypatch, tokens_name, mode_name):
    return run(monkeypatch, OFF_TOKENS[tokens_name], **OFF_MODES[mode_name])


def digest(answer):
    return hashlib.sha256(json.dumps(answer, ensure_ascii=False).encode("utf-8")).hexdigest()


# "<name in OFF_TOKENS>|<name in OFF_MODES>": the digest of the whole answer with thinking off, key
# order included, without times and ids
OFF_DIGESTS = {
    "plain|chat-complete":
        "0cbbf85c336acc706b059c4b24160a3718203d948bd3b739cceae32f978b6df8",
    "plain|chat-complete-tools":
        "0cbbf85c336acc706b059c4b24160a3718203d948bd3b739cceae32f978b6df8",
    "plain|chat-stream":
        "a555f2284c8579457197f664fd2f44910fab24f016914e1562be280db5a0acb1",
    "plain|chat-stream-tools":
        "a555f2284c8579457197f664fd2f44910fab24f016914e1562be280db5a0acb1",
    "plain|v1-chat-complete-tools":
        "79e4581674970d34f72bf383675a36df0f4d56151d66c0eb68f8eb93b30d17b6",
    "plain|v1-chat-stream-tools":
        "648ba8cc233463a06b0a6752fed7e09eae85715b95fb1ddf47d0852d62b283d6",
    "plain|chat-complete-json":
        "0cbbf85c336acc706b059c4b24160a3718203d948bd3b739cceae32f978b6df8",
    "plain|generate-complete":
        "a2caaeaf062c5858720718a395d2eef47d8532ee81d1bdf7678bb7da2a3c43d0",
    "plain|generate-stream":
        "68087f44e19578156a58597bd1d3c045814107dce93d0ab37987585d58c8e9fc",
    "plain|v1-completion":
        "b7468b2f07a61324769315959e8cb8f0c420d349591af6a20e6d18ed00047e12",
    "plain|v1-completion-stream":
        "cb1c8e0f9c38f38682f3fdf12515e365f06af00104051730d1092cf7fca108a0",
    "plain|generate-complete-json":
        "a2caaeaf062c5858720718a395d2eef47d8532ee81d1bdf7678bb7da2a3c43d0",
    "tags-as-text|chat-complete":
        "a6ffc9462d357150a605af6ddb7599bb67617d6b55d57656b8b10e4ac48e7afc",
    "tags-as-text|chat-complete-tools":
        "a6ffc9462d357150a605af6ddb7599bb67617d6b55d57656b8b10e4ac48e7afc",
    "tags-as-text|chat-stream":
        "f5c0e1c2663bbd74e5506877f6751df7b542b6924d8b116b4ab884090f7d196d",
    "tags-as-text|chat-stream-tools":
        "f5c0e1c2663bbd74e5506877f6751df7b542b6924d8b116b4ab884090f7d196d",
    "tags-as-text|v1-chat-complete-tools":
        "0adf1f36b94cb4323cbcbc870142c293867443ff3ed02ecc31b11513dd5a1078",
    "tags-as-text|v1-chat-stream-tools":
        "afa1b5e51295b497f0888626298d09bf7f16ab47312af527b47798ad7037d2a3",
    "tags-as-text|chat-complete-json":
        "a6ffc9462d357150a605af6ddb7599bb67617d6b55d57656b8b10e4ac48e7afc",
    "tags-as-text|generate-complete":
        "94bdf7e0fe6aa6d4f731c0616d3a86eb8174475d08f4cfaa837eb02b4dea914a",
    "tags-as-text|generate-stream":
        "a2c4a4f12f9d1c2616a5700168d8badba720586d18574f23df080b3abdcdbf45",
    "tags-as-text|v1-completion":
        "0ed0a2ec60e931a462b255d3814640623c7ed5be96448cbf4680c2328106fabb",
    "tags-as-text|v1-completion-stream":
        "763efef416e7b561e4a2284837032800b8de71c342479fccd1c806a6c7208693",
    "tags-as-text|generate-complete-json":
        "94bdf7e0fe6aa6d4f731c0616d3a86eb8174475d08f4cfaa837eb02b4dea914a",
    "lone-end-think|chat-complete":
        "c511122b5a35c73cc96ffb552ae50f54e971f45306c17f2387ed6c3b7fd5650d",
    "lone-end-think|chat-complete-tools":
        "c511122b5a35c73cc96ffb552ae50f54e971f45306c17f2387ed6c3b7fd5650d",
    "lone-end-think|chat-stream":
        "789812bef9072196f9821d97a8c57022d51778a609c9e242cd3c59be96ef5b95",
    "lone-end-think|chat-stream-tools":
        "789812bef9072196f9821d97a8c57022d51778a609c9e242cd3c59be96ef5b95",
    "lone-end-think|v1-chat-complete-tools":
        "b7280c6bb65a33c6fa834c7e562be81985e4873674c485adb68ae921f3294199",
    "lone-end-think|v1-chat-stream-tools":
        "917d4af1ef07b464491aaf06cf3f5ea6ea2172f19f8f53f9a7db686c583c8e2f",
    "lone-end-think|chat-complete-json":
        "c511122b5a35c73cc96ffb552ae50f54e971f45306c17f2387ed6c3b7fd5650d",
    "lone-end-think|generate-complete":
        "f0d58c6ead9b3fca6cc2ba588b8418605ed458594b265fdf47300a6aee404503",
    "lone-end-think|generate-stream":
        "47f49f79b1cf389eadb9f20ba9407d6b24bd7a81f6b81896006febf6adf7d226",
    "lone-end-think|v1-completion":
        "f775b26daf0f4cafe39d563de0a2b9119d1cf74782a30b4e9483f9b2a65145c8",
    "lone-end-think|v1-completion-stream":
        "0a51cb30465df0bc6814e3b06550325f07c9e308a2ac4ac04daf495d5fe3f9f4",
    "lone-end-think|generate-complete-json":
        "f0d58c6ead9b3fca6cc2ba588b8418605ed458594b265fdf47300a6aee404503",
    "end-think-first|chat-complete":
        "c0091c1566f112507de287e61d41d1c76d7c4cdae5de168f76c481369caae82a",
    "end-think-first|chat-complete-tools":
        "c0091c1566f112507de287e61d41d1c76d7c4cdae5de168f76c481369caae82a",
    "end-think-first|chat-stream":
        "7d44d4f1eb1a94d9e9acab3833343231d31c6da09961ae28164310877609a40d",
    "end-think-first|chat-stream-tools":
        "7d44d4f1eb1a94d9e9acab3833343231d31c6da09961ae28164310877609a40d",
    "end-think-first|v1-chat-complete-tools":
        "08a1b26997c7f5ea4b313a9f6ae556623d858a3a0feaa055adfc2076a63ee9ef",
    "end-think-first|v1-chat-stream-tools":
        "6fdbe06d52a9393f196167581a87ddfd20fdaf69232643003270bbfe4224e5a9",
    "end-think-first|chat-complete-json":
        "c0091c1566f112507de287e61d41d1c76d7c4cdae5de168f76c481369caae82a",
    "end-think-first|generate-complete":
        "f475c4037fe0b10f0207c0e0e64b4d140b73e5219bdd63291cc768d1455822d0",
    "end-think-first|generate-stream":
        "102ec54e28fd82f353db2762321f065a6048fb6b7444d45b17d1b4e0a3573218",
    "end-think-first|v1-completion":
        "6e2dff950a26f6e3935d2e32032fbf8fdca547c7e24132a7acd792fccb9c9af9",
    "end-think-first|v1-completion-stream":
        "ab53e0a352a8475646245dad8938d632684bd13d8b85913ed836dcaf30851909",
    "end-think-first|generate-complete-json":
        "f475c4037fe0b10f0207c0e0e64b4d140b73e5219bdd63291cc768d1455822d0",
    "json-call|chat-complete":
        "bbc30c29ae2b43e7efb8ca1c7ceace9e7cd00cd8a2d78bebd350443c957ef39b",
    "json-call|chat-complete-tools":
        "3db5ca8766a44af8e8a8b7a1ec791eb7ab7ed81e89da22c828873094a4ddc278",
    "json-call|chat-stream":
        "950cec5818fab0866a100db0d9e6f117de4b559bff3d954546b17d39229be294",
    "json-call|chat-stream-tools":
        "bcde3c4027fa930a9446504ed429b232ab41d4b0a2fb54f7be33f0623bb90ce6",
    "json-call|v1-chat-complete-tools":
        "dc621571bcbce8dd8315cf9c006cab3ca0aa5ecaadd58f6c506f593bb5851d70",
    "json-call|v1-chat-stream-tools":
        "3bbe911ae7c78898b3006f873d0161b83edad170093140a8b5558980019e21d4",
    "json-call|chat-complete-json":
        "2f5f9dbf88d05603350a7e30cee56b2d64fc04ae1c742177e04c1343263f062a",
    "json-call|generate-complete":
        "73a0c9e406e4fe1764bf16e62f7c04028306c2c455cd257e470ba6596df01599",
    "json-call|generate-stream":
        "374ab2ee095ff16a6c79f9bd1b58b61701a9f6f37f0e2598f6c20e8e64d5ad46",
    "json-call|v1-completion":
        "e33a8fbd2cbde999f9927dc486c4ae5dee55e2de163f328aaad069ea8ae630da",
    "json-call|v1-completion-stream":
        "358012a31fd51e477fda51326e9ce519131c0a82007c27682ca5a44e47ae2517",
    "json-call|generate-complete-json":
        "f8817df49eb0a51446177a3a0af089a5cb9e09b960eea70b57e9ce64fa0efd36",
    "xml-call|chat-complete":
        "b4f731626d37a85c8cbe277c3b7ad58aeae1d36ea048d00fd253f0b7f7269f71",
    "xml-call|chat-complete-tools":
        "a08e32d07e10e026ce8c0f2b531fa9e6b92fc0191a58fd38e493206587350b43",
    "xml-call|chat-stream":
        "d347d321bc49f46980218de372dd94ce23c6e86cae78a0755e789a01e558d72b",
    "xml-call|chat-stream-tools":
        "bbd16a67b60cd73916bfb829789bfc9ea14f52704805059c67942f9ec178273d",
    "xml-call|v1-chat-complete-tools":
        "a6b1e039d4b7c72ae3f2d16952100bdd5f8f106992f980022aab6fdfa3e992f6",
    "xml-call|v1-chat-stream-tools":
        "a0561d67c5d9e21097c12c7e9df28651ad0f35b24cca21cfc3abd72fdf67115b",
    "xml-call|chat-complete-json":
        "b4f731626d37a85c8cbe277c3b7ad58aeae1d36ea048d00fd253f0b7f7269f71",
    "xml-call|generate-complete":
        "c88e1edcaced2512fedee754974c786371e3da8c5fe6f84a4a430b0c65f33254",
    "xml-call|generate-stream":
        "b09a1436203348ab5304594c6087f705a43daa3e47c9c37100f0a7a516a6e67f",
    "xml-call|v1-completion":
        "f77f4c3154183a86c3843b39ce3258b72f52827aef6cf50cbdbb46d4247038fe",
    "xml-call|v1-completion-stream":
        "df03661047e1ee02e820fad68f86fee5aaf1c49f074b8466eafb400a8506c40e",
    "xml-call|generate-complete-json":
        "c88e1edcaced2512fedee754974c786371e3da8c5fe6f84a4a430b0c65f33254",
    "long|chat-complete":
        "803eaac7fafe3fe67da6baca04eb8353174631e5194999cdb7e8dc3f5b846257",
    "long|chat-complete-tools":
        "803eaac7fafe3fe67da6baca04eb8353174631e5194999cdb7e8dc3f5b846257",
    "long|chat-stream":
        "6a3a53b39797578bf2eef34a89cb0b760399664d8e3a003c92d834defbb43328",
    "long|chat-stream-tools":
        "6a3a53b39797578bf2eef34a89cb0b760399664d8e3a003c92d834defbb43328",
    "long|v1-chat-complete-tools":
        "fb627791b3104b0c6babc8d865828a843a25475809a7a5894825c87faabf0b53",
    "long|v1-chat-stream-tools":
        "5f7fa696cf86acb1587a0aa4fb1f44ea9cf103103a7f0ec43299370db9c52745",
    "long|chat-complete-json":
        "803eaac7fafe3fe67da6baca04eb8353174631e5194999cdb7e8dc3f5b846257",
    "long|generate-complete":
        "70538536fd3d6d5716cccc95e22db2727303c7279a687f34eb41427fab9ca29d",
    "long|generate-stream":
        "bac362827749584e2e234b9fa4aec74a1e453c884547ea687333c5c5c85f920b",
    "long|v1-completion":
        "c9cbcb47de0c3a928a08e0da9e75acd89502c3df7304fc766735aee7ce5cd458",
    "long|v1-completion-stream":
        "dee8582920cee04afbeabc6b8436cf7022998b6d29660c189b557ec69022194f",
    "long|generate-complete-json":
        "70538536fd3d6d5716cccc95e22db2727303c7279a687f34eb41427fab9ca29d",
    "json-answer|chat-complete":
        "af4ed0d1e8be3b21e105d56437f6e8ac66b314e478e83080cbc8666b71d1b725",
    "json-answer|chat-complete-tools":
        "af4ed0d1e8be3b21e105d56437f6e8ac66b314e478e83080cbc8666b71d1b725",
    "json-answer|chat-stream":
        "a9b2cc928c0eb63f1a6b0f0de9c1d65b53b1e8e63074e2854186967253c5341c",
    "json-answer|chat-stream-tools":
        "a9b2cc928c0eb63f1a6b0f0de9c1d65b53b1e8e63074e2854186967253c5341c",
    "json-answer|v1-chat-complete-tools":
        "2e70a38467f689292bdab949f1018fc80c4e575b0cf52132d3c114e15ce82789",
    "json-answer|v1-chat-stream-tools":
        "fc2b71a6b1aaf1907d761bb502d2a5a04922e524dce685d8ce513b379df19bd5",
    "json-answer|chat-complete-json":
        "af4ed0d1e8be3b21e105d56437f6e8ac66b314e478e83080cbc8666b71d1b725",
    "json-answer|generate-complete":
        "2e55be89807e8d7bf3710bafce311be6589ec257911aa69d543a0a00ab7cc0f7",
    "json-answer|generate-stream":
        "9c0db58d8eac33c8328ef4ad8d6b002edf76208d98ce92e9960b620412f90fb4",
    "json-answer|v1-completion":
        "ca908a220925a103f7861a6435bd5abc2446d41612fa987958341f91a14be34d",
    "json-answer|v1-completion-stream":
        "dc72b8a4ed7ea8aa1e2e8324501689c22d4d68d65b83b47bcbb44ad702fc0851",
    "json-answer|generate-complete-json":
        "2e55be89807e8d7bf3710bafce311be6589ec257911aa69d543a0a00ab7cc0f7",
    "end-think-then-call|chat-complete":
        "343734c05a07f99da2188ee0a52fda3c255429b560f9647389d92850587fb864",
    "end-think-then-call|chat-complete-tools":
        "48961f38ace380b3ba19bf7842667d149b1a2c9a24bb785d03fcc89ea6aba475",
    "end-think-then-call|chat-stream":
        "8275b7ad342fe0f50bd0a812adb7b3031f381c0d80a6df5a0ca46a4cf0c16bc4",
    "end-think-then-call|chat-stream-tools":
        "e8ee3ddaf31a533085052446eae546eb04d02b1992549dda8e713d4d6fbc9bd3",
    "end-think-then-call|v1-chat-complete-tools":
        "71e97d4cfd7dc3d4fdb330f349bcbabf4b08834a3fca58a4f135f996e9531549",
    "end-think-then-call|v1-chat-stream-tools":
        "befd7ddefc44d2eb594e7eafc354ad9182e1ac0908f8b5d0da843155dd5024f3",
    "end-think-then-call|chat-complete-json":
        "e829f332a4ab08054ab8e7132e365ba9a31b436335585f270faafe5d03fbc885",
    "end-think-then-call|generate-complete":
        "900a4cfa3310f84aa38959ac653b8ffb87f1140c82ee167b81e60046f1a9cbc9",
    "end-think-then-call|generate-stream":
        "db20b17922e7c0645a422507bee325c6dfd12dec871f10c500caa5428c240b1f",
    "end-think-then-call|v1-completion":
        "ade2a2c500550c2e23db9cf1c98a2fda49a452482574a028d9551752844b4773",
    "end-think-then-call|v1-completion-stream":
        "8222203ade1abb08fe01ed9ce6d319a73f4780f0b13db792c5525bc3c0f0cd62",
    "end-think-then-call|generate-complete-json":
        "ac7a82038cdfab83baf03b720136903c8fd62e584e5da46ac36530e0f8066d9e",
}


@pytest.mark.parametrize("name", list(OFF_DIGESTS), ids=list(OFF_DIGESTS))
def test_thinking_off_answers_as_before_the_split(monkeypatch, name):
    tokens_name, mode_name = name.split("|")
    answer = off_answer(monkeypatch, tokens_name, mode_name)

    assert digest(answer) == OFF_DIGESTS[name], json.dumps(answer, indent=1)


def test_every_thinking_off_scenario_has_a_digest():
    assert set(OFF_DIGESTS) == {f"{t}|{m}" for t in OFF_TOKENS for m in OFF_MODES}


def chat_pairs(chunks):
    return [(c["message"].get("thinking", ""), c["message"]["content"]) for c in chunks if not c["done"]]


def generate_pairs(chunks):
    return [(c.get("thinking", ""), c["response"]) for c in chunks if not c["done"]]


ANSWER_AFTER_THINKING = ["Let me", " think.", "</think>", "\n\n", "The ", "answer."]


def test_chat_stream_sends_thinking_and_content_apart(monkeypatch):
    chunks = run(monkeypatch, ANSWER_AFTER_THINKING, stream=True, thinking=True, prompt_text=THINK_PROMPT)

    assert chat_pairs(chunks) == [("Let me", ""), (" think.", ""), ("", "The "), ("", "answer.")]
    assert chunks[-1]["done"] is True and chunks[-1]["done_reason"] == "stop"
    assert "thinking" not in chunks[-1]["message"]
    assert chunks[-1]["eval_count"] == len(ANSWER_AFTER_THINKING)


def test_chat_complete_has_the_thinking_in_its_own_field(monkeypatch):
    body = run(monkeypatch, ANSWER_AFTER_THINKING, thinking=True, prompt_text=THINK_PROMPT)

    assert body["message"]["thinking"] == "Let me think."
    assert body["message"]["content"] == "The answer."
    assert body["eval_count"] == len(ANSWER_AFTER_THINKING)


def test_chat_complete_leaves_out_an_empty_thinking(monkeypatch):
    body = run(monkeypatch, ["Hello", " there"], thinking=True)

    assert "thinking" not in body["message"]
    assert body["message"]["content"] == "Hello there"


def test_the_model_opens_the_thinking_itself_when_the_prompt_does_not(monkeypatch):
    tokens = ["<think>", "a", "</think>", "b"]

    assert chat_pairs(run(monkeypatch, tokens, stream=True, thinking=True)) == [("a", ""), ("", "b")]
    body = run(monkeypatch, tokens, thinking=True)
    assert (body["message"]["thinking"], body["message"]["content"]) == ("a", "b")


def test_a_closing_tag_split_over_tokens_is_found(monkeypatch):
    tokens = ["a</", "think", ">b"]

    assert chat_pairs(run(monkeypatch, tokens, stream=True, thinking=True, prompt_text=THINK_PROMPT)) == \
        [("a", ""), ("", "b")]
    body = run(monkeypatch, tokens, thinking=True, prompt_text=THINK_PROMPT)
    assert (body["message"]["thinking"], body["message"]["content"]) == ("a", "b")


def test_a_closing_tag_split_over_tokens_with_tools_is_found(monkeypatch):
    tokens = ["a</", "think", ">", "b"]

    chunks = run(monkeypatch, tokens, stream=True, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)

    assert chat_pairs(chunks) == [("a", ""), ("", "b")]


def test_a_token_with_the_closing_tag_and_answer_text_is_split(monkeypatch):
    tokens = ["thinking</think>answer"]

    # One chunk with both, as Ollama (server/routes.go, ChatHandler)
    chunks = run(monkeypatch, tokens, stream=True, thinking=True, prompt_text=THINK_PROMPT)
    assert chat_pairs(chunks) == [("thinking", "answer")]
    body = run(monkeypatch, tokens, thinking=True, prompt_text=THINK_PROMPT)
    assert (body["message"]["thinking"], body["message"]["content"]) == ("thinking", "answer")
    chunks = run(monkeypatch, tokens, stream=True, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)
    assert chat_pairs(chunks) == [("thinking", "answer")]


def test_a_first_token_that_is_the_closing_tag_gives_no_thinking(monkeypatch):
    # The prompt opens the thinking, but the model skips it
    chunks = run(monkeypatch, ["</think>", "answer"], stream=True, thinking=True, prompt_text=THINK_PROMPT)

    assert chat_pairs(chunks) == [("", "answer")]
    assert all("thinking" not in c["message"] for c in chunks)
    body = run(monkeypatch, ["</think>", "answer"], thinking=True, prompt_text=THINK_PROMPT)
    assert "thinking" not in body["message"] and body["message"]["content"] == "answer"


def test_a_prompt_that_does_not_end_with_the_opening_tag_gives_content_without_a_tag(monkeypatch):
    # As Ollama (thinking/parser.go, eat): an answer that does not start with the tag is all content
    tokens = [" plain ", "</think>answer"]

    assert chat_pairs(run(monkeypatch, tokens, stream=True, thinking=True, prompt_text="<|im_start|>assistant\n")) == \
        [("", " plain "), ("", "</think>answer")]


def test_a_partial_tag_at_the_end_of_the_answer_is_dropped_as_ollama_does(monkeypatch):
    # As Ollama (server/routes.go, ChatHandler): the done chunk does not send the held text
    chunks = run(monkeypatch, ["abc</thi"], stream=True, thinking=True, prompt_text=THINK_PROMPT)
    assert chat_pairs(chunks) == [("abc", "")]
    assert chunks[-1]["done"] is True and chunks[-1]["eval_count"] == 1

    body = run(monkeypatch, ["abc</thi"], thinking=True, prompt_text=THINK_PROMPT)
    assert (body["message"]["thinking"], body["message"]["content"]) == ("abc", "")


def test_a_partial_opening_tag_held_to_the_end_gives_no_chunk_on_chat(monkeypatch):
    chunks = run(monkeypatch, ["<thi"], stream=True, thinking=True)

    assert chat_pairs(chunks) == []
    assert chunks[-1]["done"] is True


@pytest.mark.parametrize("call", [JSON_CALL, XML_CALL], ids=["json", "xml"])
def test_a_tool_call_answer_keeps_its_thinking_in_the_thinking_field(monkeypatch, call):
    tokens = ["I should check.", "</think>", "\n\n", call]

    body = run(monkeypatch, tokens, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT, volatile=True)
    assert without_id_and_index(body["message"]["tool_calls"]) == PARIS_CALL
    assert body["message"]["thinking"] == "I should check."
    assert body["message"]["content"] == ""
    assert body["done_reason"] == "stop"

    chunks = run(monkeypatch, tokens, stream=True, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT, volatile=True)
    assert chat_pairs(chunks) == [("I should check.", ""), ("", "")]
    assert without_id_and_index(chunks[1]["message"]["tool_calls"]) == PARIS_CALL
    assert chunks[-1]["done_reason"] == "stop"


def test_a_call_drafted_in_the_thinking_is_no_call(monkeypatch):
    tokens = [f"maybe {JSON_CALL} no", "</think>", "It is sunny."]

    body = run(monkeypatch, tokens, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)

    assert "tool_calls" not in body["message"]
    assert body["message"]["content"] == "It is sunny."
    assert JSON_CALL in body["message"]["thinking"]


def test_the_format_is_read_from_the_answer_not_from_the_thinking(monkeypatch):
    tokens = ['maybe {"x": 1} fits', "</think>", '{"a": 1}']

    body = run(monkeypatch, tokens, format_spec="json", thinking=True, prompt_text=THINK_PROMPT)

    assert body["message"]["content"] == '{"a": 1}'
    assert body["message"]["thinking"] == 'maybe {"x": 1} fits'


def test_generate_stream_sends_thinking_and_response_apart(monkeypatch):
    chunks = run(monkeypatch, ANSWER_AFTER_THINKING, kind="generate", stream=True, thinking=True,
                 prompt_text=THINK_PROMPT)

    # As Ollama (server/routes.go, GenerateHandler): a chunk for each token, also if the parser returns
    # no text for it
    assert generate_pairs(chunks) == [("Let me", ""), (" think.", ""), ("", ""), ("", ""), ("", "The "), ("", "answer.")]
    assert chunks[-1]["done"] is True and "thinking" not in chunks[-1]


def test_generate_complete_has_the_thinking_in_its_own_field(monkeypatch):
    body = run(monkeypatch, ANSWER_AFTER_THINKING, kind="generate", thinking=True, prompt_text=THINK_PROMPT)

    assert body["thinking"] == "Let me think."
    assert body["response"] == "The answer."
    assert body["eval_count"] == len(ANSWER_AFTER_THINKING)


def test_generate_leaves_out_an_empty_thinking(monkeypatch):
    body = run(monkeypatch, ["Hello"], kind="generate", thinking=True)
    chunks = run(monkeypatch, ["Hello"], kind="generate", stream=True, thinking=True)

    assert "thinking" not in body and body["response"] == "Hello"
    assert all("thinking" not in c for c in chunks)


def test_generate_a_closing_tag_split_over_tokens_and_a_mixed_token(monkeypatch):
    chunks = run(monkeypatch, ["a</", "think", ">b</think>c"], kind="generate", stream=True, thinking=True,
                 prompt_text=THINK_PROMPT)
    assert generate_pairs(chunks) == [("a", ""), ("", ""), ("", "b</think>c")]

    chunks = run(monkeypatch, ["a</think>b"], kind="generate", stream=True, thinking=True, prompt_text=THINK_PROMPT)
    assert generate_pairs(chunks) == [("a", "b")]


def test_generate_the_model_opens_the_thinking_itself(monkeypatch):
    body = run(monkeypatch, ["<think>", "a", "</think>", "b"], kind="generate", thinking=True)

    assert (body["thinking"], body["response"]) == ("a", "b")


def test_generate_the_format_is_read_from_the_answer(monkeypatch):
    body = run(monkeypatch, ['maybe {"x": 1}', "</think>", '{"a": 1}'], kind="generate", format_spec="json",
               thinking=True, prompt_text=THINK_PROMPT)

    assert body["response"] == '{"a": 1}' and body["thinking"] == 'maybe {"x": 1}'


def test_a_generate_chunk_has_no_message_and_ends_with_stop(monkeypatch):
    handler = _server_utils(monkeypatch, []).GenerateEndpointHandler

    assert "message" not in handler.format_streaming_chunk("m", "x")
    assert handler.format_streaming_chunk("m", "", True, {})["done_reason"] == "stop"


def deltas(chunks):
    return [c["choices"][0]["delta"] for c in chunks if c["choices"]]


def test_v1_chat_stream_sends_the_thinking_as_reasoning(monkeypatch):
    chunks = run(monkeypatch, ["Let me", " think.", "</think>", "Answer"], openai=True, stream=True, thinking=True,
                 prompt_text=THINK_PROMPT)

    got = deltas(chunks)
    assert got[0] == {"content": "", "role": "assistant", "reasoning": "Let me"}
    assert got[1] == {"content": "", "reasoning": " think."}
    assert got[2] == {"content": "Answer"}
    assert got[3] == {}
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_v1_chat_stream_splits_a_chunk_with_thinking_and_content_in_two(monkeypatch):
    chunks = run(monkeypatch, ["abc</think>def"], openai=True, stream=True, thinking=True, prompt_text=THINK_PROMPT)

    got = [c["choices"][0] for c in chunks if c["choices"]]
    # As Ollama (openai/openai.go, ToStreamChunks)
    assert got[0]["delta"] == {"role": "assistant", "reasoning": "abc"}
    assert got[1]["delta"] == {"content": "def"}
    assert got[0]["finish_reason"] is None


def test_v1_chat_stream_splits_the_tool_call_chunk_from_its_reasoning(monkeypatch):
    ollama_line = json.dumps({
        "model": "m", "message": {"role": "assistant", "content": "", "thinking": "hmm", "tool_calls": [
            {"id": "call_1", "function": {"index": 1, "name": "get_weather", "arguments": {"city": "Paris"}}}]},
        "done": False})
    fu = _load_format_utils(monkeypatch, "_test_thinking_output_format_utils")

    chunks = [json.loads(c[len("data: "):]) for c in
              fu.ollama_chat_stream_to_openai_chat_completions_chunks([ollama_line], "id", 1)]

    assert len(chunks) == 2
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "reasoning": "hmm"}
    second = chunks[1]["choices"][0]["delta"]
    assert "reasoning" not in second and "role" not in second
    assert second["tool_calls"] == [{"id": "call_1", "type": "function", "index": 1,
                                     "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]


def test_v1_chat_stream_puts_the_finish_reason_after_the_split_chunks(monkeypatch):
    ollama_line = json.dumps({
        "model": "m", "message": {"role": "assistant", "content": "x", "thinking": "hmm"}, "done": True,
        "done_reason": "stop"})
    fu = _load_format_utils(monkeypatch, "_test_thinking_output_format_utils")

    chunks = [c for c in fu.ollama_chat_stream_to_openai_chat_completions_chunks([ollama_line], "id", 1)]
    payloads = [json.loads(c[len("data: "):]) for c in chunks if "[DONE]" not in c]

    assert [p["choices"][0]["finish_reason"] for p in payloads if p["choices"]] == [None, None, "stop"]


def test_v1_chat_complete_has_message_reasoning(monkeypatch):
    body = run(monkeypatch, ANSWER_AFTER_THINKING, openai=True, thinking=True, prompt_text=THINK_PROMPT)

    message = body["choices"][0]["message"]
    assert message["reasoning"] == "Let me think."
    assert message["content"] == "The answer."


def test_v1_chat_complete_keeps_reasoning_with_a_tool_call(monkeypatch):
    body = run(monkeypatch, ["I should check.", "</think>", JSON_CALL], openai=True, tools=WEATHER_TOOLS,
               thinking=True, prompt_text=THINK_PROMPT)

    message = body["choices"][0]["message"]
    assert message["reasoning"] == "I should check."
    assert message["tool_calls"][0]["function"]["name"] == "get_weather"
    assert body["choices"][0]["finish_reason"] == "tool_calls"


def test_v1_chat_without_thinking_has_no_reasoning_key(monkeypatch):
    body = run(monkeypatch, ["Hello"], openai=True, thinking=True)
    chunks = run(monkeypatch, ["Hello"], openai=True, stream=True, thinking=True)

    assert "reasoning" not in body["choices"][0]["message"]
    assert all("reasoning" not in d for d in deltas(chunks))


@pytest.mark.parametrize("stream", [False, True], ids=["json", "stream"])
@pytest.mark.parametrize("kind", ["chat", "generate"])
def test_a_level_splits_the_thinking_like_true(monkeypatch, kind, stream):
    low, on = (run(monkeypatch, ANSWER_AFTER_THINKING, kind=kind, stream=stream, thinking=thinking,
                   prompt_text=THINK_PROMPT) for thinking in ("low", True))
    assert low == on
    assert "Let me" in json.dumps(low) and "</think>" not in json.dumps(low)


def test_v1_completions_drop_the_thinking(monkeypatch):
    body = run(monkeypatch, ANSWER_AFTER_THINKING, kind="generate", openai=True, thinking=True,
               prompt_text=THINK_PROMPT)
    chunks = run(monkeypatch, ANSWER_AFTER_THINKING, kind="generate", openai=True, stream=True, thinking=True,
                 prompt_text=THINK_PROMPT)

    assert body["choices"][0]["text"] == "The answer."
    assert "".join(c["choices"][0]["text"] for c in chunks if c["choices"]) == "The answer."
    assert "Let me" not in json.dumps(body) and "Let me" not in json.dumps(chunks)
    assert "reasoning" not in json.dumps(chunks) and "thinking" not in json.dumps(chunks)


class FakeTokenizer:
    chat_template = "{{ messages }}"

    def __init__(self):
        self.messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return "rendered"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1, 2, 3]}


def prepared_messages(monkeypatch, messages, system=""):
    server_utils = _server_utils(monkeypatch, [], patch_prepare_prompt=False)
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(server_utils.EndpointHandler, "get_tokenizer", staticmethod(lambda model_name: tokenizer))
    server_utils.EndpointHandler.prepare_prompt("m", messages, system)
    return tokenizer.messages


def test_prepare_prompt_passes_the_thinking_of_an_assistant_message_as_reasoning_content(monkeypatch):
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "thinking": "I should check.",
         "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
        {"role": "tool", "content": "sunny"},
    ]
    before = json.loads(json.dumps(messages))

    got = prepared_messages(monkeypatch, messages)

    assert got[1]["reasoning_content"] == "I should check."
    assert got[1]["tool_calls"] == messages[1]["tool_calls"] and got[1]["content"] == ""
    assert messages == before
    assert "reasoning_content" not in messages[1]


def test_prepare_prompt_leaves_the_other_messages_as_they_are(monkeypatch):
    messages = [
        {"role": "user", "content": "q", "thinking": "not an assistant"},
        {"role": "assistant", "content": "a", "thinking": "mine", "reasoning_content": "theirs"},
        {"role": "assistant", "content": "b", "thinking": ""},
        {"role": "assistant", "content": "c"},
    ]

    got = prepared_messages(monkeypatch, messages)

    assert got[0] is messages[0] and "reasoning_content" not in got[0]
    assert got[1]["reasoning_content"] == "theirs"
    assert got[2] is messages[2] and got[3] is messages[3]


def test_prepare_prompt_maps_after_the_system_message_is_added(monkeypatch):
    messages = [{"role": "assistant", "content": "a", "thinking": "t"}]

    got = prepared_messages(monkeypatch, messages, system="be brief")

    assert got[0] == {"role": "system", "content": "be brief"}
    assert got[1]["reasoning_content"] == "t"


# As Ollama (openai/openai.go, FromChatRequest): the thinking of a /v1 message comes from its
# "reasoning". A "thinking" key has no effect
def _v1_messages(monkeypatch, messages):
    fu = _load_format_utils(monkeypatch, "_test_thinking_output_format_utils")
    return fu.openai_to_ollama_chat_request({"model": "m", "messages": messages})["messages"]


def test_v1_assistant_reasoning_becomes_thinking(monkeypatch):
    out = _v1_messages(monkeypatch, [{"role": "user", "content": "q"},
                                     {"role": "assistant", "content": "a", "reasoning": "r"}])
    assert out[1] == {"role": "assistant", "content": "a", "thinking": "r"}


def test_v1_reasoning_reaches_the_template_as_reasoning_content(monkeypatch):
    messages = _v1_messages(monkeypatch, [{"role": "user", "content": "q"},
                                          {"role": "assistant", "content": "a", "reasoning": "r"},
                                          {"role": "user", "content": "q2"}])
    got = prepared_messages(monkeypatch, messages)
    assistant = [m for m in got if m.get("role") == "assistant"]
    assert assistant and assistant[0]["reasoning_content"] == "r"


@pytest.mark.parametrize("message", [
    {"role": "assistant", "content": "a", "thinking": "t"},
    {"role": "assistant", "content": "a", "reasoning": ""},
    {"role": "assistant", "content": "a", "reasoning": None, "thinking": "t"},
])
def test_v1_message_without_reasoning_has_no_thinking(monkeypatch, message):
    out = _v1_messages(monkeypatch, [{"role": "user", "content": "q"}, dict(message)])
    assert "thinking" not in out[1] and "reasoning" not in out[1]


# str.lower() makes two characters of U+0130 (the dotted capital I), so an index from a lowered copy of
# the text cuts the answer at the wrong place
@pytest.mark.parametrize("call", [JSON_CALL, XML_CALL], ids=["json", "xml"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("layout", ["one-token", "tag-with-thinking", "own-tokens"])
def test_a_thinking_with_dotted_capital_i_keeps_the_tool_call(monkeypatch, call, stream, layout):
    thinking = "Kullanıcı İstanbul İİ hava"
    tokens = {"one-token": [thinking + "</think>" + call],
              "tag-with-thinking": [thinking + "</think>", call],
              "own-tokens": [thinking, "</think>", call]}[layout]

    out = run(monkeypatch, tokens, stream=stream, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT, volatile=True)

    message = out if not stream else None
    if stream:
        calls = [tc for c in out for tc in (c["message"].get("tool_calls") or [])]
        assert without_id_and_index(calls) == PARIS_CALL
        assert "".join(c["message"].get("thinking", "") for c in out) == thinking
        assert out[-1]["done_reason"] == "stop"
    else:
        assert without_id_and_index(message["message"]["tool_calls"]) == PARIS_CALL
        assert message["message"]["thinking"] == thinking
        assert message["done_reason"] == "stop"


# For a request with images, the worker gets the rendered text and not the token ids. The handler has a
# separate branch for it, which must also use that text to find an opening tag at its end
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("kind", ["chat", "generate"])
def test_a_request_with_images_feeds_the_opening_tag_from_the_rendered_prompt(monkeypatch, kind, stream):
    server_utils = _server_utils(monkeypatch, ["The user asks.", "</think>", "Sunny."], THINK_PROMPT)
    manager = sys.modules["rkllama.api.variables"].worker_manager_rkllm
    sent = []

    def multimodal(model_name, prompt, images, prompt_cache_file, options, request_id=None):
        sent.append((prompt, images))
        return manager.inference(model_name, prompt, prompt_cache_file, options, request_id=request_id)

    monkeypatch.setattr(manager, "multimodal", multimodal, raising=False)
    if kind == "chat":
        answer = server_utils.ChatEndpointHandler.handle_request(
            "qwen-test", [dict(m) for m in Q], stream=stream, enable_thinking=True, images=["aW1n"], api="ollama")
    else:
        answer = server_utils.GenerateEndpointHandler.handle_request(
            "qwen-test", "q", stream=stream, enable_thinking=True, images=["aW1n"], api="ollama")
    if stream:
        chunks = [json.loads(line) for line in answer.response]
        pairs = chat_pairs(chunks) if kind == "chat" else generate_pairs(chunks)
        thinking = "".join(t for t, _ in pairs)
        content = "".join(c for _, c in pairs)
    else:
        body = json.loads(answer[0].get_data())
        part = body["message"] if kind == "chat" else body
        thinking, content = part.get("thinking", ""), part["content" if kind == "chat" else "response"]
    assert sent == [(THINK_PROMPT, ["aW1n"])]
    assert thinking == "The user asks."
    assert content == "Sunny."


# As Ollama (thinking/parser.go, eat): if neither the prompt nor the answer opens the thinking, the
# whole answer is content
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_thinking_on_without_any_tag_gives_the_answer_and_its_call(monkeypatch, stream):
    out = run(monkeypatch, [JSON_CALL], stream=stream, tools=WEATHER_TOOLS, thinking=True, prompt_text="prompt", volatile=True)
    chunks = out if stream else [out]
    assert without_id_and_index([tc for c in chunks for tc in (c["message"].get("tool_calls") or [])]) == PARIS_CALL
    assert all("thinking" not in c["message"] for c in chunks)
    assert chunks[-1]["done_reason"] == "stop"


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_thinking_on_without_any_tag_and_without_a_call_gives_the_text_as_content(monkeypatch, stream):
    out = run(monkeypatch, ["It is", " sunny."], stream=stream, tools=WEATHER_TOOLS, thinking=True, prompt_text="prompt")
    chunks = out if stream else [out]
    assert "".join(c["message"]["content"] for c in chunks) == "It is sunny."
    assert all("thinking" not in c["message"] for c in chunks)
    assert "tool_calls" not in chunks[-1]["message"]
