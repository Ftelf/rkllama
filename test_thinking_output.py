"""
Off-device tests for the think-tag split of /api/chat, /api/generate and /v1 (issue #228).

The REAL server_utils.py and format_utils.py run behind a fake model worker that replays
fixed tokens (harness of test_tool_calls.py). The think-tag parser itself is pinned in
test_thinking_parser.py; here is how the handlers use it.
"""
import hashlib
import json
import sys

import pytest

from test_tool_calls import (
    JSON_CALL, PARIS_CALL, THINK_PROMPT, WEATHER_TOOLS, XML_CALL, _load_format_utils, _server_utils, route_answer,
)

Q = [{"role": "user", "content": "q"}]


# --- harness ---------------------------------------------------------------------------

def _drop_volatile(obj):
    """The answer without what differs from run to run: times, durations, generated ids."""
    if isinstance(obj, dict):
        return {k: _drop_volatile(v) for k, v in obj.items()
                if k not in ("created_at", "created", "id") and "duration" not in k}
    if isinstance(obj, list):
        return [_drop_volatile(v) for v in obj]
    return obj


def run(monkeypatch, tokens, *, kind="chat", stream=False, openai=False, tools=None, thinking=False,
        format_spec=None, prompt_text="prompt", volatile=False):
    """One request through the REAL handler and, on /v1, the REAL converter, as the route sends it.
    Non-stream: the parsed body. Stream: the list of parsed chunks (without the [DONE] marker)."""
    server_utils = _server_utils(monkeypatch, tokens, prompt_text)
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


# --- thinking off: the answer is the one before the think-tag split (issue #228, scope item 6) ---
# Each scenario's answer, without times and ids, is pinned by a digest taken from the code
# before the split went in (key order included). Thinking off must give the same bytes: the
# tags stay in the text, a lone "</think>" token still counts as no answer token for the
# tool-call hold, the /v1 chunks have no reasoning.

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


# Taken from the code before the split, with the same scenarios (tokens name | mode name). For issue #102
# the /v1 answers lost the usage chunk and the speed keys of the usage, and for issue #109 the /api tool-call answers end with done_reason "stop": nothing else changed
OFF_DIGESTS = {
    "plain|chat-complete":
        "95b9d0df2c7bfc7facf2d2cbe3c10c37814a0670c3dac01828065e76890c2deb",
    "plain|chat-complete-tools":
        "95b9d0df2c7bfc7facf2d2cbe3c10c37814a0670c3dac01828065e76890c2deb",
    "plain|chat-stream":
        "d6ad795b4f190cb4c1a53bc0deb858559d8b8380e15701ad20f5ec9e413dcbd6",
    "plain|chat-stream-tools":
        "d6ad795b4f190cb4c1a53bc0deb858559d8b8380e15701ad20f5ec9e413dcbd6",
    "plain|v1-chat-complete-tools":
        "3d49e998e6198b6a98b819473a3b9b02b05d75aa4678139f1741fa4c45b942df",
    "plain|v1-chat-stream-tools":
        "0468d260fe2edf596d25db36fc275f5d7f83e641334d15bdce1b5e3c4b45235b",
    "plain|chat-complete-json":
        "95b9d0df2c7bfc7facf2d2cbe3c10c37814a0670c3dac01828065e76890c2deb",
    "plain|generate-complete":
        "c2b9f303cb67e4024cb06a3d1222087b0d506aeda5b1976da9520b149065539f",
    "plain|generate-stream":
        "a28bfc5e7e1336ff089e17890ade5b797ccac88fd23be994c12536e708db4e5b",
    "plain|v1-completion":
        "11498bcb91aba2d720e5bcaa62e9fad1d63e5bf5ed1904e4e580abf906f005dc",
    "plain|v1-completion-stream":
        "247f3d33d008115e8fd0169bb8a0a52d439f873abdc6ea783de15749ba17d823",
    "plain|generate-complete-json":
        "c2b9f303cb67e4024cb06a3d1222087b0d506aeda5b1976da9520b149065539f",
    "tags-as-text|chat-complete":
        "7cc7dd01936d6ab73e3e742e656cc153d3813a54298f5004da1f269a0c7c2523",
    "tags-as-text|chat-complete-tools":
        "7cc7dd01936d6ab73e3e742e656cc153d3813a54298f5004da1f269a0c7c2523",
    "tags-as-text|chat-stream":
        "e3f7a4907a4f5e0779f0aba43ef6827ff9d38ca243c91efe3816458901eac63f",
    "tags-as-text|chat-stream-tools":
        "e3f7a4907a4f5e0779f0aba43ef6827ff9d38ca243c91efe3816458901eac63f",
    "tags-as-text|v1-chat-complete-tools":
        "a5ee4b74e1db02e8b061e7856f4a14531f6e430a8d04bfe799080d61d61384a5",
    "tags-as-text|v1-chat-stream-tools":
        "76682e97717dc51108cec3280aae67f76e097feb91a0b8b985416a096fdfaeb6",
    "tags-as-text|chat-complete-json":
        "7cc7dd01936d6ab73e3e742e656cc153d3813a54298f5004da1f269a0c7c2523",
    "tags-as-text|generate-complete":
        "cb4e10a45df8e824fa19b1ae385597a0cb20029c9d27eeab6ab588897b83fa5a",
    "tags-as-text|generate-stream":
        "fb9773cb57d1ce05a731ad14230c7ef79eea215069c92c084cee9ddb2e4ac6d4",
    "tags-as-text|v1-completion":
        "cc911381fda3db63c2b91860a9e7b8792bf0eade2c1740dfdf5a64c809008b64",
    "tags-as-text|v1-completion-stream":
        "391ce034b4352aa41e2231c173736bbe1a5c5cf5dccfe194c0b2530ea4a7ca01",
    "tags-as-text|generate-complete-json":
        "cb4e10a45df8e824fa19b1ae385597a0cb20029c9d27eeab6ab588897b83fa5a",
    "lone-end-think|chat-complete":
        "e717ee00165587df474eb24b39d4bf8588e07f1b64329683830523a6df807011",
    "lone-end-think|chat-complete-tools":
        "e717ee00165587df474eb24b39d4bf8588e07f1b64329683830523a6df807011",
    "lone-end-think|chat-stream":
        "fded4cd940f2e2a57a5a969ca529db581d584d7d0660c608bac109dd7b2de938",
    "lone-end-think|chat-stream-tools":
        "fded4cd940f2e2a57a5a969ca529db581d584d7d0660c608bac109dd7b2de938",
    "lone-end-think|v1-chat-complete-tools":
        "6381e9a07409559a5aafb11e5daff3b9b98f49ab18a459fe73bd796fe83c3bd1",
    "lone-end-think|v1-chat-stream-tools":
        "f94d79cb82f06696f743b23905112ebeef794c497712300021b8f600a4ba201b",
    "lone-end-think|chat-complete-json":
        "e717ee00165587df474eb24b39d4bf8588e07f1b64329683830523a6df807011",
    "lone-end-think|generate-complete":
        "98f2dc7af2e9268efd9b64efd20f390e6098c42b448f20879a8a183665d352d7",
    "lone-end-think|generate-stream":
        "8dcdf17de548b9e3d20694e640953b5623ebf2061bf6794faf8291ec83340a9f",
    "lone-end-think|v1-completion":
        "d3b128fcde103963968c0d0671272b3fac4c072946136d0f8f2a74715233e010",
    "lone-end-think|v1-completion-stream":
        "1e1da00b425afcb8e2a044eb4663ce94d6bb8be9d927a68e5e05edde5f490c95",
    "lone-end-think|generate-complete-json":
        "98f2dc7af2e9268efd9b64efd20f390e6098c42b448f20879a8a183665d352d7",
    "end-think-first|chat-complete":
        "ff64e4cf56771372b3cd3c50bd2f9cdebe1e6c960b3ba6241bdcdf3b2444cdd5",
    "end-think-first|chat-complete-tools":
        "ff64e4cf56771372b3cd3c50bd2f9cdebe1e6c960b3ba6241bdcdf3b2444cdd5",
    "end-think-first|chat-stream":
        "a79a23ab9700c274d09095d08cb1a77320b392fd551f0ca20924f30edec32392",
    "end-think-first|chat-stream-tools":
        "a79a23ab9700c274d09095d08cb1a77320b392fd551f0ca20924f30edec32392",
    "end-think-first|v1-chat-complete-tools":
        "49f2ad2f421539350e5b7fce9b0df3b87451574d9debeb46f1a1a1150926db85",
    "end-think-first|v1-chat-stream-tools":
        "6a70c2cb5681a86ce5bed47feb020c8df6c76c22ea8484ced3390291ab3bfb0e",
    "end-think-first|chat-complete-json":
        "ff64e4cf56771372b3cd3c50bd2f9cdebe1e6c960b3ba6241bdcdf3b2444cdd5",
    "end-think-first|generate-complete":
        "7b304369fe058564b4619431339e35319ecf5435113aac0ed3e818e6f54e79d4",
    "end-think-first|generate-stream":
        "ccf54ed560774e0eb36373c3b12a9fe6214c4c21c74ca0ac0ea39d461bfac3a5",
    "end-think-first|v1-completion":
        "2ae63f4f2ff865d46414acb508b10c8f48b49026589643ad42f265050c4ed20f",
    "end-think-first|v1-completion-stream":
        "54c5181a0ee16b5d27611b703dbca2fc5ba361f1ab35672235705118dadd4538",
    "end-think-first|generate-complete-json":
        "7b304369fe058564b4619431339e35319ecf5435113aac0ed3e818e6f54e79d4",
    "json-call|chat-complete":
        "db7e94f1f183c97904a819499d891286f78e57e874739407a5951cac1eae5a42",
    "json-call|chat-complete-tools":
        "dbe6634d69271ae72a25ca90c4fc7b76d99dc42ccd4ad19552811410407d0243",
    "json-call|chat-stream":
        "eb4fc51e46ac02e183ff034bdb5a9728b14e5bfb04f6d7f2ea095716af510f16",
    "json-call|chat-stream-tools":
        "5550bdf2b295d4385074cf6ee9a30e3b4e6ed8ee274321de3097943bea826e27",
    "json-call|v1-chat-complete-tools":
        "c454558ec4d9905a61ad7ad4953fce6440dc124b8d052335d9e126fc3ebc87dd",
    "json-call|v1-chat-stream-tools":
        "a7966ba5e8b85df650fce9558afdba3072dae2f5aa0290e1b1a05cd354bac208",
    "json-call|chat-complete-json":
        "f5338368216449fac7535f5a47725b7926fef3b3265f18e3e2f1e3c84f7f4097",
    "json-call|generate-complete":
        "61b3d169c412cee6c22d5630228cd83fb1981935cdc3484c697a8bbd5b02a659",
    "json-call|generate-stream":
        "f85e4fe9280250f9ed45ea1aa7f1c82254dfdbdefdbd814878336fed0f8976e7",
    "json-call|v1-completion":
        "eda0da89b841c77bfd3c95f8ee4dd403a294ad129248dceb7b74a76662ce7bd7",
    "json-call|v1-completion-stream":
        "8829b9e50d05426be1f20af1e5e55839bdfa4e140b36b2e777fd27302f7c8068",
    "json-call|generate-complete-json":
        "04912734fd93113f044bb2b41aabfd082e0439ce8ec125733927875cede2516b",
    "xml-call|chat-complete":
        "2ef2dd6689661101292a65fc34c6c828982df34f8c5bb27b8a10fd194db6fa95",
    "xml-call|chat-complete-tools":
        "f32176c209eb7dbc0339d397cc03c6fcf3875ce22f4444522c537b54618496f7",
    "xml-call|chat-stream":
        "787983156a20031b205c3627b3673fcdfbc22ba77ad0248ed94176d85bdb5a24",
    "xml-call|chat-stream-tools":
        "5550bdf2b295d4385074cf6ee9a30e3b4e6ed8ee274321de3097943bea826e27",
    "xml-call|v1-chat-complete-tools":
        "2a8461c94279221d6399ce639510e6ee441d85115752d0e6f0f56031390be5fe",
    "xml-call|v1-chat-stream-tools":
        "a7966ba5e8b85df650fce9558afdba3072dae2f5aa0290e1b1a05cd354bac208",
    "xml-call|chat-complete-json":
        "2ef2dd6689661101292a65fc34c6c828982df34f8c5bb27b8a10fd194db6fa95",
    "xml-call|generate-complete":
        "fe32cbe0bbf3c38c182ac19207821d0b4c6de3999ea659f20a354b4850b22288",
    "xml-call|generate-stream":
        "f480beba34afb3455651d322280d146434caef5d6ed3fdc91e6b7b9750e3ed99",
    "xml-call|v1-completion":
        "a22a26debb264fbe06b92bea2f4491ea8ea64dd003fb4d1adf87014cba9e6bb6",
    "xml-call|v1-completion-stream":
        "26e7e701b4747b677ec9dd60b19f29e901ff7355356423fffcff81d52d5d8b10",
    "xml-call|generate-complete-json":
        "fe32cbe0bbf3c38c182ac19207821d0b4c6de3999ea659f20a354b4850b22288",
    "long|chat-complete":
        "0daf5cfdd642e0786a6c90dee92aa45b1ce96dce73f081447188540887775ca9",
    "long|chat-complete-tools":
        "0daf5cfdd642e0786a6c90dee92aa45b1ce96dce73f081447188540887775ca9",
    "long|chat-stream":
        "c59171b9a4ccbd4c177f49cda617a48d9eaa529f6aee65fd542f0167d86aca22",
    "long|chat-stream-tools":
        "c59171b9a4ccbd4c177f49cda617a48d9eaa529f6aee65fd542f0167d86aca22",
    "long|v1-chat-complete-tools":
        "183806da7349d03c57d43cef5e7ea0ff02d1cb9d745e2d075462f88784d92877",
    "long|v1-chat-stream-tools":
        "5c5e78ca3ac551b748a071990bbe1a2b00cffcc7001715e3ad43fbac16c300f3",
    "long|chat-complete-json":
        "0daf5cfdd642e0786a6c90dee92aa45b1ce96dce73f081447188540887775ca9",
    "long|generate-complete":
        "5593515e2cd0105d0281c20768d9e0ff71bfdc655f3dc3eab89f3445364422d4",
    "long|generate-stream":
        "0d190a0e3262d4d091b3e81da08ca02e6b249a5195a493dfaca82cf5cc774bbd",
    "long|v1-completion":
        "8276ec3fa5ee1f310e2453a632d1524318505b55202468e7b22f7a462a5b70ee",
    "long|v1-completion-stream":
        "58697eaf464cd2f482ddb6eafaecbce386f12880dd49717c21d2962deb5bbff6",
    "long|generate-complete-json":
        "5593515e2cd0105d0281c20768d9e0ff71bfdc655f3dc3eab89f3445364422d4",
    "json-answer|chat-complete":
        "94295af9c13106227ef876fa10ebd94390e8f83ae91c40a4a778656f1e95cfc3",
    "json-answer|chat-complete-tools":
        "94295af9c13106227ef876fa10ebd94390e8f83ae91c40a4a778656f1e95cfc3",
    "json-answer|chat-stream":
        "4d015bef82d3fd15e7bf67d7c11d9052799f185f3ec8b8d77d2c70cdf3d6157c",
    "json-answer|chat-stream-tools":
        "4d015bef82d3fd15e7bf67d7c11d9052799f185f3ec8b8d77d2c70cdf3d6157c",
    "json-answer|v1-chat-complete-tools":
        "f096f6d907b1bfed205fee592a6f92b7ee41bdb03972d43e476b889a0212b897",
    "json-answer|v1-chat-stream-tools":
        "877f069089483e3f28db2c292cd1bf591317c8a16a25f9fe3c4dbce1fee737ad",
    "json-answer|chat-complete-json":
        "94295af9c13106227ef876fa10ebd94390e8f83ae91c40a4a778656f1e95cfc3",
    "json-answer|generate-complete":
        "11f991c13852d847110277dd7acc0d150eecbde48abfea90da16ec0c210056c9",
    "json-answer|generate-stream":
        "df413b2385d3bbb85373b979c8e6419d24d3409d6a731d4673463cbc2f339556",
    "json-answer|v1-completion":
        "d7d583328beabded7a4f7997236d3c617703a85c044f0741cd26e14524678496",
    "json-answer|v1-completion-stream":
        "bfbfee359129d5ab32f01d8a1c958f3aa49f0231137c1590e8f0df188e1aec36",
    "json-answer|generate-complete-json":
        "11f991c13852d847110277dd7acc0d150eecbde48abfea90da16ec0c210056c9",
    "end-think-then-call|chat-complete":
        "4eabc23190b2abe07bd90787047e2b67db834fd2140a702a054afcc4bb257f41",
    "end-think-then-call|chat-complete-tools":
        "921cf9fa43093eee7be01c228fd67ae9b8ec62a633e17d6df39bde3a787306bf",
    "end-think-then-call|chat-stream":
        "d02700bc707ba7bf347306ce12fc451afd61dbd0c74716bb00dcf9cfdaf3676b",
    "end-think-then-call|chat-stream-tools":
        "c8ac9949ba4cf670d4a989024a74a0c971e71f0b986557c07a20ee528757cb6d",
    "end-think-then-call|v1-chat-complete-tools":
        "ee60315ce31f0ad4b5a4939e6cbc5c91d62492db4a00d1dcce11abb210f16e28",
    "end-think-then-call|v1-chat-stream-tools":
        "a44af7884cf58127a21e47304319357fad2783232abf912fd1ea7637975bedc8",
    "end-think-then-call|chat-complete-json":
        "b71a48d2448afbf7d9b096080eedb5218315199d9ba5eb96e7cc4f37e4ffc483",
    "end-think-then-call|generate-complete":
        "ee2c78a9b5ef743d9b63d77be2c035a6ea551982c1a7f0010133d810d50d286f",
    "end-think-then-call|generate-stream":
        "1130ad38f7ba25159e9377981b06cf0254c0beeba3cb98d20b0e931b3ddbc995",
    "end-think-then-call|v1-completion":
        "7ca3a77218c37a05d98520cf5a21a64f4a4c44931aa2837d3c6e8c0b8a76688c",
    "end-think-then-call|v1-completion-stream":
        "ef16bc96424aae4e32e4056c3832ce9f89fa5c30860922f2a8ca6036d7217322",
    "end-think-then-call|generate-complete-json":
        "c1679d76120ded966f3c52738689d6d34bda510449c520741406d66e0428ec41",
}


@pytest.mark.parametrize("name", list(OFF_DIGESTS), ids=list(OFF_DIGESTS))
def test_thinking_off_answers_as_before_the_split(monkeypatch, name):
    tokens_name, mode_name = name.split("|")
    answer = off_answer(monkeypatch, tokens_name, mode_name)

    assert digest(answer) == OFF_DIGESTS[name], json.dumps(answer, indent=1)


def test_every_thinking_off_scenario_has_a_digest():
    assert set(OFF_DIGESTS) == {f"{t}|{m}" for t in OFF_TOKENS for m in OFF_MODES}


# --- thinking on: /api/chat ---------------------------------------------------------------

def chat_pairs(chunks):
    """The (thinking, content) of each token chunk of a streamed /api/chat answer."""
    return [(c["message"].get("thinking", ""), c["message"]["content"]) for c in chunks if not c["done"]]


def generate_pairs(chunks):
    """The (thinking, response) of each token chunk of a streamed /api/generate answer."""
    return [(c.get("thinking", ""), c["response"]) for c in chunks if not c["done"]]


ANSWER_AFTER_THINKING = ["Let me", " think.", "</think>", "\n\n", "The ", "answer."]


def test_chat_stream_sends_thinking_and_content_apart(monkeypatch):
    chunks = run(monkeypatch, ANSWER_AFTER_THINKING, stream=True, thinking=True, prompt_text=THINK_PROMPT)

    # the whitespace after </think> is eaten, the tag is never sent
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

    # without tools one chunk carries both, as Ollama's does
    chunks = run(monkeypatch, tokens, stream=True, thinking=True, prompt_text=THINK_PROMPT)
    assert chat_pairs(chunks) == [("thinking", "answer")]
    body = run(monkeypatch, tokens, thinking=True, prompt_text=THINK_PROMPT)
    assert (body["message"]["thinking"], body["message"]["content"]) == ("thinking", "answer")
    # with tools the thinking goes out at once and the answer enters the hold for a tool call
    chunks = run(monkeypatch, tokens, stream=True, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)
    assert chat_pairs(chunks) == [("thinking", ""), ("", "answer")]


def test_a_first_token_that_is_the_closing_tag_gives_no_thinking(monkeypatch):
    # The model skipped its thinking: the prompt opened it, the first token closes it
    chunks = run(monkeypatch, ["</think>", "answer"], stream=True, thinking=True, prompt_text=THINK_PROMPT)

    assert chat_pairs(chunks) == [("", "answer")]
    assert all("thinking" not in c["message"] for c in chunks)
    body = run(monkeypatch, ["</think>", "answer"], thinking=True, prompt_text=THINK_PROMPT)
    assert "thinking" not in body["message"] and body["message"]["content"] == "answer"


def test_a_prompt_that_does_not_end_with_the_opening_tag_gives_content_without_a_tag(monkeypatch):
    # Ollama's parser waits for the model to open the thinking: other text first (whitespace aside) makes the
    # whole answer content, kept as it is, later tags included
    tokens = [" plain ", "</think>answer"]

    assert chat_pairs(run(monkeypatch, tokens, stream=True, thinking=True, prompt_text="<|im_start|>assistant\n")) == \
        [("", " plain "), ("", "</think>answer")]


def test_a_partial_tag_at_the_end_of_the_answer_is_dropped_as_ollama_does(monkeypatch):
    # Ollama's done chunk adds no parser text: "</thi" held at the end of the answer is never sent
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

    body = run(monkeypatch, tokens, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)
    assert body["message"]["tool_calls"] == PARIS_CALL
    assert body["message"]["thinking"] == "I should check."
    assert body["message"]["content"] == ""
    assert body["done_reason"] == "stop"

    chunks = run(monkeypatch, tokens, stream=True, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)
    assert chat_pairs(chunks) == [("I should check.", ""), ("", "")]       # the thinking, then the call chunk
    assert chunks[1]["message"]["tool_calls"] == PARIS_CALL
    assert chunks[-1]["done_reason"] == "stop"


def test_a_call_drafted_in_the_thinking_is_no_call(monkeypatch):
    tokens = [f"maybe {JSON_CALL} no", "</think>", "It is sunny."]

    body = run(monkeypatch, tokens, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)

    assert "tool_calls" not in body["message"]
    assert body["message"]["content"] == "It is sunny."
    assert JSON_CALL in body["message"]["thinking"]


@pytest.mark.parametrize("filler_tokens", [0, 150], ids=["short", "over-100-tokens"])
@pytest.mark.parametrize("before", [["hmm", "</think>", "<tool_call>"], ["hmm", "</think><tool_call>"],
                                    ["hmm</think><tool_call>"]],
                         ids=["own-tokens", "tag-after-closing-tag", "one-token"])
def test_an_unparsable_tool_call_after_the_thinking_is_streamed_as_text(monkeypatch, before, filler_tokens):
    # Without thinking: test_tool_calls.py, test_stream_with_unparsable_tool_call_block_is_sent_as_text
    rest = ["\n<function=get_weather>\nPlease wait.\n"] + ["word "] * filler_tokens + ["</function>\n</tool_call>"]

    chunks = run(monkeypatch, before + rest, stream=True, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)

    # the thinking first, then the block, one chunk for each token
    assert chat_pairs(chunks) == [("hmm", ""), ("", "<tool_call>")] + [("", token) for token in rest]
    assert all("tool_calls" not in c["message"] for c in chunks)
    assert chunks[-1]["done"] is True and chunks[-1]["done_reason"] == "stop"


def test_the_format_is_read_from_the_answer_not_from_the_thinking(monkeypatch):
    tokens = ['maybe {"x": 1} fits', "</think>", '{"a": 1}']

    body = run(monkeypatch, tokens, format_spec="json", thinking=True, prompt_text=THINK_PROMPT)

    assert body["message"]["content"] == '{"a": 1}'
    assert body["message"]["thinking"] == 'maybe {"x": 1} fits'


# --- thinking on: /api/generate -----------------------------------------------------------

def test_generate_stream_sends_thinking_and_response_apart(monkeypatch):
    chunks = run(monkeypatch, ANSWER_AFTER_THINKING, kind="generate", stream=True, thinking=True,
                 prompt_text=THINK_PROMPT)

    # a chunk goes out for every token, also for the ones the parser holds back (Ollama's generate does)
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


# --- /v1/chat/completions: reasoning --------------------------------------------------------

def deltas(chunks):
    return [c["choices"][0]["delta"] for c in chunks if c["choices"]]


def test_v1_chat_stream_sends_the_thinking_as_reasoning(monkeypatch):
    chunks = run(monkeypatch, ["Let me", " think.", "</think>", "Answer"], openai=True, stream=True, thinking=True,
                 prompt_text=THINK_PROMPT)

    got = deltas(chunks)
    assert got[0] == {"content": "", "role": "assistant", "reasoning": "Let me"}
    assert got[1] == {"content": "", "role": "assistant", "reasoning": " think."}
    assert got[2] == {"content": "Answer", "role": "assistant"}
    assert got[3]["content"] == "" and "reasoning" not in got[3]       # the final chunk
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_v1_chat_stream_splits_a_chunk_with_thinking_and_content_in_two(monkeypatch):
    chunks = run(monkeypatch, ["abc</think>def"], openai=True, stream=True, thinking=True, prompt_text=THINK_PROMPT)

    got = [c["choices"][0] for c in chunks if c["choices"]]
    # reasoning first, with the role; then the content, with no reasoning and no role
    assert got[0]["delta"] == {"role": "assistant", "reasoning": "abc"}
    assert got[1]["delta"] == {"content": "def"}
    assert got[0]["finish_reason"] is None


def test_v1_chat_stream_splits_the_tool_call_chunk_from_its_reasoning(monkeypatch):
    ollama_line = json.dumps({
        "model": "m", "message": {"role": "assistant", "content": "", "thinking": "hmm", "tool_calls": [
            {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]}, "done": False})
    fu = _load_format_utils(monkeypatch, "_test_thinking_output_format_utils")

    chunks = [json.loads(c[len("data: "):]) for c in
              fu.ollama_chat_stream_to_openai_chat_completions_chunks([ollama_line], "id", 1)]

    assert len(chunks) == 2
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "reasoning": "hmm"}
    second = chunks[1]["choices"][0]["delta"]
    assert "reasoning" not in second and "role" not in second
    assert second["tool_calls"][0]["function"]["name"] == "get_weather"


def test_v1_chat_stream_puts_the_finish_reason_on_the_last_of_the_split_chunks(monkeypatch):
    ollama_line = json.dumps({
        "model": "m", "message": {"role": "assistant", "content": "x", "thinking": "hmm"}, "done": True,
        "done_reason": "stop"})
    fu = _load_format_utils(monkeypatch, "_test_thinking_output_format_utils")

    chunks = [c for c in fu.ollama_chat_stream_to_openai_chat_completions_chunks([ollama_line], "id", 1)]
    payloads = [json.loads(c[len("data: "):]) for c in chunks if "[DONE]" not in c]

    assert [p["choices"][0]["finish_reason"] for p in payloads if p["choices"]] == [None, "stop"]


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


def test_v1_completions_drop_the_thinking(monkeypatch):
    body = run(monkeypatch, ANSWER_AFTER_THINKING, kind="generate", openai=True, thinking=True,
               prompt_text=THINK_PROMPT)
    chunks = run(monkeypatch, ANSWER_AFTER_THINKING, kind="generate", openai=True, stream=True, thinking=True,
                 prompt_text=THINK_PROMPT)

    assert body["choices"][0]["text"] == "The answer."
    assert "".join(c["choices"][0]["text"] for c in chunks if c["choices"]) == "The answer."
    assert "Let me" not in json.dumps(body) and "Let me" not in json.dumps(chunks)
    assert "reasoning" not in json.dumps(chunks) and "thinking" not in json.dumps(chunks)


# --- the template gets the thinking of an assistant message ---------------------------------

class FakeTokenizer:
    """Records the messages the chat template gets; the answer is a fixed prompt."""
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
    assert messages == before          # the caller's dicts are not changed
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
    assert got[1]["reasoning_content"] == "theirs"           # a client's reasoning_content wins
    assert got[2] is messages[2] and got[3] is messages[3]


def test_prepare_prompt_maps_after_the_system_message_is_added(monkeypatch):
    messages = [{"role": "assistant", "content": "a", "thinking": "t"}]

    got = prepared_messages(monkeypatch, messages, system="be brief")

    assert got[0] == {"role": "system", "content": "be brief"}
    assert got[1]["reasoning_content"] == "t"


# /v1 input: an assistant message's "reasoning" becomes its "thinking" (Ollama openai/openai.go,
# FromChatRequest: Thinking: msg.Reasoning); a "thinking" key sent to /v1 is not used.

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


# Issue #103: with the cut done on text.lower(), each U+0130 in the thinking shifted the start of the
# answer one character to the right, and the non-stream answer lost its call. The parser cuts the
# text itself, so stream and non-stream find the same call.

@pytest.mark.parametrize("call", [JSON_CALL, XML_CALL], ids=["json", "xml"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("layout", ["one-token", "tag-with-thinking", "own-tokens"])
def test_a_thinking_with_dotted_capital_i_keeps_the_tool_call(monkeypatch, call, stream, layout):
    thinking = "Kullanıcı İstanbul İİ hava"
    tokens = {"one-token": [thinking + "</think>" + call],
              "tag-with-thinking": [thinking + "</think>", call],
              "own-tokens": [thinking, "</think>", call]}[layout]

    out = run(monkeypatch, tokens, stream=stream, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)

    message = out if not stream else None
    if stream:
        calls = [tc for c in out for tc in (c["message"].get("tool_calls") or [])]
        assert calls == PARIS_CALL
        assert "".join(c["message"].get("thinking", "") for c in out) == thinking
        assert out[-1]["done_reason"] == "stop"
    else:
        assert message["message"]["tool_calls"] == PARIS_CALL
        assert message["message"]["thinking"] == thinking
        assert message["done_reason"] == "stop"


# A request with images skips the tokenizer, and the rendered prompt
# text (prepare_prompt's third value) is both the prompt and the text the opening-tag feed reads.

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
    assert sent == [(THINK_PROMPT, ["aW1n"])]          # the rendered text is the prompt
    assert thinking == "The user asks."
    assert content == "Sunny."


# Thinking on and tools on, but the prompt does not end with "<think>" and
# the model writes no tag. As Ollama's parser: no thinking, the whole text is the answer, and a
# call in it is a call (thinking/parser.go, LookingForOpening -> ThinkingDone).

@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_thinking_on_without_any_tag_gives_the_answer_and_its_call(monkeypatch, stream):
    out = run(monkeypatch, [JSON_CALL], stream=stream, tools=WEATHER_TOOLS, thinking=True, prompt_text="prompt")
    chunks = out if stream else [out]
    assert [tc for c in chunks for tc in (c["message"].get("tool_calls") or [])] == PARIS_CALL
    assert all("thinking" not in c["message"] for c in chunks)
    assert chunks[-1]["done_reason"] == "stop"


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_thinking_on_without_any_tag_and_without_a_call_gives_the_text_as_content(monkeypatch, stream):
    out = run(monkeypatch, ["It is", " sunny."], stream=stream, tools=WEATHER_TOOLS, thinking=True, prompt_text="prompt")
    chunks = out if stream else [out]
    assert "".join(c["message"]["content"] for c in chunks) == "It is sunny."
    assert all("thinking" not in c["message"] for c in chunks)
    assert "tool_calls" not in chunks[-1]["message"]
