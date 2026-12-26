import hashlib
import json
import sys

import pytest

from test_tool_calls import (
    JSON_CALL, PARIS_CALL, THINK_PROMPT, WEATHER_TOOLS, XML_CALL, _load_format_utils, _server_utils, route_answer,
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
        "95b9d0df2c7bfc7facf2d2cbe3c10c37814a0670c3dac01828065e76890c2deb",
    "plain|chat-complete-tools":
        "95b9d0df2c7bfc7facf2d2cbe3c10c37814a0670c3dac01828065e76890c2deb",
    "plain|chat-stream":
        "d6ad795b4f190cb4c1a53bc0deb858559d8b8380e15701ad20f5ec9e413dcbd6",
    "plain|chat-stream-tools":
        "d6ad795b4f190cb4c1a53bc0deb858559d8b8380e15701ad20f5ec9e413dcbd6",
    "plain|v1-chat-complete-tools":
        "b10f35bd9a19b40609ae001ffebb03c88b7dd7e0630367a885e8c9e7a7aa9dc2",
    "plain|v1-chat-stream-tools":
        "648ba8cc233463a06b0a6752fed7e09eae85715b95fb1ddf47d0852d62b283d6",
    "plain|chat-complete-json":
        "95b9d0df2c7bfc7facf2d2cbe3c10c37814a0670c3dac01828065e76890c2deb",
    "plain|generate-complete":
        "c2b9f303cb67e4024cb06a3d1222087b0d506aeda5b1976da9520b149065539f",
    "plain|generate-stream":
        "a28bfc5e7e1336ff089e17890ade5b797ccac88fd23be994c12536e708db4e5b",
    "plain|v1-completion":
        "4d7df5c53af009e788ba04596116fa3c14235788323d4adf819a78727d4cc91d",
    "plain|v1-completion-stream":
        "cb1c8e0f9c38f38682f3fdf12515e365f06af00104051730d1092cf7fca108a0",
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
        "74f70c74886466b9394d9af287404f1a5e3ec420572d378ee20499d4277295a0",
    "tags-as-text|v1-chat-stream-tools":
        "afa1b5e51295b497f0888626298d09bf7f16ab47312af527b47798ad7037d2a3",
    "tags-as-text|chat-complete-json":
        "7cc7dd01936d6ab73e3e742e656cc153d3813a54298f5004da1f269a0c7c2523",
    "tags-as-text|generate-complete":
        "cb4e10a45df8e824fa19b1ae385597a0cb20029c9d27eeab6ab588897b83fa5a",
    "tags-as-text|generate-stream":
        "fb9773cb57d1ce05a731ad14230c7ef79eea215069c92c084cee9ddb2e4ac6d4",
    "tags-as-text|v1-completion":
        "28b3494973a2bca3e796291fbb4cd067d8927dc4d06ef1bb7fe685ed667facb5",
    "tags-as-text|v1-completion-stream":
        "763efef416e7b561e4a2284837032800b8de71c342479fccd1c806a6c7208693",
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
        "6c3ef301ddd00cf365378100f135cec07637cffe0dd3576d4403be32d7a08db4",
    "lone-end-think|v1-chat-stream-tools":
        "917d4af1ef07b464491aaf06cf3f5ea6ea2172f19f8f53f9a7db686c583c8e2f",
    "lone-end-think|chat-complete-json":
        "e717ee00165587df474eb24b39d4bf8588e07f1b64329683830523a6df807011",
    "lone-end-think|generate-complete":
        "98f2dc7af2e9268efd9b64efd20f390e6098c42b448f20879a8a183665d352d7",
    "lone-end-think|generate-stream":
        "8dcdf17de548b9e3d20694e640953b5623ebf2061bf6794faf8291ec83340a9f",
    "lone-end-think|v1-completion":
        "431720566f6e3f4e39ed6e634af8da5af0196811a9f8a2bc1e57f88c1584493e",
    "lone-end-think|v1-completion-stream":
        "0a51cb30465df0bc6814e3b06550325f07c9e308a2ac4ac04daf495d5fe3f9f4",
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
        "00368e365c61f0c5b6b1e103e3aa88c71a74f5bc2fc7bc61faa6b33d5c4eb746",
    "end-think-first|v1-chat-stream-tools":
        "6fdbe06d52a9393f196167581a87ddfd20fdaf69232643003270bbfe4224e5a9",
    "end-think-first|chat-complete-json":
        "ff64e4cf56771372b3cd3c50bd2f9cdebe1e6c960b3ba6241bdcdf3b2444cdd5",
    "end-think-first|generate-complete":
        "7b304369fe058564b4619431339e35319ecf5435113aac0ed3e818e6f54e79d4",
    "end-think-first|generate-stream":
        "ccf54ed560774e0eb36373c3b12a9fe6214c4c21c74ca0ac0ea39d461bfac3a5",
    "end-think-first|v1-completion":
        "7de75ca9446c24132c280687e5bfad444c0d73e0dcfe9843665037844312cb28",
    "end-think-first|v1-completion-stream":
        "ab53e0a352a8475646245dad8938d632684bd13d8b85913ed836dcaf30851909",
    "end-think-first|generate-complete-json":
        "7b304369fe058564b4619431339e35319ecf5435113aac0ed3e818e6f54e79d4",
    "json-call|chat-complete":
        "db7e94f1f183c97904a819499d891286f78e57e874739407a5951cac1eae5a42",
    "json-call|chat-complete-tools":
        "1936403fc65ed0eb5137fd33e9821393222c65f762873f38d4fe3adcdb17f1d0",
    "json-call|chat-stream":
        "eb4fc51e46ac02e183ff034bdb5a9728b14e5bfb04f6d7f2ea095716af510f16",
    "json-call|chat-stream-tools":
        "11cda485de1b7e96a589830672c5d417b26781a2c6859f22c055bd3fd7ebc270",
    "json-call|v1-chat-complete-tools":
        "ddf3864082471de6bcb56856fe475dded4ddeb49501e7d0fa486c57913c82543",
    "json-call|v1-chat-stream-tools":
        "3bbe911ae7c78898b3006f873d0161b83edad170093140a8b5558980019e21d4",
    "json-call|chat-complete-json":
        "f5338368216449fac7535f5a47725b7926fef3b3265f18e3e2f1e3c84f7f4097",
    "json-call|generate-complete":
        "61b3d169c412cee6c22d5630228cd83fb1981935cdc3484c697a8bbd5b02a659",
    "json-call|generate-stream":
        "f85e4fe9280250f9ed45ea1aa7f1c82254dfdbdefdbd814878336fed0f8976e7",
    "json-call|v1-completion":
        "243bac4c9d56673a0d5b859e5a8ed4269d14055e26fff2f49181626f0071b6df",
    "json-call|v1-completion-stream":
        "358012a31fd51e477fda51326e9ce519131c0a82007c27682ca5a44e47ae2517",
    "json-call|generate-complete-json":
        "04912734fd93113f044bb2b41aabfd082e0439ce8ec125733927875cede2516b",
    "xml-call|chat-complete":
        "2ef2dd6689661101292a65fc34c6c828982df34f8c5bb27b8a10fd194db6fa95",
    "xml-call|chat-complete-tools":
        "416608f47d48d11626e95fa80be9c1575757ea52c385a524bb25c628f9fb9959",
    "xml-call|chat-stream":
        "787983156a20031b205c3627b3673fcdfbc22ba77ad0248ed94176d85bdb5a24",
    "xml-call|chat-stream-tools":
        "11cda485de1b7e96a589830672c5d417b26781a2c6859f22c055bd3fd7ebc270",
    "xml-call|v1-chat-complete-tools":
        "04c53daa483fdb0beacc007a4beb702759756ad74a1b8d074d23061086cb84ab",
    "xml-call|v1-chat-stream-tools":
        "3bbe911ae7c78898b3006f873d0161b83edad170093140a8b5558980019e21d4",
    "xml-call|chat-complete-json":
        "2ef2dd6689661101292a65fc34c6c828982df34f8c5bb27b8a10fd194db6fa95",
    "xml-call|generate-complete":
        "fe32cbe0bbf3c38c182ac19207821d0b4c6de3999ea659f20a354b4850b22288",
    "xml-call|generate-stream":
        "f480beba34afb3455651d322280d146434caef5d6ed3fdc91e6b7b9750e3ed99",
    "xml-call|v1-completion":
        "f94261e1f8d5bebcfa83add2e548ea87a4bc85fbbaa84569741a237a1876257b",
    "xml-call|v1-completion-stream":
        "df03661047e1ee02e820fad68f86fee5aaf1c49f074b8466eafb400a8506c40e",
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
        "59c4d983ae1aac992e73f16b5f516bbe65d0ac8d788b314e4190e964753fe5c0",
    "long|v1-chat-stream-tools":
        "5f7fa696cf86acb1587a0aa4fb1f44ea9cf103103a7f0ec43299370db9c52745",
    "long|chat-complete-json":
        "0daf5cfdd642e0786a6c90dee92aa45b1ce96dce73f081447188540887775ca9",
    "long|generate-complete":
        "5593515e2cd0105d0281c20768d9e0ff71bfdc655f3dc3eab89f3445364422d4",
    "long|generate-stream":
        "0d190a0e3262d4d091b3e81da08ca02e6b249a5195a493dfaca82cf5cc774bbd",
    "long|v1-completion":
        "42954795cb6bd5f90870d9b0f284c0e8ea279d335faee562f7acce675cfca31d",
    "long|v1-completion-stream":
        "dee8582920cee04afbeabc6b8436cf7022998b6d29660c189b557ec69022194f",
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
        "3f94e39f8624824c9da7c741b36a482bc2e1df315a07c0527b63d9f99b3e61dc",
    "json-answer|v1-chat-stream-tools":
        "fc2b71a6b1aaf1907d761bb502d2a5a04922e524dce685d8ce513b379df19bd5",
    "json-answer|chat-complete-json":
        "94295af9c13106227ef876fa10ebd94390e8f83ae91c40a4a778656f1e95cfc3",
    "json-answer|generate-complete":
        "11f991c13852d847110277dd7acc0d150eecbde48abfea90da16ec0c210056c9",
    "json-answer|generate-stream":
        "df413b2385d3bbb85373b979c8e6419d24d3409d6a731d4673463cbc2f339556",
    "json-answer|v1-completion":
        "7dd6b30eeb9b11cbf181fd04d2fa3831c5acf6e0be32aef8a52666f027f0e824",
    "json-answer|v1-completion-stream":
        "dc72b8a4ed7ea8aa1e2e8324501689c22d4d68d65b83b47bcbb44ad702fc0851",
    "json-answer|generate-complete-json":
        "11f991c13852d847110277dd7acc0d150eecbde48abfea90da16ec0c210056c9",
    "end-think-then-call|chat-complete":
        "4eabc23190b2abe07bd90787047e2b67db834fd2140a702a054afcc4bb257f41",
    "end-think-then-call|chat-complete-tools":
        "b4fe52bcc8b4c66a98273ea81674f7c7239a3db558acc2bb0d8e3d164f11fc8d",
    "end-think-then-call|chat-stream":
        "d02700bc707ba7bf347306ce12fc451afd61dbd0c74716bb00dcf9cfdaf3676b",
    "end-think-then-call|chat-stream-tools":
        "1dddd941b9684ea8ae4938eda964144dd63375261036ac9c7e959f41bd4b446e",
    "end-think-then-call|v1-chat-complete-tools":
        "62a5b2a462b1bd09f5d34a5764a29cf4d2670f2397010e37670cd216067339ac",
    "end-think-then-call|v1-chat-stream-tools":
        "befd7ddefc44d2eb594e7eafc354ad9182e1ac0908f8b5d0da843155dd5024f3",
    "end-think-then-call|chat-complete-json":
        "b71a48d2448afbf7d9b096080eedb5218315199d9ba5eb96e7cc4f37e4ffc483",
    "end-think-then-call|generate-complete":
        "ee2c78a9b5ef743d9b63d77be2c035a6ea551982c1a7f0010133d810d50d286f",
    "end-think-then-call|generate-stream":
        "1130ad38f7ba25159e9377981b06cf0254c0beeba3cb98d20b0e931b3ddbc995",
    "end-think-then-call|v1-completion":
        "a9719312bdcaa272f275e1f22e17603b8fe549152d73a58b10f17ee1934489a0",
    "end-think-then-call|v1-completion-stream":
        "8222203ade1abb08fe01ed9ce6d319a73f4780f0b13db792c5525bc3c0f0cd62",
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
    # With tools, the thinking is sent at once, but the answer is held back for a possible tool call
    chunks = run(monkeypatch, tokens, stream=True, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)
    assert chat_pairs(chunks) == [("thinking", ""), ("", "answer")]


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


@pytest.mark.parametrize("filler_tokens", [0, 150], ids=["short", "over-100-tokens"])
@pytest.mark.parametrize("before", [["hmm", "</think>", "<tool_call>"], ["hmm", "</think><tool_call>"],
                                    ["hmm</think><tool_call>"]],
                         ids=["own-tokens", "tag-after-closing-tag", "one-token"])
def test_an_unparsable_tool_call_after_the_thinking_is_streamed_as_text(monkeypatch, before, filler_tokens):
    rest = ["\n<function=get_weather>\nPlease wait.\n"] + ["word "] * filler_tokens + ["</function>\n</tool_call>"]

    chunks = run(monkeypatch, before + rest, stream=True, tools=WEATHER_TOOLS, thinking=True, prompt_text=THINK_PROMPT)

    assert chat_pairs(chunks) == [("hmm", ""), ("", "<tool_call>")] + [("", token) for token in rest]
    assert all("tool_calls" not in c["message"] for c in chunks)
    assert chunks[-1]["done"] is True and chunks[-1]["done_reason"] == "stop"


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
