"""Which values of ``format`` and of ``response_format`` an .rkllm model accepts."""
import json

import pytest

from test_chat_message_content import CHAT, GENERATE, USER, V1, ask  # noqa: F401
from test_empty_prompt import LOADED, UNLOADED
from test_gguf_proxy_busy import manager, server  # noqa: F401

TEXT = {"type": "string"}
REF = {"$ref": "#/$defs/A"}


def _object(field, **keys):
    return {"type": "object", "properties": {"a": field}, **keys}


ACCEPTED = [
    {}, {"title": "x"}, {"type": "array", "items": TEXT}, _object(True), _object({"type": None}), _object({"const": None}),
    # pydantic v2
    _object({"anyOf": [REF, {"type": "null"}], "default": None}, **{"$defs": {"A": {"enum": ["a", 1, None]}}}),
    _object({"type": "array", "prefixItems": [{"type": "integer", "exclusiveMinimum": 0}, True], "minItems": 2, "maxItems": 2}),
    # pydantic v1
    _object({"allOf": [{"$ref": "#/definitions/A"}], "description": "x"}, definitions={"A": {"enum": ["a"], "type": "string"}}),
    _object({"type": "array", "items": [{"type": "integer", "minimum": 0}, {"type": "number", "maximum": 1.5}]}),
    # zod
    _object({"type": ["string", "null"], "minLength": 1, "maxLength": 9007199254740991, "pattern": "^a", "format": "email"},
            additionalProperties=False, **{"$schema": "http://json-schema.org/draft-07/schema#"}),
    {"type": "object", "additionalProperties": {"oneOf": [TEXT, {"$ref": "#/properties/a"}]}},
    # OpenAPI 3.0
    _object({"type": "integer", "format": "int64", "nullable": True, "minimum": 0, "exclusiveMinimum": True}),
    *[_object(TEXT, required=value) for value in (["a"], 5, [5], None, "a")], _object({"maxLength": 5.0}),
]
WRONG_TYPE = "Input should be 'object', 'array', 'string', 'integer', 'number', 'boolean', 'null', '' or None"
NO_SCHEMA = "Input should be a valid dictionary or instance of Schema"
NO_LIST = "Input should be a valid list"
EMPTY = "List should have at least 1 item after validation, not 0"
NO_NUMBER = "Input should be a valid number"
NO_TEXT = "Input should be a valid string"
NEGATIVE = "Input should be greater than or equal to 0"
REFUSED = [
    ("#/$ref", "String should match pattern '^#/'", {"$ref": "#"}), ("#/$ref", NO_TEXT, {"$ref": 5}),
    ("#/properties/a/type", WRONG_TYPE, _object({"type": "String"})), ("#/type/1", WRONG_TYPE, {"type": ["null", 5, "x"]}),
    ("#/type", EMPTY, {"type": []}),
    ("#/enum", EMPTY, {"enum": []}), ("#/enum", NO_LIST, {"enum": "a"}),
    ("#/properties", "Input should be a valid dictionary", {"properties": []}),
    *[("#/properties/a", NO_SCHEMA, _object(value)) for value in (False, None, 1, [])],
    ("#/properties/\ufffd\ufffd\ufffd/type", WRONG_TYPE, {"properties": {"\ud800": {"type": "x"}}}),
    *[("#/additionalProperties", NO_SCHEMA, {"additionalProperties": value}) for value in (0, 1, None)],
    *[(f"#/{key}/type", WRONG_TYPE, {key: {"type": "x"}}) for key in ("additionalProperties", "items", "prefixItems")],
    *[(f"#/{key}/1", NO_SCHEMA, {key: [True, False]}) for key in ("items", "prefixItems", "anyOf", "oneOf", "allOf")],
    *[(f"#/{key}/A/type", WRONG_TYPE, {key: {"A": {"type": "x"}}}) for key in ("$defs", "definitions")],
    ("#/anyOf", EMPTY, {"anyOf": []}),
    *[(f"#/{key}", NEGATIVE, {key: -1}) for key in ("minItems", "maxItems", "minLength", "maxLength")],
    ("#/maxLength", "Input should be a multiple of 1", {"maxLength": 5.5}),
    *[(f"#/{key}", NO_NUMBER, {key: value}) for key in ("maxLength", "minimum", "maximum") for value in (True, "5", None)],
    ("#/pattern", NO_TEXT, {"pattern": 5}), ("#/format", NO_TEXT, {"format": None}),
]


def test_check_schema(server):
    pytest.importorskip("pydantic")
    for schema in ACCEPTED:
        server.check_schema(schema)
    for path, text, schema in REFUSED:
        with pytest.raises(ValueError) as error:
            server.check_schema(schema)
        assert str(error.value) == f"JSON schema error at {path}: {text}", schema
    for key in ("type", "items", "anyOf"):
        with pytest.raises(ValueError) as error:
            server.check_schema({key: [5, 5]})
        assert error.value.__cause__.error_count() == 1, "each further error costs memory for its path"

    deep = {}
    for _ in range(900):
        deep = _object(deep)
    with pytest.raises(ValueError):
        server.check_schema(deep)


def _request(path, value, **fields):
    if path == V1:
        return {"messages": [dict(USER)], "response_format": {"type": "json_schema", "json_schema": {"schema": value}}, **fields}
    return {**({"prompt": "U"} if path == GENERATE else {"messages": [dict(USER)]}), "format": value, **fields}


def _assert_errors(ask, wrong):
    for path in (CHAT, GENERATE, V1):
        for status, message, value in wrong:
            for stream in (False, True):
                error = message if path != V1 else {
                    "message": message, "type": "api_error" if status == 500 else "invalid_request_error",
                    "param": "response_format", "code": None}
                answer = ask(path, _request(path, value, stream=stream))
                assert (answer[0], json.loads(answer[1])) == (status, {"error": error}), (path, value)
    assert ask.manager.events == []


def test_a_wrong_format_value_is_an_error_before_the_load(ask):
    _assert_errors(ask, [
        (500, f'invalid format: {text}; expected "json" or a valid JSON Schema object', value) for text, value in (
            (r'"\"JSON\""', "JSON"), (r'"\" json\""', " json"), ('"5"', 5), ('"0"', 0), ('"false"', False), ('"[]"', []),
            (r'"[1,\"é\"]"', [1, "é"]))])


def test_a_refused_schema_is_an_error_before_the_load(ask):
    pytest.importorskip("pydantic")
    _assert_errors(ask, [(400, f"JSON schema error at #/properties/a: {NO_SCHEMA}", _object(False)),
                         (400, f"JSON schema error at #/type: {WRONG_TYPE}", {"type": "json"})])


def test_a_request_without_text_does_not_read_format(ask):
    for path, empty in ((CHAT, {"messages": []}), (GENERATE, {"prompt": ""})):
        for keep_alive, events in (({}, LOADED), ({"keep_alive": 0}, UNLOADED)):
            ask.manager.events.clear()
            assert ask(path, _request(path, 5, **empty, **keep_alive))[0] == 200
            assert ask.manager.events == events


def _instruction(ask, path, value):
    """The text that ``format`` adds behind the text of the user."""
    prompt = ask.prompt(path, _request(path, value))[0]
    assert prompt.startswith("<user>U")
    return prompt.removeprefix("<user>U")


def test_the_prompt_has_the_complete_schema(ask):
    sentence = "\n\nRespond only with JSON that fits this JSON schema, without any other text:\n"
    texts = [
        '{"type":"array","items":{"type":"string"}}',
        '{"properties":{"a":{"type":"string"}}}',
        '{"anyOf":[{"type":"object"}]}',
        r'{"enum":["\ud800"]}',
        '{"type":"object","properties":{"color":{"type":"string","enum":["červená","blue"],"description":"The color"},'
        '"p":{"type":"object","properties":{"x":{"type":"integer"}}}},"required":["color"]}',
    ]
    for path in (CHAT, GENERATE, V1):
        for text in texts:
            assert _instruction(ask, path, json.loads(text)) == sentence + text, path
        for schema in filter(None, ACCEPTED):
            instruction = _instruction(ask, path, schema)
            assert instruction.startswith(sentence) and json.loads(instruction.removeprefix(sentence)) == schema, path
        for value in ({}, "", None):
            assert _instruction(ask, path, value) == "", (path, value)


def test_the_text_for_json(ask):
    text = ("\n\nYou must respond with valid JSON. Return ONLY the JSON with no explanation or text before or after it.\n"
            "Format your entire response as a JSON object containing all the relevant information from your answer.\n"
            "Ensure the JSON is properly formatted and valid.")
    assert [_instruction(ask, path, "json") for path in (CHAT, GENERATE)] == [text, text]
    prompt = ask.prompt(V1, {"messages": [dict(USER)], "response_format": {"type": "json_object"}})[0]
    assert prompt == "<user>U" + text


def test_an_accepted_schema_gives_the_answer_of_its_valid_part(ask):
    ask.manager.tokens = ['Sure: {"a": ', "1}"]
    valid = [(_object({}), [_object(True), *[_object({}, required=value) for value in (5, [5, None], None, 0, False, "ab", {"b": 1})]]),
             (_object({}, required=["a"]), [_object(True, required=["a", 5])]),
             (None, [""])]

    def result(path, value):
        status, stream = ask(path, _request(path, value, stream=True))
        assert status == 200
        body = json.loads(ask(path, _request(path, value, stream=False))[1])
        body = body["choices"][0] if path == V1 else body
        return body["response"] if path == GENERATE else body["message"]["content"], stream.count("Sure: ")

    for path in (CHAT, GENERATE, V1):
        for reference, schemas in valid:
            expected = result(path, reference)
            assert expected == ('Sure: {"a": 1}' if reference is None else '{"a": 1}', 1)
            for schema in schemas:
                assert result(path, schema) == expected, (path, schema)
