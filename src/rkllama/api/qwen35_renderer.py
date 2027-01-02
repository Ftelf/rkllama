"""The prompt of Qwen3.5 (Ollama v0.40.26, model/renderers/qwen35.go, the variant qwen35RendererDefault)."""
import json
from decimal import Decimal

from .chat_types import TOO_DEEP, ChatTypeError, read_assistant_message, read_tools
from .format_utils import GO_SPACE

TOOLS_START = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
TOOLS_END = """
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""
# Go's json.Marshal escapes these characters, and json.dumps does not. In JSON, they are only inside strings
_GO_ESCAPES = str.maketrans({char: f"\\u{ord(char):04x}" for char in "&<>\u2028\u2029"})


def _json(value, separators=(", ", ": ")):
    """Raises ValueError for NaN and for a number that is too large for a float64."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=separators, allow_nan=False)
    return text.translate(_GO_ESCAPES)


def _object(fields):
    """The JSON object of (key, JSON text) pairs, in their order."""
    return "{" + ", ".join(f"{_json(key)}: {text}" for key, text in fields) + "}"


def _float64(literal):
    number = float(literal)
    return int(Decimal(repr(number))) if number.is_integer() and abs(number) < 1e21 else number


def _any(value):
    """The JSON of a field with the Go type any. Go reads each number in it as a float64, so 2.0 becomes 2."""
    return _json(json.loads(json.dumps(value), parse_int=_float64, parse_float=_float64))


def _schema(schema, always=()):
    """The JSON of a ToolFunctionParameters or a ToolProperty: the fields of the type in their order, without
    the empty ones that are not in ``always``, and then the unknown keys."""
    fields = []
    for name, field in type(schema).model_fields.items():
        value = getattr(schema, name)
        if name not in always and (value is None or value in ("", []) and name not in ("defs", "items")):
            continue
        if name == "properties" and value is not None:
            text = _object((key, _schema(child)) for key, child in value.items())
        elif name == "anyOf":
            text = "[" + ", ".join(map(_schema, value)) + "]"
        elif name in ("defs", "items", "enum"):
            text = _any(value)
        elif name == "type" and isinstance(value, list) and len(value) == 1:
            text = _json(value[0])
        else:
            text = _json(value)
        fields.append((field.alias or name, text))
    return _object(fields + [(key, _json(value)) for key, value in sorted(schema.model_extra.items())])


def _tool(tool):
    function = [("name", _json(tool.function.name))]
    if tool.function.description:
        function.append(("description", _json(tool.function.description)))
    function.append(("parameters", _schema(tool.function.parameters, always=("type", "properties"))))
    return _object([("type", _json(tool.type)), *([("items", _any(tool.items))] if tool.items is not None else []),
                    ("function", _object(function))])


def _tools_text(tools):
    return TOOLS_START + "".join("\n" + _tool(tool) for tool in tools) + TOOLS_END


def _reasoning(content, thinking, with_block):
    """(reasoning, content) of an assistant message (splitQwen35ReasoningContent)."""
    if with_block and thinking:
        return thinking.strip(GO_SPACE), content
    before, close, after = content.partition("</think>")
    if not close:
        return "", content
    return before.rpartition("<think>")[2].strip(GO_SPACE), after.lstrip("\n")


def _call(function):
    """Python reads the numbers, so 1.50 becomes 1.5, 1e3 becomes 1000.0 and 0.00001 becomes 1e-05. Ollama
    keeps the form of the client (internal/toolargs/source.go, RenderValues)."""
    parameters = "".join(
        f"<parameter={name}>\n{value if isinstance(value, str) else _json(value, (',', ':'))}\n</parameter>\n"
        for name, value in function.arguments.items())
    return f"<tool_call>\n<function={function.name}>\n{parameters}</function>\n</tool_call>"


def _calls_text(calls):
    return "\n".join(_call(call.function) for call in calls)


def _written(write, value, field, param):
    try:
        return write(value)
    except RecursionError as e:
        raise ChatTypeError(f"{field}: {TOO_DEEP}", param) from e
    except ValueError as e:
        raise ChatTypeError(f"{field}: a number is NaN or too large", param) from e


def render(messages, tools, thinking):
    """The ``content`` of each message is a text, with the marks of its images. A last assistant message stays
    open, so the model continues it. A message with an unknown role is left out. Raises ChatTypeError."""
    roles = [message["role"].lower() for message in messages]
    contents = [(message.get("content") or "").strip(GO_SPACE) for message in messages]
    last = len(messages) - 1
    parts = []

    system = contents[0] if roles[:1] == ["system"] else None
    tools = read_tools(tools)
    if tools:
        text = _written(_tools_text, tools, "tools", "tools") + (f"\n\n{system}" if system else "")
        parts.append(f"<|im_start|>system\n{text}<|im_end|>\n")
    elif system is not None:
        parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")

    questions = [i for i, (role, content) in enumerate(zip(roles, contents)) if role == "user"
                 and not (content.startswith("<tool_response>") and content.endswith("</tool_response>"))]
    last_question = questions[-1] if questions else last

    for i, (role, content) in enumerate(zip(roles, contents)):
        if role == "user" or (role == "system" and i):
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        elif role == "assistant":
            message = read_assistant_message(messages[i])
            with_block = thinking and i > last_question
            reasoning, content = _reasoning(content, message.thinking, with_block)
            block = f"<think>\n{reasoning}\n</think>\n\n" if with_block else ""
            gap = "\n\n" if message.tool_calls and content.strip(GO_SPACE) else ""
            calls = _written(_calls_text, message.tool_calls, "tool_calls", "messages")
            parts.append(f"<|im_start|>assistant\n{block}{content}{gap}{calls}" + ("<|im_end|>\n" if i < last else ""))
        elif role == "tool":
            start = "<|im_start|>user" if i == 0 or roles[i - 1] != "tool" else ""
            end = "<|im_end|>\n" if i == last or roles[i + 1] != "tool" else ""
            parts.append(f"{start}\n<tool_response>\n{content}\n</tool_response>{end}")

    if messages and roles[-1] != "assistant":
        parts.append("<|im_start|>assistant\n<think>\n" + ("" if thinking else "\n</think>\n\n"))
    return "".join(parts)
