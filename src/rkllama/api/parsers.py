"""Parsers for the answer of a model, and the selection of the parser and of the renderer. A parser separates the
thinking, the content and the tool calls. A model without a parser name gets GenericParser in a chat. A renderer
writes the prompt. A model without one uses its chat template."""
import json
import logging
import math
import os
import re
from xml.etree.ElementTree import ParseError, XMLPullParser

import rkllama.config
from .format_utils import GO_SPACE, _think_overlap, _tool_functions, _tool_parameter_schemas
from .model_utils import get_property_modelfile
from .qwen35_renderer import render as render_qwen35

logger = logging.getLogger("rkllama.parsers")

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"


class ParserError(Exception):
    """A complete tool call that cannot be parsed. The text goes to the client."""


def _split_settled(text, *tags):
    """(text to send, text to hold). The held text is a possible start of a tag and the white space before
    it, or the white space at the end."""
    held = max(_think_overlap(text, tag) for tag in tags)
    settled = text[:len(text) - held].rstrip(GO_SPACE)
    return settled, text[len(settled):]


def _held(text):
    return f"white space or a part of a tag ({len(text)} characters)" if text else ""


class Qwen3CoderParser:
    """Ollama v0.40.26, model/parsers/qwen3coder.go, Qwen3CoderParser, without the argument done. If a closed
    call cannot be parsed, it raises ParserError with tools. Without tools, the call is content as the model
    wrote it."""

    def __init__(self, tools=None):
        self.tools = tools
        self.acc = ""
        self.in_call = False
        self.index = 0
        self.space_before = ""

    def add(self, text):
        """(content, calls)"""
        self.acc += text
        content, calls = "", []
        while True:
            before, found, after = self.acc.partition(CALL_CLOSE if self.in_call else CALL_OPEN)
            if not found:
                break
            if self.in_call:
                self.acc = after.lstrip(GO_SPACE)
                try:
                    name, arguments = _parse_call(before, self.tools)
                except ParserError:
                    if self.tools:
                        raise
                    logger.debug("A tool call cannot be parsed. It is content, because the request has no tools")
                    content += self.space_before + CALL_OPEN + before + CALL_CLOSE + after.removesuffix(self.acc)
                else:
                    calls.append({"function": {"index": self.index, "name": name, "arguments": arguments}})
                    self.index += 1
            else:
                text_before = before.rstrip(GO_SPACE)
                self.space_before = before[len(text_before):]
                content += text_before
                self.acc = after
            self.in_call = not self.in_call
        if not self.in_call:
            settled, self.acc = _split_settled(self.acc, CALL_OPEN)
            content += settled
        return content, calls

    def finish(self):
        return ""

    def unsent(self, before=""):
        return f"an unfinished tool call ({len(self.acc)} characters)" if self.in_call else _held(before + self.acc)


class Qwen35Parser:
    """Ollama v0.40.26, model/parsers/qwen35.go, Qwen35Parser, without the argument done: the last piece of
    a run in Ollama has no text, and then the parser returns nothing."""

    def __init__(self, tools=None, thinking=False):
        self.call_parser = Qwen3CoderParser(tools)
        # opening: a leading <think> can come. opened: only white space came after it. closed: only white
        # space came after </think>
        self.state = "opening" if thinking else "content"
        self.acc = ""
        self.think_not_closed = False

    def add(self, text):
        """(content, thinking, calls) for the next piece of the answer. Raises ParserError."""
        self.acc += text
        thinking = ""
        if self.state == "opening":
            trimmed = self.acc.lstrip(GO_SPACE)
            if trimmed.startswith(THINK_OPEN):
                self.acc = trimmed[len(THINK_OPEN):]
                self.state = "opened"
            elif THINK_OPEN.startswith(trimmed):
                return "", "", []
            else:
                self.state = "thinking"
        if self.state == "opened":
            self.acc = self.acc.lstrip(GO_SPACE)
            if not self.acc:
                return "", "", []
            self.state = "thinking"
        if self.state == "thinking":
            if THINK_CLOSE in self.acc:
                before, _, self.acc = self.acc.partition(THINK_CLOSE)
            elif CALL_OPEN in self.acc and not (_think_overlap(self.acc, THINK_CLOSE)
                                                or _think_overlap(self.acc, CALL_OPEN)):
                before, _, after = self.acc.partition(CALL_OPEN)
                self.acc = CALL_OPEN + after.lstrip(GO_SPACE)
                self.think_not_closed = True
            else:
                thinking, self.acc = _split_settled(self.acc, THINK_CLOSE, CALL_OPEN)
                return "", thinking, []
            thinking = before.rstrip(GO_SPACE)
            self.state = "closed"
        if self.state == "closed":
            self.acc = self.acc.lstrip(GO_SPACE)
            if not self.acc:
                return "", thinking, []
            self.state = "content"
        piece, self.acc = self.acc, ""
        content, calls = self.call_parser.add(piece)
        if calls and self.think_not_closed:
            logger.debug("The model wrote a tool call without </think>")
            self.think_not_closed = False
        return content, thinking, calls

    def finish(self):
        """The content that the parser still holds and that goes to the client at the end of the answer."""
        return ""

    def unsent(self):
        """What the parser holds after finish, as a text for the log without the answer. Empty if nothing."""
        return self.call_parser.unsent(self.acc)


# re.ASCII gives the \w of Go
_NAMED_TAG = re.compile(r"<(\w+)=([^>]+)>", re.ASCII)
_XML_TAG = re.compile(r'(</?(?:function|parameter))(?:([\t\n\f\r ]+name=")([^"]*)("))?>')
_NOT_XML = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
_TEXT_ESCAPES = str.maketrans({"&": "&amp;", "<": "&lt;", ">": "&gt;"})
_SPACE_ESCAPES = str.maketrans({"\t": "&#x9;", "\n": "&#xA;", "\r": "&#xD;"})


def _to_xml(text):
    """The text of a call as XML (Ollama v0.40.26, model/parsers/qwen3coder.go, transformToXML). The names
    of all tags change, also of those inside a parameter value."""
    def named(match):
        name = _NOT_XML.sub("\ufffd", match[2]).translate(_TEXT_ESCAPES).translate(_SPACE_ESCAPES)
        return '<{} name="{}">'.format(match[1], name.replace('"', "&#34;").replace("'", "&#39;"))

    text = _NAMED_TAG.sub(named, text).replace("\r\n", "\n").replace("\r", "\n")
    parts, position, open_parameters = [], 0, 0
    for tag in _XML_TAG.finditer(text):
        parts.append(text[position:tag.start()].translate(_TEXT_ESCAPES))
        position = tag.end()
        start, name_start, name, name_end = tag.groups()
        if start == "<parameter":
            open_parameters += 1
        elif tag[0] == "</parameter>" and open_parameters:
            open_parameters -= 1
        if tag[0] == "</function>" and open_parameters:
            parts.append(tag[0].translate(_TEXT_ESCAPES))
        elif name_start:
            # Python's XML parser changes a line break or a tab in an attribute into a space, Go does not
            parts.append(start + name_start + name.translate(_SPACE_ESCAPES) + name_end + ">")
        else:
            parts.append(tag[0])
    parts.append(text[position:].translate(_TEXT_ESCAPES))
    return "".join(parts)


def _parse_call(text, tools):
    """(name, arguments) of the text between the <tool_call> tags (Ollama v0.40.26,
    model/parsers/qwen3coder.go, parseToolCall). As in Go's xml.Unmarshal, only the first element counts,
    and nothing after it is read."""
    reader = XMLPullParser(("start", "end"))
    # The element around the text, because Python's XML parser refuses text in front of the first element
    reader.feed(f"<answer>{_to_xml(text)}</answer>")
    events = reader.read_events()
    try:
        next(events)
        event, function = next(events)
        if event == "end":
            raise ParserError("EOF")
        if function.tag != "function":
            raise ParserError(f"expected element type <function> but have <{function.tag}>")
        while next(events) != ("end", function):
            pass
    except ParseError as e:
        raise ParserError(f"XML syntax error: {e}") from e
    name = function.get("name", "")
    schemas = _tool_parameter_schemas(tools, name) or {}
    arguments = {}
    for parameter in function.findall("parameter"):
        key = parameter.get("name", "")
        value = (parameter.text or "") + "".join(child.tail or "" for child in parameter)
        arguments[key] = _parse_value(value, _schema_types(schemas.get(key)))
    return name, arguments


def _schema_types(schema):
    """The types of a parameter, with those of all its anyOf options."""
    types = []
    for option in (schema.get("anyOf") or [schema]) if isinstance(schema, dict) else []:
        kind = option.get("type") if isinstance(option, dict) else None
        types += [kind] if isinstance(kind, str) else kind if isinstance(kind, list) else []
    return types


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"not a finite number: {text}")
    return value


def _parse_value(text, types):
    """The value of a parameter. The most special type that fits wins (Ollama v0.40.26,
    model/parsers/qwen3coder.go, parseValue and parseTypedToolValue)."""
    text = text.removeprefix("\n").removesuffix("\n")
    if text.lower() == "null":
        return None
    if "boolean" in types:
        if text.lower() in ("true", "false"):
            return text.lower() == "true"
        if len(types) == 1:
            return False
    whole = re.fullmatch(r"([+-]?)0*([0-9]{1,19})", text) if "integer" in types or "number" in types else None
    if whole and -2**63 <= int(whole[1] + whole[2]) < 2**63:
        return int(whole[1] + whole[2])
    if "number" in types and re.fullmatch(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?", text):
        value = float(text)
        if math.isfinite(value):
            return int(value) if value.is_integer() else value
    for kind, python_type in (("array", list), ("object", dict)):
        if kind in types:
            try:
                value = json.loads(text, parse_float=_finite, parse_constant=_finite)
            except (ValueError, RecursionError):
                continue
            if isinstance(value, python_type):
                return value
    return text


# An escaped character, or one that counts for the depth of a JSON object
_JSON_MARK = re.compile(r'\\.|["{}]', re.DOTALL)


def _braces(text):
    """(position, brace) of each brace outside a JSON string."""
    in_string = False
    for mark in _JSON_MARK.finditer(text):
        if mark[0] == '"':
            in_string = not in_string
        elif not in_string and mark[0] in "{}":
            yield mark.start(), mark[0]


def _whole_number(text):
    _finite(text)
    return int(text)


def _json_map(value):
    """(found, object): ``value`` or the object that a string holds. The string "null" is found and has no
    object, because Go reads it without an error."""
    if isinstance(value, str):
        try:
            value = json.loads(value, parse_int=_whole_number, parse_float=_finite, parse_constant=_finite)
        except (ValueError, RecursionError):
            return False, None
        if value is None:
            return True, None
    return (True, value) if isinstance(value, dict) else (False, None)


def _find_map(name, value):
    """(found, arguments) in a parsed object (Ollama v0.40.26, tools/tools.go, findArguments, findObject).
    An object with the key ``name`` ends the search, also without usable arguments."""
    waiting = [value]
    while waiting:
        value = waiting.pop()
        for key in ("arguments", "parameters") if "name" in value else (name,):
            found, arguments = _json_map(value.get(key))
            if found:
                return True, arguments
        if "name" in value:
            return True, None
        children = [child for entry in value.values() for child in (entry if isinstance(entry, list) else [entry])]
        waiting += [child for child in reversed(children) if isinstance(child, dict)]
    return False, None


def _find_arguments(name, text):
    """(arguments, position of the closing brace) of the first JSON object in the text, or (None, 0). The
    arguments are None if their place in the object holds nothing usable. An object without a place for
    arguments counts as the arguments (Ollama v0.40.26, tools/tools.go, findArguments)."""
    start, depth = None, 0
    for position, brace in _braces(text):
        if brace == "{":
            if depth == 0:
                start = position
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                is_object, value = _json_map(text[start:position + 1])
                if is_object:
                    found, arguments = _find_map(name, value)
                    return (arguments if found else value), position
    return None, 0


class ToolParser:
    """Ollama v0.40.26, tools/tools.go, Parser. With the tag "{", a later call can go out as content, as
    in Ollama: the closing brace of the call before it stays in ``acc`` and counts in _closed. So the search
    ends at the inner brace of the later call if its last two braces come in two pieces.

    These results differ from Ollama. A large whole number keeps its digits, Ollama reads a float. If the
    answer starts with a text and a "{" in one piece, Ollama sends the text from the "{" twice. If the object
    after white space closes in the same piece, Ollama loses the white space."""

    def __init__(self, tools, tag):
        self.names = [function["name"] for function in _tool_functions(tools)
                      if isinstance(function.get("name"), str) and function["name"]]
        self.tag = tag
        self.acc = ""
        self.state = "text"
        self.index = 0

    def add(self, text):
        """(content, calls)"""
        if self.state == "done":
            return text, []
        self.acc += text
        content, calls = "", []
        if self.state == "text":
            start = self.acc.find(self.tag)
            found = start != -1
            if not found:
                start = len(self.acc) - _think_overlap(self.acc, self.tag)
            content, self.acc = self.acc[:start], self.acc[start:]
            if self.tag == "{" and content.strip(GO_SPACE):
                return content + self._end(), []
            if not found:
                return content, []
            self.state = "calls"
        while call := self._next_call():
            calls.append(call)
        if self.tag == "{" and self._closed():
            content += self._end()
        return content, calls

    def finish(self):
        return self._end() if self.tag == "{" and not self.index else ""

    def unsent(self, before=""):
        if self.state != "calls":
            return _held(before + self.acc)
        rest = self.acc.replace(CALL_CLOSE, "").strip(GO_SPACE + "}]")
        return f"text in or after a tool call that is not usable ({len(rest)} characters)" if rest else ""

    def _end(self):
        self.state = "done"
        rest, self.acc = self.acc, ""
        return rest

    def _next_call(self):
        # The end of the text can be the start of a longer name
        if any(_think_overlap(self.acc, name[:-1]) for name in self.names):
            return None
        found = [(self.acc.index(name), -len(name), name) for name in self.names if name in self.acc]
        if not found:
            return None
        start, _, name = min(found)
        arguments, end = _find_arguments(name, self.acc)
        if arguments is None:
            return None
        self.acc = self.acc[max(start + len(name), end):]
        self.index += 1
        return {"function": {"index": self.index - 1, "name": name, "arguments": arguments}}

    def _closed(self):
        depth = 0
        for _, brace in _braces(self.acc):
            depth += 1 if brace == "{" else -1
            if brace == "}" and depth == 0:
                return True
        return False


class GenericParser:
    """The thinking parser and the tool parser for a model without a parser name (Ollama v0.40.26,
    server/routes.go, ChatHandler). ``template`` is the chat template. Ollama reads the tag of a call from
    its Go template (tools/template.go, parseTag)."""

    def __init__(self, tools, template, thinking_parser):
        self.thinking_parser = thinking_parser
        self.call_parser = None
        if tools and "<function=" in template:
            self.call_parser = Qwen3CoderParser(tools)
        elif tools:
            self.call_parser = ToolParser(tools, CALL_OPEN if CALL_OPEN in template else "{")

    def add(self, text):
        thinking, calls = "", []
        if self.thinking_parser:
            thinking, text = self.thinking_parser.add_content(text)
        if self.call_parser:
            text, calls = self.call_parser.add(text)
        return text, thinking, calls

    def finish(self):
        return self.call_parser.finish() if self.call_parser else ""

    def unsent(self):
        before = self.thinking_parser.acc if self.thinking_parser else ""
        return self.call_parser.unsent(before) if self.call_parser else _held(before)


# The names are those of Ollama v0.40.26, model/parsers/parsers.go, ParserForName. A parser takes the tools
# of the request and whether thinking is on. It has the methods add, finish and unsent of Qwen35Parser
PARSERS = {"qwen3.5": Qwen35Parser, "qwen4": Qwen35Parser, "ornith": Qwen35Parser}

# The names are those of Ollama v0.40.26, model/renderers/renderer.go, rendererForName. A renderer takes the
# messages, the tools of the request and whether thinking is on, and returns the prompt
RENDERERS = {"qwen3.5": render_qwen35}

# Ollama v0.40.26, create/metadata.go, parserNameForIdentifier. The first match wins. The name poolside-v1
# is missing, because it needs the chat template
_FAMILY_PARSERS = tuple((re.compile(pattern), name) for pattern, name in (
    (r"\A(glmmoedsaforcausallm|glm_moe_dsa|glm5nextforconditionalgeneration|glm5_next)\Z", "glm-5.3"),
    (r"\Adeepseek(v41forcausallm|_v41)\Z", "deepseek-v41"),
    (r"\Anemochonk(forcausallm)?\Z", "nemochonk"),
    (r"\Aricursive(forcausallm)?\Z", "ripple"),
    (r"flint", "flint"),
    (r"\Alfm3.*omni", "lfm3-omni"),
    (r"\Alfm3.*audio", "lfm3-audio"),
    (r"\Alfm3", "lfm3"),
    (r"\Amuseglimmer|\Amuse_glimmer\Z", "glimmer"),
    (r"laguna", "laguna"),
    (r"cohere2_?moe", "cohere"),
    (r"glm-?4", "glm-4.7"),
    (r"deepseek", "deepseek3"),
    (r"gemma4", "gemma4"),
    (r"qwen4_?moe", "qwen4"),
    (r"qwen4_?exp|qwen3_5|qwen3next", "qwen3.5"),
    (r"qwen3", "qwen3"),
    (r"nemotron_?h", "nemotron-3-nano"),
))


def _family(config):
    """(identifier, parser name) of the first match in the config.json of a Hugging Face model, or ("", "")."""
    if not isinstance(config, dict):
        return "", ""
    llm_config = config.get("llm_config")
    architectures = config.get("architectures")
    identifiers = [*(architectures if isinstance(architectures, list) else []), config.get("model_type"),
                   llm_config.get("model_type") if isinstance(llm_config, dict) else None]
    for identifier in identifiers:
        for pattern, name in _FAMILY_PARSERS:
            if isinstance(identifier, str) and pattern.search(identifier.lower()):
                return identifier.lower(), name
    return "", ""


def parser_name_for_config(config):
    """The parser name for the config.json of a Hugging Face model, or "" (Ollama v0.40.26,
    create/metadata.go, parserNameForConfig)."""
    return _family(config)[1]


def _read_config(model_name):
    path = os.path.join(rkllama.config.get_path("models"), model_name, "tokenizer", "config.json")
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def derived_parser_name(model_name):
    """The name for tokenizer/config.json of the model, if rkllama has this parser, else ""."""
    try:
        name = parser_name_for_config(_read_config(model_name))
    except (OSError, ValueError):
        return ""
    return name if name in PARSERS else ""


def _declared_name(model_name, key):
    models = rkllama.config.get_path("models")
    # Without this check, get_property_modelfile logs an error for a missing Modelfile
    if not os.path.isfile(os.path.join(models, model_name, "Modelfile")):
        return ""
    return get_property_modelfile(model_name, key, models)


def new_answer_parser(model_name, tools, enable_thinking):
    """The parser for one answer, or None without a parser name. As in Ollama, a name without a parser is no
    error (server/routes.go, ChatHandler)."""
    parser = PARSERS.get(_declared_name(model_name, "PARSER") or derived_parser_name(model_name))
    return parser(tools, enable_thinking) if parser else None


def renderer_name(model_name, chat_template):
    """The renderer name of the model, or "". ``chat_template()`` returns its chat template (Ollama v0.40.26,
    create/metadata.go, rendererNameForConfig and qwen35RendererNameFromTemplate). In Ollama, qwen4 and ornith
    have their own renderers. Without tokenizer/config.json, the PARSER line names the family."""
    declared = _declared_name(model_name, "RENDERER")
    if declared:
        return declared
    parser = _declared_name(model_name, "PARSER")
    try:
        identifier, family = _family(_read_config(model_name))
    except (OSError, ValueError):
        identifier, family = "", parser
    if family != "qwen3.5" or parser in ("qwen4", "ornith") or re.search("qwen4_?exp", identifier):
        return ""
    template = chat_template() or ""
    return "" if "resolved_reasoning_effort" in template and "preserve_thinking" in template else "qwen3.5"


def log_renderer_selection(model_name, chat_template):
    name = renderer_name(model_name, chat_template)
    if not _declared_name(model_name, "RENDERER"):
        try:
            _read_config(model_name)
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            logger.warning(f"Model {model_name}: tokenizer/config.json cannot select a renderer, because it cannot be "
                           f"read: {e}")
    if name and name not in RENDERERS:
        logger.warning(f"Model {model_name}: rkllama has no renderer with the name {name!r} of the RENDERER line in "
                       f"the Modelfile. The chat template is used")
    else:
        logger.info(f"Model {model_name}: {f'renderer {name}' if name else 'no renderer, the chat template is used'}")


def log_parser_selection(model_name):
    declared = _declared_name(model_name, "PARSER")
    if declared and declared not in PARSERS:
        logger.warning(f"Model {model_name}: rkllama has no answer parser with the name {declared!r} of the PARSER "
                       f"line in the Modelfile. The generic parsers are used")
        return
    try:
        name = declared or parser_name_for_config(_read_config(model_name))
    except FileNotFoundError:
        logger.info(f"Model {model_name}: no answer parser is selected, because tokenizer/config.json is missing. "
                    f"For a Qwen3.5 model, add the line PARSER=qwen3.5 to the Modelfile")
    except (OSError, ValueError) as e:
        logger.warning(f"Model {model_name}: no answer parser is selected, because tokenizer/config.json cannot be "
                       f"read: {e}")
    else:
        logger.info(f"Model {model_name}: answer parser {name if name in PARSERS else 'generic'}")
