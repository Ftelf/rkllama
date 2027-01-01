"""The types of the tools and of the assistant messages in a request (Ollama v0.40.21, api/types.go). As in Go,
null gives the empty value."""
from typing import Annotated, Any, Dict, List, Optional, TypeVar

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, model_validator

from .json_schema import AsList

TOO_DEEP = "the nesting is too deep"
T = TypeVar("T")
Text = Annotated[str, BeforeValidator(lambda value: "" if value is None else value)]
Many = Annotated[List[T], BeforeValidator(lambda value: [] if value is None else value)]


class ChatTypeError(ValueError):
    """``param`` is the field of the request that has the wrong type."""

    def __init__(self, message, param):
        super().__init__(message)
        self.param = param


class Struct(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def _null_is_empty(cls, value):
        return {} if value is None else value


class ToolCallFunction(Struct):
    name: Text = ""
    arguments: Annotated[Dict[str, Any], BeforeValidator(lambda value: {} if value is None else value)] = {}


class ToolCall(Struct):
    function: ToolCallFunction = ToolCallFunction()


class AssistantMessage(Struct):
    thinking: Text = ""
    tool_calls: Many[ToolCall] = []


class ToolProperty(Struct):
    model_config = ConfigDict(extra="allow")
    anyOf: Many["ToolProperty"] = []
    type: Annotated[List[Text], AsList] = []
    items: Any = None
    description: Text = ""
    enum: Many[Any] = []
    properties: Optional[Dict[str, "ToolProperty"]] = None
    required: Many[Text] = []


class ToolFunctionParameters(Struct):
    model_config = ConfigDict(extra="allow")
    type: Text = ""
    defs: Annotated[Any, Field(alias="$defs")] = None
    items: Any = None
    required: Many[Text] = []
    properties: Optional[Dict[str, ToolProperty]] = None


class ToolFunction(Struct):
    name: Text = ""
    description: Text = ""
    parameters: ToolFunctionParameters = ToolFunctionParameters()


class Tool(Struct):
    type: Text = ""
    items: Any = None
    function: ToolFunction = ToolFunction()


class Tools(Struct):
    tools: Many[Tool] = []


def _read(model, value, param):
    try:
        return model.model_validate(value)
    except ValidationError as e:
        error = e.errors()[0]
        if error["type"] == "recursion_loop":
            raise ChatTypeError(f"{error['loc'][0]}: {TOO_DEEP}", param) from e
        field = ".".join(map(str, error["loc"]))
        # The text of pydantic for this type has the name of the class
        text = "Input should be a valid dictionary" if error["type"] == "model_type" else error["msg"]
        raise ChatTypeError(f"{field if len(field) <= 200 else field[:200] + '...'}: {text}", param) from e


def read_tools(tools):
    """The ``tools`` of a request as a list of Tool. Raises ChatTypeError."""
    return _read(Tools, {"tools": tools}, "tools").tools


def read_assistant_message(message):
    """Raises ChatTypeError."""
    return _read(AssistantMessage, message, "messages")
