"""Checks the structure of the JSON schema in a request."""
from typing import Annotated, Any, Dict, List, Literal

from pydantic import BaseModel, BeforeValidator, Field, StrictFloat, StrictStr, ValidationError

AsList = BeforeValidator(lambda value: value if isinstance(value, list) else [value])
# The schema `true` allows each value, as the empty schema does
Node = Annotated["Schema", BeforeValidator(lambda value: {} if value is True else value)]
NodeOrFalse = Annotated[Node, BeforeValidator(lambda value: {} if value is False else value)]
Nodes = Annotated[List[Node], Field(min_length=1, fail_fast=True)]
NodeOrNodes = Annotated[List[Node], Field(fail_fast=True), AsList]
TypeName = Literal["object", "array", "string", "integer", "number", "boolean", "null", "", None]
# 5.0 is a valid length too
Count = Annotated[StrictFloat, Field(ge=0, multiple_of=1)]


class Schema(BaseModel):
    """The checked keywords. Each can be missing: the default None is not checked, but a `null` in the schema is."""
    ref: Annotated[StrictStr, Field(alias="$ref", pattern="^#/")] = None
    defs: Annotated[Dict[str, Node], Field(alias="$defs")] = None
    definitions: Dict[str, Node] = None
    type: Annotated[List[TypeName], Field(min_length=1, fail_fast=True), AsList] = None
    enum: Annotated[List[Any], Field(min_length=1)] = None
    properties: Dict[str, Node] = None
    additionalProperties: NodeOrFalse = None
    items: NodeOrNodes = None
    prefixItems: NodeOrNodes = None
    anyOf: Nodes = None
    oneOf: Nodes = None
    allOf: Nodes = None
    minItems: Count = None
    maxItems: Count = None
    minLength: Count = None
    maxLength: Count = None
    minimum: StrictFloat = None
    maximum: StrictFloat = None
    pattern: StrictStr = None
    format: StrictStr = None


def check_schema(schema):
    """Raises ValueError for the first error in the schema."""
    try:
        Schema.model_validate(schema)
    except ValidationError as e:
        error = e.errors()[0]
        path, value = "#", schema
        for key in error["loc"]:
            # A number that is not an index of a list comes from AsList
            if isinstance(value, list) or isinstance(key, str):
                path += f"/{key}"
                # Pydantic changes a key that is not valid Unicode, so it can be missing in the value
                value = value[key] if isinstance(value, list) else value.get(key, {})
        raise ValueError(f"JSON schema error at {path}: {error['msg']}") from e
