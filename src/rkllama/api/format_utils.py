import json
import logging
import math
from typing import Any, Dict, Optional, Tuple, Union, List
import re
import copy
import uuid
import time
from flask import jsonify, Response, stream_with_context
import cv2
import numpy as np
import os
import base64
import struct
import requests
from PIL import Image
import io

import rkllama.config

try:
    from pydantic import BaseModel, ValidationError, create_model
    from pydantic.fields import FieldInfo
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    class BaseModel:
        pass
    
    class ValidationError(Exception):
        pass
        
    def create_model(*args, **kwargs):
        return None

logger = logging.getLogger("rkllama.format_utils")

def get_pydantic_type(json_type_name: str):
    if not PYDANTIC_AVAILABLE:
        return Any
        
    if json_type_name == "string":
        return str
    elif json_type_name == "integer":
        return int
    elif json_type_name == "number":
        return float
    elif json_type_name == "boolean":
        return bool
    elif json_type_name == "array":
        return List[Any]
    elif json_type_name == "object":
        return Dict[str, Any]
    return Any

def create_pydantic_model(format_spec: Dict) -> Optional[type]:
    if not PYDANTIC_AVAILABLE:
        logger.warning("Pydantic not available, format validation disabled")
        return None
        
    if not format_spec or not isinstance(format_spec, dict):
        return None
        
    try:
        properties = format_spec.get("properties", {})
        required = format_spec.get("required", [])
        
        fields = {}
        for prop_name, prop_spec in properties.items():
            prop_type = prop_spec.get("type", "string")
            python_type = get_pydantic_type(prop_type)
            
            if prop_name not in required:
                fields[prop_name] = (Optional[python_type], None)
            else:
                fields[prop_name] = (python_type, ...)
        
        model_name = format_spec.get("title", "DynamicResponseModel")
        model = create_model(model_name, **fields)
        return model
    except Exception as e:
        logger.error(f"Error creating Pydantic model from schema: {str(e)}")
        return None

def create_format_instruction(format_spec):
    if not format_spec:
        return ""
    
    instruction = "\n\n"
    
    if isinstance(format_spec, dict):
        format_type = format_spec.get('type', '')
        
        if format_type == 'json':
            instruction += "You must respond with a valid JSON. Return only the JSON with no explanation text before or after it."
        
        elif format_type == 'object':
            properties = format_spec.get('properties', {})
            example = {}
            
            for prop, details in properties.items():
                prop_type = details.get('type', 'string')
                if prop_type == 'string':
                    example[prop] = ""
                elif prop_type == 'integer':
                    example[prop] = 0
                elif prop_type == 'number':
                    example[prop] = 0.0
                elif prop_type == 'boolean':
                    example[prop] = False
                elif prop_type == 'array':
                    example[prop] = []
                elif prop_type == 'object':
                    example[prop] = {}
            
            required = format_spec.get('required', [])
            if required:
                required_str = ", ".join(required)
                instruction += f"You must respond with a valid JSON object with exactly these required fields: {required_str}.\n\n"
            
            instruction += "Format your entire response as a JSON object with ONLY these fields:\n"
            instruction += "```json\n"
            instruction += json.dumps(example, indent=2)
            instruction += "\n```\n\n"
            instruction += "Return ONLY the JSON object, with no explanations, comments or text before or after the JSON.\n"
            instruction += "Never use '_' prefix in your field names."
    
    elif isinstance(format_spec, str):
        if format_spec.lower() == 'json':
            instruction += "You must respond with valid JSON. Return ONLY the JSON with no explanation or text before or after it.\n"
            instruction += "Format your entire response as a JSON object containing all the relevant information from your answer.\n"
            instruction += "Ensure the JSON is properly formatted and valid."
    
    return instruction

def get_example_value(type_name: str) -> str:
    if type_name == "string":
        return '""'
    elif type_name == "integer":
        return "0"
    elif type_name == "number":
        return "0.0"
    elif type_name == "boolean":
        return "false"
    elif type_name == "array":
        return "[]"
    elif type_name == "object":
        return "{}"
    elif type_name == "null":
        return "null"
    return '""'

def extract_json(text):
    """Find JSON in the text. Returns (its text, the parsed value) or (None, None). A value in a code
    block comes first. Outside a code block, only objects count."""
    
    code_block_pattern = r'```(?:json)?\s*([\s\S]*?)\s*```'
    code_matches = re.findall(code_block_pattern, text)
    
    for potential_json in code_matches:
        try:
            parsed = json.loads(potential_json)
            return potential_json.strip(), parsed
        except json.JSONDecodeError:
            continue
    
    # The pattern allows one level of nested objects. Of a deeper object it finds only an inner part
    json_pattern = r'(\{(?:[^{}]|(?:\{[^{}]*\}))*\})'
    json_matches = re.findall(json_pattern, text)
    
    for potential_json in json_matches:
        try:
            parsed = json.loads(potential_json)
            return potential_json.strip(), parsed
        except json.JSONDecodeError:
            continue
    
    # The last try can damage values: it drops each character outside a fixed set, also non-ASCII
    # letters, and turns each ' into "
    more_lenient_pattern = r'\{[\s\S]*?\}'
    lenient_matches = re.findall(more_lenient_pattern, text)
    
    for potential_json in lenient_matches:
        cleaned = re.sub(r'[^\{\}\[\],:."\'0-9a-zA-Z_\s-]', '', potential_json)
        cleaned = cleaned.replace("'", '"')
        
        try:
            parsed = json.loads(cleaned)
            return cleaned.strip(), parsed
        except json.JSONDecodeError:
            continue
    
    return None, None

def validate_format_response(text, format_spec):
    """Returns (success, parsed_data, error_message, cleaned_json).

    Of an object schema, only `required` and a single `type` name (except null) of each top-level
    field are checked, not other keywords such as enum, and not the contents of nested objects and
    arrays. If the schema has properties, the result holds only the fields that `properties` or
    `required` name, so it can be {} on success. For any other format, each JSON value that
    extract_json finds passes. If extract_json finds a falsy value, for example {}, every format
    fails."""
    if not format_spec:
        return False, None, "No format specification provided", None
    
    json_text, parsed_data = extract_json(text)
    
    if not json_text or not parsed_data:
        return False, None, "Could not extract valid JSON from response", None
    
    if format_spec == 'json' or (isinstance(format_spec, str) and format_spec.lower() == 'json') or \
       (isinstance(format_spec, dict) and format_spec.get('type') == 'json'):
        return True, parsed_data, None, json_text
    
    if isinstance(format_spec, dict) and format_spec.get('type') == 'object':
        properties = format_spec.get('properties', {})
        required = format_spec.get('required', [])
        
        missing_fields = []
        for field in required:
            if field not in parsed_data:
                missing_fields.append(field)
        
        if missing_fields:
            return False, None, f"Missing required field{'s' if len(missing_fields) > 1 else ''}: {', '.join(missing_fields)}", None
        
        for field, value in parsed_data.items():
            if field in properties:
                expected_type = properties[field].get('type')
                
                if expected_type == 'string' and not isinstance(value, str):
                    return False, None, f"Field '{field}' should be a string", None
                elif expected_type == 'number' and not isinstance(value, (int, float)):
                    return False, None, f"Field '{field}' should be a number", None
                elif expected_type == 'integer':
                    if isinstance(value, float) and value.is_integer():
                        parsed_data[field] = int(value)
                    elif not isinstance(value, int):
                        return False, None, f"Field '{field}' should be an integer", None
                elif expected_type == 'boolean' and not isinstance(value, bool):
                    return False, None, f"Field '{field}' should be a boolean", None
                elif expected_type == 'array' and not isinstance(value, list):
                    return False, None, f"Field '{field}' should be an array", None
                elif expected_type == 'object' and not isinstance(value, dict):
                    return False, None, f"Field '{field}' should be an object", None
        
        if properties:
            clean_data = {}
            for field in properties.keys():
                if field in parsed_data:
                    clean_data[field] = parsed_data[field]
            
            for field in required:
                if field not in clean_data and field in parsed_data:
                    clean_data[field] = parsed_data[field]
            
            cleaned_json = json.dumps(clean_data, indent=2)
            return True, clean_data, None, cleaned_json
    
    return True, parsed_data, None, json_text


def openai_to_ollama_chat_request(openai_payload: dict) -> dict:
    """Changes the messages of `openai_payload` in place and returns a payload that shares them."""
    messages = openai_payload.get("messages", [])
    model = openai_payload.get("model")
    stream = openai_payload.get("stream", False)

    ollama_payload = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }

    supported_option_mappings = {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "stop": "stop",
        "max_tokens": "max_new_tokens",
        "max_completion_tokens": "max_new_tokens",
        "seed": "seed",
        "logit_bias": "logit_bias",
    }

    for openai_key, ollama_key in supported_option_mappings.items():
        if openai_key in openai_payload:
            ollama_payload.setdefault("options", {})[ollama_key] = openai_payload[openai_key]

    # Of these fields, chat_ollama reads only tools
    for passthrough_key in ["tools", "tool_choice", "functions", "function_call", "response_format", "n"]:
        if passthrough_key in openai_payload:
            ollama_payload[passthrough_key] = openai_payload[passthrough_key]

    # In OpenAI, developer messages replace the system messages for newer models (openapi.yaml,
    # ChatCompletionRequestDeveloperMessage). Of the messages, chat_ollama puts only those with the
    # role system into the system prompt
    for message in ollama_payload["messages"]:
        if message.get("role") == "developer":
            message["role"] = "system"

    # As Ollama (openai/openai.go, FromChatRequest): the thinking of a /v1 message comes from
    # "reasoning". A "thinking" key has no effect, because the type Message has no such field.
    # chat_ollama already rejected a "reasoning" that is not a string or null
    for message in ollama_payload["messages"]:
        if not isinstance(message, dict):
            continue
        reasoning = message.pop("reasoning", None)
        message.pop("thinking", None)
        if reasoning:
            message["thinking"] = reasoning

    for message in ollama_payload["messages"]:
        if message.get("role") in ["user"]:
            content = message.get("content", "")
            if isinstance(content, list):
                images = []
                content_tmp = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image_url" and "image_url" in item:
                        image_url = item["image_url"]["url"]
                        images.append(image_url)
                    elif isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                        content_tmp.append(item["text"])
                if images:
                    message["images"] = images
                    message["content"] = ". ".join(content_tmp) if content_tmp else ""
            elif isinstance(content, dict) and content.get("type") == "image_url" and "image_url" in content:
                image_url = content["image_url"]["url"]
                message["images"] = [image_url]
                message["content"] = ""
    
    return ollama_payload


def openai_to_ollama_generate_request(openai_payload: dict) -> dict:
    prompt = openai_payload.get("prompt", "")
    if prompt is None:
        prompt = ""
    
    model = openai_payload.get("model")
    stream = openai_payload.get("stream", False)
    images = openai_payload.get("images", [])

    ollama_payload = {
        "model": model,
        "prompt": prompt,
        "stream": stream,
    }

    supported_option_mappings = {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "stop": "stop",
        "max_tokens": "max_new_tokens",
        "seed": "seed",
        "logit_bias": "logit_bias",
    }

    for openai_key, ollama_key in supported_option_mappings.items():
        if openai_key in openai_payload:
            ollama_payload.setdefault("options", {})[ollama_key] = openai_payload[openai_key]

    # generate_ollama reads none of these fields
    for passthrough_key in ["n", "best_of", "logprobs", "echo", "user"]:
        if passthrough_key in openai_payload:
            ollama_payload[passthrough_key] = openai_payload[passthrough_key]

    # An extension of rkllama: neither OpenAI nor Ollama (openai/openai.go, CompletionRequest) has
    # images in this request
    if images:
        if isinstance(images, list):
            images_tmp = []
            for item in images:
                if isinstance(item, dict) and item.get("type") == "image_url" and "image_url" in item:
                    image_url = item["image_url"]["url"]
                    images_tmp.append(image_url)
            if images_tmp:
                ollama_payload["images"] = images_tmp
        elif isinstance(images, dict) and images.get("type") == "image_url" and "image_url" in images:
            image_url = images["image_url"]["url"]
            ollama_payload["images"] = [image_url]

    return ollama_payload


def _finish_reason_after_tool_call(done_reason):
    """The /v1 finish_reason of an answer with a tool call. Only a normal end becomes tool_calls:
    an answer that the token limit cut keeps length (Ollama openai/openai.go, ToChatCompletion and
    FinishChunk)."""
    return "tool_calls" if done_reason == "stop" else done_reason


def _openai_usage(ollama_answer):
    """The usage of a /v1 answer (Ollama openai/openai.go, ToUsage and ToUsageGenerate), without the
    optional prompt_tokens_details. A missing count is 0."""
    prompt_tokens = ollama_answer.get("prompt_eval_count", 0)
    completion_tokens = ollama_answer.get("eval_count", 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    }


def _openai_timings(ollama_answer):
    """The timings of the usage chunk of a /v1 stream (Ollama openai/openai.go, ToTimings). None if
    the answer has no counts and no durations."""
    prompt_n = ollama_answer.get("prompt_eval_count", 0)
    predicted_n = ollama_answer.get("eval_count", 0)
    prompt_ns = ollama_answer.get("prompt_eval_duration", 0)
    predicted_ns = ollama_answer.get("eval_duration", 0)
    if not any((prompt_n, predicted_n, prompt_ns, predicted_ns)):
        return None

    def divide(a, b):
        return a / b if b else 0.0

    # Whole milliseconds, as Go's Duration.Milliseconds
    prompt_ms = float(prompt_ns // 1_000_000)
    predicted_ms = float(predicted_ns // 1_000_000)
    return {
        "prompt_n": prompt_n,
        "prompt_ms": prompt_ms,
        "prompt_per_token_ms": divide(prompt_ms, prompt_n),
        "prompt_per_second": divide(prompt_n * 1000, prompt_ms),
        "predicted_n": predicted_n,
        "predicted_ms": predicted_ms,
        "predicted_per_token_ms": divide(predicted_ms, predicted_n),
        "predicted_per_second": divide(predicted_n * 1000, predicted_ms),
    }


def _openai_usage_chunk(chunk, ollama_answer):
    """The last chunk of a /v1 stream with stream_options.include_usage: ``chunk`` with empty choices,
    the usage and the timings (Ollama middleware/openai.go, ChatWriter and CompleteWriter)."""
    usage_chunk = {**chunk, "choices": [], "usage": _openai_usage(ollama_answer)}
    timings = _openai_timings(ollama_answer)
    if timings is not None:
        usage_chunk["timings"] = timings
    return usage_chunk


def ollama_chat_to_openai_v1_chat_completion(ollama_response: dict) -> dict:
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    model = ollama_response.get("model", "unknown-model")

    message = ollama_response.get("message", {})
    role = message.get("role", "assistant")
    content = message.get("content", "")
    thinking = message.get("thinking")
    tool_calls = message.get("tool_calls", None)

    finish_reason = ollama_response.get("done_reason", "stop" if ollama_response.get("done", True) else None)

    choice_message = {
        "role": role,
        "content": content
    }

    if thinking:
        # Ollama's /v1 name for the thinking (openai/openai.go, Message.Reasoning)
        choice_message["reasoning"] = thinking

    if tool_calls:
        for tool in tool_calls:
            tool["id"] = f"call_{uuid.uuid4().hex}"
            tool["type"] = "function"
        choice_message["tool_calls"] = tool_calls
        finish_reason = _finish_reason_after_tool_call(finish_reason)


    choice = {
        "index": 0,
        "message": choice_message,
        "finish_reason": finish_reason
    }

    openai_response = {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [choice],
        "usage": _openai_usage(ollama_response),
    }

    return openai_response



def ollama_generate_to_openai_v1_completion(ollama_response: dict) -> dict:
    completion_id = f"cmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    model = ollama_response.get("model", "unknown-model")

    content = ollama_response.get("response", "")

    finish_reason = ollama_response.get("done_reason", "stop" if ollama_response.get("done", True) else None)

    choice = {
        "text": content,
        "index": 0,
        "logprobs": None,
        "finish_reason": finish_reason
    }

    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [choice],
        "usage": _openai_usage(ollama_response)
    }


def ollama_embedding_to_openai_v1_embeddingns(ollama_response: dict, encoding_format: str = "float") -> dict:
    model = ollama_response.get("model", "unknown-model")

    embeddings = ollama_response.get("embeddings", "")
    if encoding_format == "base64":
        # Little-endian float32, as Ollama (openai/openai.go, floatsToBase64)
        embeddings = [base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")
                      for vector in embeddings]

    data = [
        {"object": "embedding", "embedding": embedding, "index": index}
        for index, embedding in enumerate(embeddings)
    ]

    usage = {}
    if "prompt_eval_count" in ollama_response:
        usage["prompt_tokens"] = ollama_response["prompt_eval_count"]
    if usage:
        usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)

    openai_completion_response = {
        "object": "list",
        "data": data,
        "model": model
    }

    if usage:
        openai_completion_response["usage"] = usage

    return openai_completion_response



def ollama_stream_error_to_openai(ollama_chunk):
    """The OpenAI error object for an Ollama stream error line ``{"error": msg}``. The type is
    api_error because Ollama builds this error for a status 500 (middleware/openai.go,
    writeMidStreamError). As in Ollama, param and code are null (openai/openai.go, NewError)."""
    return {"error": {"message": str(ollama_chunk.get("error")), "type": "api_error", "param": None, "code": None}}


OPENAI_STREAM_DONE = "data: [DONE]\n\n"


def ollama_chat_stream_to_openai_chat_completions_chunks(ollama_stream_lines, completion_id=None, created=None, include_usage=False,
                                                         state=None):
    """``ollama_stream_lines`` can be a part of a stream. The calls for one stream then share
    completion_id, created and state. state remembers a sent tool call, because the finish reason
    comes in a later line."""
    state = {} if state is None else state
    completion_id = completion_id or f"chatcmpl-{uuid.uuid4().hex}"
    created = created if created is not None else int(time.time())
    for line in ollama_stream_lines:
        line = str(line).strip()
        if not line or line.startswith("data:"):
            continue

        try:
            ollama_chunk = json.loads(line)
        except json.JSONDecodeError:
            continue

        if "error" in ollama_chunk:
            # As Ollama (middleware/openai.go, writeMidStreamError): the error frame, then [DONE]
            yield f"data: {json.dumps(ollama_stream_error_to_openai(ollama_chunk))}\n\n"
            yield OPENAI_STREAM_DONE
            break

        content_piece = ollama_chunk.get("message", {}).get("content", "")
        thinking = ollama_chunk.get("message", {}).get("thinking")
        role = ollama_chunk.get("message", {}).get("role")
        tool_calls = ollama_chunk.get("message", {}).get("tool_calls")
        model = ollama_chunk.get("model", "unknown-model")
        finish_reason = ollama_chunk.get("done_reason", None)

        delta = {}
        delta["content"] = content_piece
        if role:
            delta["role"] = role
        if thinking:
            # Ollama's /v1 name for the thinking (openai/openai.go, Delta.Reasoning)
            delta["reasoning"] = thinking
        if tool_calls:
            for idx,tool in enumerate(tool_calls):
                tool["id"] = f"call_{uuid.uuid4().hex}"
                tool["type"] = "function"
                tool["index"] = idx
                # The arguments are a JSON string in OpenAI (openapi.yaml,
                # ChatCompletionMessageToolCallChunk) and on Ollama's /v1 (openai/openai.go, ToToolCalls)
                arguments = tool["function"]["arguments"]
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                tool["function"]["arguments"] = arguments
            delta["tool_calls"] = tool_calls
            state["tool_call_sent"] = True
        if state.get("tool_call_sent"):
            finish_reason = _finish_reason_after_tool_call(finish_reason)

        deltas = [delta]
        if thinking and (content_piece or tool_calls):
            # As Ollama (openai/openai.go, ToStreamChunks): a line with thinking and an answer becomes two
            # chunks, the reasoning first. Unlike Ollama, which sends the finish reason in a chunk with an
            # empty delta (FinishChunk), rkllama puts it beside the last delta of its line
            reasoning_delta = {key: value for key, value in delta.items() if key not in ("content", "tool_calls")}
            answer_delta = {key: value for key, value in delta.items() if key not in ("role", "reasoning")}
            deltas = [reasoning_delta, answer_delta]

        for index, piece in enumerate(deltas):
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": piece,
                    "finish_reason": finish_reason if index == len(deltas) - 1 else None
                }]
            }

            yield f"data: {json.dumps(chunk)}\n\n"

        if ollama_chunk.get("done") is True:
            if include_usage:
                yield f"data: {json.dumps(_openai_usage_chunk(chunk, ollama_chunk))}\n\n"
            yield OPENAI_STREAM_DONE
            break


def ollama_generate_stream_to_openai_completions_chunks(ollama_stream_lines, completion_id=None, created=None, include_usage=False):
    completion_id = completion_id or f"cmpl-{uuid.uuid4().hex}"
    created = created if created is not None else int(time.time())
    for line in ollama_stream_lines:
        line = str(line).strip()
        if not line or line.startswith("data:"):
            continue

        try:
            ollama_chunk = json.loads(line)
        except json.JSONDecodeError:
            continue

        if "error" in ollama_chunk:
            # As Ollama (middleware/openai.go, writeMidStreamError): the error frame, then [DONE]
            yield f"data: {json.dumps(ollama_stream_error_to_openai(ollama_chunk))}\n\n"
            yield OPENAI_STREAM_DONE
            break

        content_piece = ollama_chunk.get("response", "")
        model = ollama_chunk.get("model", "unknown-model")
        finish_reason = ollama_chunk.get("done_reason", None)

        chunk = {
            "id": completion_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "text": content_piece,
                "index": 0,
                "logprobs": None,
                "finish_reason": finish_reason
            }]
        }
        if include_usage:
            # Zeros, as Ollama (middleware/openai.go, CompleteWriter). OpenAI has null here
            # (openapi.yaml, ChatCompletionStreamOptions)
            chunk["usage"] = _openai_usage({})

        yield f"data: {json.dumps(chunk)}\n\n"

        if ollama_chunk.get("done") is True:
            if include_usage:
                yield f"data: {json.dumps(_openai_usage_chunk(chunk, ollama_chunk))}\n\n"
            yield OPENAI_STREAM_DONE
            break


def handle_ollama_response(response, stream=False, is_chat=True, include_usage=False):
    """The /v1 form of a 200 answer in Ollama's format. With ``stream``, the generator of the SSE
    frames, else a Flask Response. For a stream, ``response.response`` must be a generator:
    stream_chunks throws a conversion error into it and closes it. ``include_usage`` has no effect
    without ``stream``, because that answer always has the usage."""
    if stream:
        def stream_chunks():
            # One id and one timestamp for the whole stream, because the converters run once per line.
            # OpenAI demands both for a chat (openapi.yaml, CreateChatCompletionStreamResponse)
            completion_id = f"{'chatcmpl' if is_chat else 'cmpl'}-{uuid.uuid4().hex}"
            created = int(time.time())
            chat_state = {}
            convert = ((lambda *args: ollama_chat_stream_to_openai_chat_completions_chunks(*args, state=chat_state))
                       if is_chat else ollama_generate_stream_to_openai_completions_chunks)
            ended = False
            source = response.response
            try:
                for raw in source:
                    if ended:
                        # Nothing may follow [DONE]. The source is still read to its end, so that it
                        # ends by itself and not by the close below
                        continue
                    try:
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8")
                        raw = raw.strip()
                        if raw:
                            for frame in convert([raw], completion_id, created, include_usage):
                                yield frame
                                if frame == OPENAI_STREAM_DONE:
                                    ended = True
                    except Exception as e:
                        # The conversion failed, not the client. So the exception goes into the
                        # source before the close below: abort_on_close aborts a run that is not
                        # over, and guarded_stream sets the outcome error, not client gone. The
                        # error line that guarded_stream yields here does not go to the client
                        source.throw(e)
                        raise
            finally:
                # If the client left, this close aborts a run that is not over
                # (server_utils.abort_on_close), without a wait for the garbage collection
                source.close()

        return stream_chunks()
    else:
        ollama_response = json.loads(response.get_data().decode("utf-8"))

        if is_chat:
            return jsonify(ollama_chat_to_openai_v1_chat_completion(ollama_response))
        else:
            return jsonify(ollama_generate_to_openai_v1_completion(ollama_response))



def handle_ollama_embedding_response(response, encoding_format="float"):
    ollama_response = json.loads(response.get_data().decode("utf-8"))

    return jsonify(ollama_embedding_to_openai_v1_embeddingns(ollama_response, encoding_format))


def openai_answer(answer, stream, is_chat, include_usage=False):
    """The /v1 form of ``answer``, the Ollama answer to a chat (``is_chat``) or completion request.

    With ``stream``, ``answer`` is the Response of a stream or a (Response, status) tuple. A 200 tuple
    answers a completion request without prompt, which only loaded the model: it becomes a stream with
    that one answer. Any other tuple comes from a stream whose client left before the first worker
    message (server_utils.wait_for_first_message): it is returned as it is. Without ``stream``,
    ``answer`` is a (Response, status) tuple."""
    if stream:
        if isinstance(answer, tuple):
            response, code = answer
            if code != 200:
                return answer
            answer = Response(line for line in [response.get_data()])
        return Response(stream_with_context(handle_ollama_response(answer, stream=True, is_chat=is_chat, include_usage=include_usage)),
                        mimetype="text/event-stream")
    response, code = answer
    if code == 200:
        response = handle_ollama_response(response, stream=False, is_chat=is_chat)
    return response, code



def openai_to_ollama_response(
    openai_response: Dict[str, Any],
    model: str = None,
) -> Dict[str, Any]:
    """A non-stream /v1/chat/completions answer of llama-server in the /api/chat shape."""
    created = openai_response.get("created", int(time.time()))

    ollama_response = {
        "model": model or openai_response.get("model", ""),
        "created_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S.000000Z",
            time.gmtime(created)
        ),
        "done": True,
    }

    choices = openai_response.get("choices", [])

    if not choices:
        ollama_response["message"] = {
            "role": "assistant",
            "content": ""
        }
        return ollama_response

    choice = choices[0]

    message = choice.get("message", {})

    role = message.get("role", "assistant")

    content = message.get("content")

    if isinstance(content, list):

        extracted_text = []

        for item in content:

            if item.get("type") == "text":
                extracted_text.append(item.get("text", ""))

        content = "\n".join(extracted_text)

    if content is None:
        content = ""

    ollama_message = {
        "role": role,
        "content": content
    }

    # Ollama omits an empty thinking (api/types.go, Message)
    reasoning = (
        message.get("reasoning_content")
        or message.get("reasoning")
        or message.get("thinking")
    )

    if reasoning not in (None, ""):
        ollama_message["thinking"] = reasoning

    if message.get("tool_calls"):

        tool_calls = []

        for tc in message["tool_calls"]:

            function_data = tc.get("function", {})

            arguments = function_data.get("arguments", {})

            # Arguments that are not valid JSON stay a string, although Ollama has an object there
            # (api/types.go, ToolCallFunctionArguments)
            if isinstance(arguments, str):

                try:
                    import json
                    arguments = json.loads(arguments)
                except Exception:
                    pass

            tool_calls.append({
                "function": {
                    "name": function_data.get("name"),
                    "arguments": arguments
                }
            })

        ollama_message["tool_calls"] = tool_calls

    ollama_response["message"] = ollama_message

    finish_reason = choice.get("finish_reason")

    if finish_reason:
        # In Ollama, only /v1 has the reason tool_calls: openai/openai.go, ToChatCompletion, makes it
        # from stop
        ollama_response["done_reason"] = "stop" if finish_reason == "tool_calls" else finish_reason

    usage = openai_response.get("usage", {})

    if usage:

        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)

        ollama_response["prompt_eval_count"] = prompt_tokens
        ollama_response["eval_count"] = completion_tokens

    return ollama_response



def ollama_empty_answer(model: str, done_reason: str, is_chat: bool = False) -> dict:
    """The answer to a request without prompt, or with ``is_chat`` without messages. Such a request
    only loads (``done_reason`` "load") or unloads ("unload") the model (Ollama server/routes.go,
    GenerateHandler and ChatHandler)."""
    return {
        "model": model,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime()),
        **({"message": {"role": "assistant", "content": ""}} if is_chat else {"response": ""}),
        "done": True,
        "done_reason": done_reason,
    }


def ollama_chat_to_generate(chat: dict) -> dict:
    """An /api/chat answer or stream chunk in the shape of /api/generate (Ollama api/types.go,
    GenerateResponse). As in Ollama, an empty thinking is left out."""
    generate = {key: value for key, value in chat.items() if key != "message"}
    message = chat.get("message") or {}
    generate["response"] = message.get("content") or ""
    if message.get("thinking"):
        generate["thinking"] = message["thinking"]
    return generate


def openai_embeddings_to_ollama(answer: dict, model: str, legacy: bool) -> dict:
    """A /v1/embeddings answer of llama-server in the shape of /api/embed, or with ``legacy`` of
    /api/embeddings (Ollama api/types.go, EmbedResponse and EmbeddingResponse). An answer without
    ``data`` becomes an error object, because an empty vector list is the answer to an empty input."""
    data = answer.get("data")
    if not data:
        error = answer.get("error")
        if isinstance(error, dict):
            error = error.get("message")
        return {"error": str(error or "llama-server returned no embeddings")}

    vectors = [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]
    if legacy:
        return {"embedding": vectors[0]}
    return {
        "model": model,
        "embeddings": vectors,
        "prompt_eval_count": answer.get("usage", {}).get("prompt_tokens", 0),
    }


def openai_stream_chunk_to_ollama(chunk: dict) -> dict:
    created = chunk.get("created", int(time.time()))

    choice = chunk.get("choices", [{}])[0]

    delta = choice.get("delta", {})

    finish_reason = choice.get("finish_reason")

    content = delta.get("content", "")

    role = delta.get("role", "assistant")

    ollama_chunk = {
        "model": chunk.get("model", ""),
        "created_at": time.strftime(
            "%Y-%m-%dT%H:%M:%S.000000Z",
            time.gmtime(created)
        ),
        "message": {
            "role": role,
            "content": content
        },
        "done": finish_reason is not None
    }

    if delta.get("tool_calls"):

        tool_calls = []

        for tc in delta["tool_calls"]:

            function_data = tc.get("function", {})

            arguments = function_data.get("arguments", "")

            # partial streamed arguments may not be valid JSON yet
            try:
                parsed_arguments = json.loads(arguments)
            except Exception:
                parsed_arguments = arguments

            tool_calls.append({
                "function": {
                    "name": function_data.get("name"),
                    "arguments": parsed_arguments
                }
            })

        ollama_chunk["message"]["tool_calls"] = tool_calls

    if finish_reason:
        ollama_chunk["done_reason"] = finish_reason

    return ollama_chunk


# Ollama infers the tags from the model template (thinking/template.go, InferTags). ThinkingParser
# always uses these two. The thinking of a model with other tags becomes answer text
THINK_OPENING_TAG = "<think>"
THINK_CLOSING_TAG = "</think>"

# The whitespace of Go's unicode.IsSpace, which the parser of Ollama trims. Without an argument,
# Python's strip() also trims U+001C to U+001F
GO_SPACE = ("\t\n\v\f\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
            "\u2028\u2029\u202f\u205f\u3000")


def _think_overlap(text, delimiter):
    """The length of the longest suffix of ``text`` that is a prefix of ``delimiter``
    (Ollama thinking/parser.go, overlap)."""
    for length in range(min(len(delimiter), len(text)), 0, -1):
        if text.endswith(delimiter[:length]):
            return length
    return 0


class ThinkingParser:
    """Splits the text of one answer into thinking and content. A port of Ollama v0.40.21
    thinking/parser.go, Parser.

    ``add_content(text)`` takes the next piece of the text and returns ``(thinking, content)``, the
    parts to send now. The parser holds back text that can still become a tag, also an answer that is
    only whitespace so far, until later text settles it. Text that it still holds at the end of the
    answer is lost, as in Ollama (server/routes.go, GenerateHandler and ChatHandler)."""

    LOOKING_FOR_OPENING = "LookingForOpening"
    THINKING_STARTED_EATING_WHITESPACE = "ThinkingStartedEatingWhitespace"
    THINKING = "Thinking"
    THINKING_DONE_EATING_WHITESPACE = "ThinkingDoneEatingWhitespace"
    THINKING_DONE = "ThinkingDone"

    def __init__(self):
        self.state = self.LOOKING_FOR_OPENING
        self.acc = ""

    def add_content(self, content):
        self.acc += content
        thinking_parts = []
        remaining_parts = []
        keep_looping = True
        while keep_looping:
            thinking, remaining, keep_looping = self._eat()
            thinking_parts.append(thinking)
            remaining_parts.append(remaining)
        return "".join(thinking_parts), "".join(remaining_parts)

    def _eat(self):
        """One step of the state machine: (thinking, content, whether another step must follow)."""
        if self.state == self.LOOKING_FOR_OPENING:
            trimmed = self.acc.lstrip(GO_SPACE)
            if trimmed.startswith(THINK_OPENING_TAG):
                after = trimmed[len(THINK_OPENING_TAG):].lstrip(GO_SPACE)
                self.acc = after
                self.state = self.THINKING_STARTED_EATING_WHITESPACE if after == "" else self.THINKING
                return "", "", True
            if THINK_OPENING_TAG.startswith(trimmed):
                # A partial opening tag, or only whitespace
                return "", "", False
            # The answer does not start with the tag, so all of it is content: a later tag too, and the
            # whitespace at its start
            self.state = self.THINKING_DONE
            untrimmed = self.acc
            self.acc = ""
            return "", untrimmed, False
        if self.state == self.THINKING_STARTED_EATING_WHITESPACE:
            trimmed = self.acc.lstrip(GO_SPACE)
            self.acc = ""
            if trimmed == "":
                return "", "", False
            self.state = self.THINKING
            self.acc = trimmed
            return "", "", True
        if self.state == self.THINKING:
            acc = self.acc
            if THINK_CLOSING_TAG in acc:
                thinking, _, remaining = acc.partition(THINK_CLOSING_TAG)
                remaining = remaining.lstrip(GO_SPACE)
                self.acc = ""
                self.state = self.THINKING_DONE_EATING_WHITESPACE if remaining == "" else self.THINKING_DONE
                return thinking, remaining, False
            overlap = _think_overlap(acc, THINK_CLOSING_TAG)
            if overlap > 0:
                self.acc = acc[len(acc) - overlap:]
                return acc[:len(acc) - overlap], "", False
            self.acc = ""
            return acc, "", False
        if self.state == self.THINKING_DONE_EATING_WHITESPACE:
            trimmed = self.acc.lstrip(GO_SPACE)
            self.acc = ""
            if trimmed != "":
                self.state = self.THINKING_DONE
            return "", trimmed, False
        if self.state == self.THINKING_DONE:
            acc = self.acc
            self.acc = ""
            return "", acc, False
        raise RuntimeError(f"unknown think-tag parser state: {self.state!r}")


def new_thinking_parser(enable_thinking, prompt_text):
    """The parser for one answer, or None if thinking is off. ``prompt_text`` is the rendered or raw
    prompt. If it ends with the opening tag, trailing whitespace aside, it has already opened the
    thinking, so the answer starts inside it (as Ollama server/routes.go, GenerateHandler and
    ChatHandler)."""
    if not enable_thinking:
        return None
    parser = ThinkingParser()
    if (prompt_text or "").rstrip(GO_SPACE).endswith(THINK_OPENING_TAG):
        parser.add_content(THINK_OPENING_TAG)
    return parser


def strtobool (val):
    val = val.lower()
    if val in ('y', 'yes', 't', 'true', 'on', '1'):
        return True
    elif val in ('n', 'no', 'f', 'false', 'off', '0'):
        return False
    else:
        raise ValueError("invalid truth value %r" % (val,))
    
def RawJSONDecoder(index):
    class _RawJSONDecoder(json.JSONDecoder):
        end = None
 
        def decode(self, s, *_):
            data, self.__class__.end = self.raw_decode(s, index)
            return data
    return _RawJSONDecoder
 
def extract_json_tools_from_text(s, index=0):
    while (index := s.find('{', index)) != -1:
        try:
            yield json.loads(s, cls=(decoder := RawJSONDecoder(index)))
            index = decoder.end
        except json.JSONDecodeError:
            index += 1


def get_tool_calls_generic(response):
    """The tool calls in a text, as [{"function": {"name": ..., "arguments": ...}}, ...]: each JSON
    object with the key ``name`` and the key ``arguments`` or ``parameters``. The values are not
    checked, and other keys of the object stay. A call inside another JSON object is not found.

    Llama 3.2 writes its calls as such objects, without <tool_call> tags."""

    logger.debug(f"Searching tools with generic method: get_tool_calls_generic")

    json_tool_list = list(extract_json_tools_from_text(response))

    required_keys_for_tools_option1 = set(["name", "arguments"])
    required_keys_for_tools_option2 = set(["name", "parameters"])
     
    tool_calls = []
    tool_calls += [{ "function": tool } for tool in json_tool_list if required_keys_for_tools_option1.issubset(tool.keys()) or required_keys_for_tools_option2.issubset(tool.keys())]

    tool_calls_renamed = []
    for tool in tool_calls:
      if "parameters" in tool["function"]:
          tool["function"]["arguments"] = tool["function"].pop("parameters")
      tool_calls_renamed.append(tool)
    return tool_calls_renamed


_TOOL_CALL_OPEN = "<tool_call>"
_TOOL_CALL_CLOSE = "</tool_call>"
_XML_BLOCK_START_RE = re.compile(r"\s*<function=")
_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*<function=")
_XML_FUNCTION_OPEN = "<function="
_XML_FUNCTION_CLOSE = "</function>"
_XML_PARAMETER_OPEN = "<parameter="
_XML_PARAMETER_CLOSE = "</parameter>"
_XML_NAME_RE = re.compile(r"([^>\n]*)>")
_XML_WHITESPACE_RE = re.compile(r"\s*")
_INTEGER_RE = re.compile(r"-?[0-9]+")
_JSON_NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")
_NOT_CONVERTED = object()


def _strict_json_loads(text):
    """json.loads, but NaN, Infinity and a float that overflows raise ValueError: json.dumps writes
    them as text that is not JSON."""
    def reject_constant(name):
        raise ValueError("non-finite number")

    def finite_float(literal):
        value = float(literal)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value

    return json.loads(text, parse_constant=reject_constant, parse_float=finite_float)


def _to_int(text):
    try:
        return int(text)
    except ValueError:   # more digits than int() accepts from a string (sys.set_int_max_str_digits)
        return _NOT_CONVERTED


def _convert_xml_value(text, type_name):
    """Convert the stripped text of a parameter to `type_name`, or return _NOT_CONVERTED."""
    if type_name == "integer":
        return _to_int(text) if _INTEGER_RE.fullmatch(text) else _NOT_CONVERTED
    if type_name == "number":
        match = _JSON_NUMBER_RE.fullmatch(text)
        if not match:
            return _NOT_CONVERTED
        if match.group(1) is None and match.group(2) is None:
            return _to_int(text)
        value = float(text)
        return value if math.isfinite(value) else _NOT_CONVERTED
    if type_name == "boolean":
        lowered = text.lower()
        if lowered in ("true", "false"):
            return lowered == "true"
        return _NOT_CONVERTED
    if type_name == "null":
        return None if text == "null" else _NOT_CONVERTED
    if type_name in ("object", "array"):
        try:
            value = _strict_json_loads(text)
        except (ValueError, RecursionError):
            return _NOT_CONVERTED
        expected = dict if type_name == "object" else list
        return value if isinstance(value, expected) else _NOT_CONVERTED
    return _NOT_CONVERTED


def _schema_types(prop_schema):
    """The types that a property schema allows, in the order in which coerce_xml_value tries them.
    "null" comes first, because "string" takes any text. A `$ref` and a missing or unknown type count
    as "string". Of an `anyOf` / `oneOf` entry, only a single `type` is read."""
    if not isinstance(prop_schema, dict) or "$ref" in prop_schema:
        return ["string"]
    declared = prop_schema.get("type")
    if isinstance(declared, str):
        names = [declared]
    elif isinstance(declared, list):
        names = list(declared)
    else:
        names = []
        for key in ("anyOf", "oneOf"):
            options = prop_schema.get(key)
            if isinstance(options, list):
                for option in options:
                    if isinstance(option, dict) and "$ref" not in option and isinstance(option.get("type"), str):
                        names.append(option["type"])
                    else:
                        names.append("string")
                break
    known = ("string", "integer", "number", "boolean", "null", "object", "array")
    names = [name if name in known else "string" for name in names] or ["string"]
    if "null" in names:
        names = ["null"] + [name for name in names if name != "null"]
    return names


def _strip_one_newline(raw):
    """`raw` without one leading and one trailing line break ("\\r\\n" or "\\n"), if it has them. The
    template puts one on each side of a value (Qwen3.5 chat_template.jinja)."""
    for newline in ("\r\n", "\n"):
        if raw.startswith(newline):
            raw = raw[len(newline):]
            break
    for newline in ("\r\n", "\n"):
        if raw.endswith(newline):
            raw = raw[:-len(newline)]
            break
    return raw


def coerce_xml_value(raw, prop_schema):
    """The raw text of an XML tool-call parameter, as the type that its JSON schema asks for. Without a
    usable schema, or if the text does not convert, the value is a string with its whitespace, without
    the line breaks that _strip_one_newline takes off."""
    as_string = _strip_one_newline(raw)
    stripped = raw.strip()
    for type_name in _schema_types(prop_schema):
        if type_name == "string":
            return as_string
        value = _convert_xml_value(stripped, type_name)
        if value is not _NOT_CONVERTED:
            return value
    return as_string


def _tool_parameter_schemas(tools, function_name):
    """The `properties` of the tool called `function_name` in the request's `tools`, or None."""
    if not isinstance(tools, list):
        return None
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and function.get("name") == function_name:
            parameters = function.get("parameters")
            properties = parameters.get("properties") if isinstance(parameters, dict) else None
            return properties if isinstance(properties, dict) else None
    return None


def _read_xml_name(inner, pos):
    """Read `NAME>` at pos: (stripped name, position after '>'), or None if the name is empty or its
    line has no '>'."""
    match = _XML_NAME_RE.match(inner, pos)
    if not match:
        return None
    name = match.group(1).strip()
    return (name, match.end()) if name else None


def _parse_xml_tool_call_strict(inner, tools):
    """(call, None), or (None, reason) if the text does not follow the grammar: one <function=NAME>,
    zero or more <parameter=PNAME>VALUE</parameter>, </function>, with only whitespace around them.
    VALUE ends at the first </parameter>. The reason goes into the log, so it holds no text of the
    answer."""
    pos = _XML_WHITESPACE_RE.match(inner).end()
    if not inner.startswith(_XML_FUNCTION_OPEN, pos):
        return None, "no <function= at the start"
    function = _read_xml_name(inner, pos + len(_XML_FUNCTION_OPEN))
    if function is None:
        return None, "empty or invalid function name"
    function_name, pos = function
    schemas = _tool_parameter_schemas(tools, function_name) or {}
    arguments = {}
    while True:
        pos = _XML_WHITESPACE_RE.match(inner, pos).end()
        if inner.startswith(_XML_FUNCTION_CLOSE, pos):
            pos += len(_XML_FUNCTION_CLOSE)
            break
        if not inner.startswith(_XML_PARAMETER_OPEN, pos):
            return None, "text between elements or missing </function>"
        parameter = _read_xml_name(inner, pos + len(_XML_PARAMETER_OPEN))
        if parameter is None:
            return None, "empty or invalid parameter name"
        parameter_name, pos = parameter
        end = inner.find(_XML_PARAMETER_CLOSE, pos)
        if end == -1:
            return None, "missing </parameter>"
        arguments[parameter_name] = coerce_xml_value(inner[pos:end], schemas.get(parameter_name))
        pos = end + len(_XML_PARAMETER_CLOSE)
    if inner[pos:].strip():
        return None, "text after </function>"
    return {"function": {"name": function_name, "arguments": arguments}}, None


def parse_xml_tool_call(inner, tools=None):
    """The call in ``inner``, the text between <tool_call> and </tool_call> in the XML form of Qwen3.5
    (chat_template.jinja), as {"function": {"name": ..., "arguments": {...}}}. The types of the
    arguments come from the schema of the tool in ``tools``. Returns None and does not raise if the
    text cannot be parsed, so that the caller can keep the block as text."""
    try:
        call, reason = _parse_xml_tool_call_strict(inner, tools)
    except Exception as e:
        logger.warning(f"XML tool call parser failed ({type(e).__name__}); the block stays text")
        return None
    if call is None:
        logger.info(f"XML tool call block not parsed: {reason}; the block stays text")
    return call


def _tool_call_blocks(text):
    """Yield (start, end, inner) for each <tool_call>...</tool_call> block, in text order. The scan is
    linear, also for an answer full of unclosed tags. The regex <tool_call>(.*?)</tool_call> with
    re.DOTALL finds the same blocks, but in quadratic time for such an answer."""
    pos = 0
    while True:
        start = text.find(_TOOL_CALL_OPEN, pos)
        if start < 0:
            return
        inner_start = start + len(_TOOL_CALL_OPEN)
        close = text.find(_TOOL_CALL_CLOSE, inner_start)
        if close < 0:
            return
        end = close + len(_TOOL_CALL_CLOSE)
        yield start, end, text[inner_start:close]
        pos = end


def extract_tool_calls(response, tools=None):
    """The tool calls of a model answer, as (tool_calls, content, used_xml):
      - tool_calls: [{"function": {"name": ..., "arguments": ...}}, ...] in text order
      - content: the answer without the <tool_call> blocks that gave a call, trimmed. A call that is
        outside such a block stays in it
      - used_xml: whether a call came from the XML form

    If no block gives a call, the whole answer is searched for JSON calls, but not if it holds the
    start of an XML block: a parameter value of a broken XML block can look like a JSON call."""
    logger.debug("Searching tool calls in <tool_call> blocks: extract_tool_calls")
    tool_calls = []
    used_xml = False
    kept_text = []
    last_end = 0
    for block_start, block_end, inner in _tool_call_blocks(response):
        if _XML_BLOCK_START_RE.match(inner):
            call = parse_xml_tool_call(inner, tools)
            block_calls = [call] if call else []
            used_xml = used_xml or bool(call)
        else:
            block_calls = get_tool_calls_generic(inner)
        if block_calls:
            tool_calls += block_calls
            kept_text.append(response[last_end:block_start])
            last_end = block_end
    kept_text.append(response[last_end:])

    if not tool_calls and not _XML_TOOL_CALL_RE.search(response):
        tool_calls = get_tool_calls_generic(response)

    return tool_calls, "".join(kept_text).strip(), used_xml


def get_tool_calls(response, tools=None):
    tool_calls, _, _ = extract_tool_calls(response, tools)
    return tool_calls


def get_base64_image_from_pil(image: Image.Image, output_format) -> str:
    """Convert a PIL Image to a base64-encoded string.
    Args:
        image (PIL.Image.Image): The PIL Image to convert.
        output_format (str): The desired output format, either "png" or "jpg".
    Returns:
        str: The base64-encoded string representation of the image.
    """
    # Save image to a bytes buffer
    buffered = io.BytesIO()

    # Save in PNG format 
    image.save(buffered, format=output_format)

    # Get byte data
    img_bytes = buffered.getvalue()

    # Encode to base64
    return base64.b64encode(img_bytes).decode("utf-8")


def get_url_image_from_pil(image: Image.Image, model_name, output_dir, output_format) -> str:
    """Convert a PIL Image to a base64-encoded string.
    Args:
        image (PIL.Image.Image): The PIL Image to convert.
        output_dir (str): The directory to save the image file.
        output_format (str): The desired output format, either "png" or "jpg".
    Returns:
        str: The url string representation of the image.
    """

    # Create output dir if not exists
    os.makedirs(output_dir, exist_ok=True)

    # Save image to dir file; the random part keeps images saved in the same second apart (issue #150)
    file_name= f"out_image_{int(time.time())}_{uuid.uuid4().hex}.{output_format.lower()}"
    out_path = f"{output_dir}/{file_name}"

    # Save the image to a file
    image.save(out_path) 

    # Get port from config
    port = rkllama.config.get("server", "port", "8080")

    # Encode to base64
    return f"http://localhost:{port}/files/{model_name}/images/{file_name}"



class OpenAIToOllamaStreamConverter:

    def __init__(self):
        self.model = None
        self.created = None

        # Tool call accumulation
        self.tool_calls = {}

        # A finished tool call: the done line comes with [DONE]
        self.tool_call_sent = False

        # Avoid duplicate done event
        self.sent_done = False

    def _timestamp(self):
        return time.strftime(
            "%Y-%m-%dT%H:%M:%S.000000Z",
            time.gmtime(self.created or int(time.time()))
        )

    def _base_chunk(self):
        return {
            "model": self.model or "",
            "created_at": self._timestamp(),
        }

    def process_line(self, line: str):
        """
        Input:
            data: {...}

        Output:
            list[dict]

        Usage:

            for line in response.iter_lines(decode_unicode=True):
                for chunk in converter.process_line(line):
                    yield json.dumps(chunk) + "\\n"
        """

        if not line:
            return []

        line = line.strip()

        if not line.startswith("data:"):
            return []

        payload = line[5:].strip()

        #
        # End of SSE stream
        #

        if payload == "[DONE]":

            if self.sent_done:
                return []

            self.sent_done = True

            return [{
                **self._base_chunk(),
                "message": {
                    "role": "assistant",
                    "content": ""
                },
                "done": True,
                **({"done_reason": "stop"} if self.tool_call_sent else {})
            }]

        try:
            chunk = json.loads(payload)
        except Exception:
            return []

        self.model = chunk.get("model", self.model)
        self.created = chunk.get("created", self.created)

        choices = chunk.get("choices")

        if not choices:
            return []

        choice = choices[0]

        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        results = []

        #
        # ------------------------------------------------------
        # CONTENT STREAMING
        # ------------------------------------------------------
        #

        content = delta.get("content")

        if content not in (None, ""):

            results.append({
                **self._base_chunk(),
                "message": {
                    "role": "assistant",
                    "content": content
                },
                "done": False
            })

        #
        # ------------------------------------------------------
        # REASONING STREAMING
        # ------------------------------------------------------
        #

        reasoning = (
            delta.get("reasoning_content")
            or delta.get("reasoning")
            or delta.get("thinking")
        )

        if reasoning not in (None, ""):

            results.append({
                **self._base_chunk(),
                "message": {
                    "role": "assistant",
                    "thinking": reasoning
                },
                "done": False
            })

        #
        # ------------------------------------------------------
        # TOOL CALL ACCUMULATION
        # ------------------------------------------------------
        #

        if "tool_calls" in delta:

            for tc in delta["tool_calls"]:

                idx = tc.get("index", 0)

                if idx not in self.tool_calls:
                    self.tool_calls[idx] = {
                        "name": "",
                        "arguments": ""
                    }

                function_data = tc.get("function", {})

                if "name" in function_data:
                    self.tool_calls[idx]["name"] += (
                        function_data["name"] or ""
                    )

                if "arguments" in function_data:
                    self.tool_calls[idx]["arguments"] += (
                        function_data["arguments"] or ""
                    )

        #
        # ------------------------------------------------------
        # TOOL CALL FINISHED
        # ------------------------------------------------------
        #

        if finish_reason == "tool_calls":

            ollama_tool_calls = []

            for idx in sorted(self.tool_calls.keys()):

                tool = self.tool_calls[idx]

                arguments = tool["arguments"]

                try:
                    arguments = json.loads(arguments)
                except Exception:
                    pass

                ollama_tool_calls.append({
                    "function": {
                        "name": tool["name"],
                        "arguments": arguments
                    }
                })

            results.append({
                **self._base_chunk(),
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": ollama_tool_calls
                },
                "done": False
            })

            self.tool_calls.clear()
            self.tool_call_sent = True

            return results

        #
        # ------------------------------------------------------
        # NORMAL COMPLETION
        # ------------------------------------------------------
        #

        if (
            finish_reason is not None
            and finish_reason != "tool_calls"
        ):

            results.append({
                **self._base_chunk(),
                "message": {
                    "role": "assistant",
                    "content": ""
                },
                "done": True,
                "done_reason": finish_reason
            })

            self.sent_done = True

        return results

def ollama_to_openai_chat(req):
    req = copy.deepcopy(req)

    openai_req = {
        "model": req["model"]
    }

    if "stream" in req:
        openai_req["stream"] = req["stream"]

    # --------------------------------------------------
    # TOOLS
    # --------------------------------------------------

    if req.get("tools"):
        openai_req["tools"] = req["tools"]

    # --------------------------------------------------
    # OPTIONS
    # --------------------------------------------------

    options = req.get("options", {})

    mappings = {
        "temperature": "temperature",
        "top_p": "top_p",
        "seed": "seed",
        "frequency_penalty": "frequency_penalty",
        "presence_penalty": "presence_penalty",
        "stop": "stop",
    }

    for ollama_key, openai_key in mappings.items():
        if ollama_key in options:
            openai_req[openai_key] = options[ollama_key]

    if "num_predict" in options:
        openai_req["max_tokens"] = options["num_predict"]

    if req.get("format") == "json":
        openai_req["response_format"] = {
            "type": "json_object"
        }

    # --------------------------------------------------
    # MESSAGES
    # --------------------------------------------------

    messages = []

    if req.get("system"):
        messages.append({
            "role": "system",
            "content": req["system"]
        })

    pending_tool_call_ids = []

    for msg in req.get("messages", []):

        role = msg.get("role", "user")

        # ==================================================
        # TOOL MESSAGE
        # ==================================================

        if role == "tool":

            #
            # Only valid if we previously saw
            # structured tool_calls.
            #

            if pending_tool_call_ids:

                tool_call_id = pending_tool_call_ids.pop(0)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": msg.get("content", "")
                })

            else:

                #
                # Cannot reconstruct OpenAI tool_call_id.
                # Degrade to plain text.
                #

                messages.append({
                    "role": "user",
                    "content":
                        "Tool result:\n\n" +
                        msg.get("content", "")
                })

            continue

        converted = {
            "role": role
        }

        # ==================================================
        # STRUCTURED TOOL CALLS
        # ==================================================

        if msg.get("tool_calls"):

            openai_tool_calls = []

            for idx, tc in enumerate(msg["tool_calls"]):

                fn = tc.get("function", {})

                tool_call_id = f"call_{idx}"

                pending_tool_call_ids.append(tool_call_id)

                openai_tool_calls.append({
                    "id": tool_call_id,
                    "type": "function",
                    "function": {
                        "name": fn.get("name"),
                        "arguments": json.dumps(
                            fn.get("arguments", {})
                        )
                    }
                })

            converted["tool_calls"] = openai_tool_calls

            converted["content"] = msg.get("content")

            messages.append(converted)
            continue

        # ==================================================
        # MULTIMODAL
        # ==================================================

        if msg.get("images"):

            content = []

            text = msg.get("content")

            if text:
                content.append({
                    "type": "text",
                    "text": text
                })

            for image in msg["images"]:

                if image.startswith("data:"):
                    url = image
                else:
                    url = (
                        "data:image/jpeg;base64,"
                        + image
                    )

                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": url
                    }
                })

            converted["content"] = content

        else:

            converted["content"] = msg.get(
                "content",
                ""
            )

        messages.append(converted)

    openai_req["messages"] = messages

    return openai_req
