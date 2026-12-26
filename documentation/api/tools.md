# Tool Calling Guide - RKLLama

RKLLama provides comprehensive tool/function calling capabilities with full Ollama API compatibility. This guide covers everything you need to know about using tools with RKLLama.

## Overview

Tool calling allows your language models to interact with external functions and APIs in a structured way. RKLLama's implementation supports:

- **Multiple LLM formats** (Qwen JSON, Qwen3.5 XML, Llama 3.2+, others)
- **Ollama API compatibility** 
- **Streaming and non-streaming modes**
- **Robust JSON extraction and validation**
- **Automatic format normalization**

## Quick Start

### 1. Basic Tool Call Request

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "stream": false,
    "messages": [
      {"role": "user", "content": "What is the weather in Paris?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_current_weather",
          "description": "Get the current weather in a given location",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {
                "type": "string",
                "description": "The city and state, e.g. San Francisco, CA"
              },
              "format": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "The temperature unit to use"
              }
            },
            "required": ["location"]
          }
        }
      }
    ]
  }'
```

### 2. Tool Call Response

When a model decides to call a tool, the response includes `tool_calls`:

```json
{
  "model": "qwen2.5:3b",
  "created_at": "2024-12-21T10:30:00.000Z",
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "id": "call_3f9a2c71",
        "function": {
          "index": 0,
          "name": "get_current_weather",
          "arguments": {
            "location": "Paris, FR",
            "format": "celsius"
          }
        }
      }
    ]
  },
  "done_reason": "stop",
  "done": true,
  "total_duration": 885095291,
  "load_duration": 3753500,
  "prompt_eval_count": 122,
  "prompt_eval_duration": 328493000,
  "eval_count": 33,
  "eval_duration": 552222000
}
```

## Tool Definition Format

### Function Schema

Each tool must follow this structure:

```json
{
  "type": "function",
  "function": {
    "name": "function_name",
    "description": "Clear description of what the function does",
    "parameters": {
      "type": "object",
      "properties": {
        "param1": {
          "type": "string|number|boolean|array|object",
          "description": "Parameter description",
          "enum": ["option1", "option2"]  // Optional for string types
        },
        "param2": {
          "type": "number",
          "description": "Another parameter"
        }
      },
      "required": ["param1"]  // List of required parameters
    }
  }
}
```

### Supported Parameter Types

| Type | Description | Example |
|------|-------------|---------|
| `string` | Text values | `"Hello world"` |
| `number` | Floating point numbers | `3.14` |
| `integer` | Whole numbers | `42` |
| `boolean` | True/false values | `true` |
| `array` | Lists of values | `[1, 2, 3]` |
| `object` | Nested objects | `{"key": "value"}` |

## Model Compatibility

RKLLama's tool calling works with multiple model formats:

| Model Type | Format | Detection Method | Support Level |
|------------|--------|------------------|---------------|
| **Qwen 2.5+** | `<tool_call></tool_call>` tags | Standard detection | ✅ Native |
| **Qwen3.5** | `<tool_call>` with `<function=...>` XML | XML parser | ✅ Native |
| **Llama 3.2+** | Generic JSON | JSON pattern matching | ✅ Full |
| **Other LLMs** | Generic JSON | Fallback parsing | ✅ Compatible |

### Qwen Models (Recommended)

Qwen models use built-in tool calling with `<tool_call>` tags:

```
<tool_call>
{"name": "get_weather", "arguments": {"location": "Tokyo"}}
</tool_call>
```

### Qwen3.5 Models (XML form)

Qwen3.5 (like Qwen3-Coder) writes the call as XML inside the `<tool_call>` tags:

```
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

RKLLama returns this as the same `tool_calls` entry as the JSON form:
`{"id": "call_9b1c4e7a", "function": {"index": 0, "name": "get_weather", "arguments": {"city": "Paris"}}}`.

- **Grammar**: a block counts only when it holds exactly one `<function=NAME>`, then zero or more `<parameter=NAME>VALUE</parameter>` separated only by whitespace, then `</function>`. A block whose text starts with `<function=` is read by the XML parser only; every other block by the JSON parser.
- **Values** are text. A string value loses exactly one leading and one trailing line break, `\n` or `\r\n` (the model writes the value on its own line); other whitespace is kept.
- **Types** come from the tool's JSON schema in the request (`parameters.properties.<name>`): `integer`, `number`, `boolean` (`true`/`false`, any case), `null`, `object` and `array` (JSON text) give the typed value when the text converts. A list of types, or `anyOf` / `oneOf` one level deep, is tried with `null` first, then in the listed order. A value that does not convert, a `string` schema (`"42"` stays `"42"`), a parameter or tool missing from the schema, or a request without `tools` gives a string.
- **Several blocks** give several `tool_calls` in text order (XML and JSON blocks can be mixed). A repeated parameter keeps the last value; a function without parameters gives `"arguments": {}`.
- **Content**: in a non-streamed answer, the text around the parsed XML blocks stays in `message.content` (blocks removed, trimmed). The JSON form keeps an empty `content`. Streamed answers send the tool chunk with `content: ""` for both forms.
- **Malformed blocks** (an unclosed `<tool_call>`, an empty function or parameter name, a missing `</function>` or `</parameter>`, text between the elements, two functions in one block) are not calls. When no other block in the answer gives a call, the answer stays text and `done_reason` is `"stop"`, or `"length"` if the token limit cut it. When another block does give a call, the answer is a tool-call answer and the content rule above applies: the malformed block's text stays in `content` next to a parsed XML call, and is dropped when every call comes from the JSON form. The server log says why a block was not parsed, without the answer text.

### Llama 3.2+ Models

These models output JSON directly:

```json
{"name": "get_weather", "arguments": {"location": "Tokyo"}}
```

### Rules for JSON Calls

A JSON call, with or without `<tool_call>` tags, counts only if it follows these rules. They come from Ollama (`tools/tools.go`, `findTool` and `findArguments`). For the differences, see `ollama-compatibility.md`, "Important Differences from Ollama".

- Its `name` is the name of a tool in the `tools` of the request, in the same letter case.
- Its `arguments` (or `parameters`) are a JSON object or a string that holds one. If both fit, `arguments` counts. `null`, a list, a number or any other text is not a call. On `/api/chat`, the client always gets an object, also if the model wrote a string.
- It has no `NaN`, no `Infinity` and no number that is too large, for example `1e999`.

An object that breaks a rule is not a call. If the answer has no other call, it stays text. An integer with more digits than Python reads (4300 by default) breaks the last rule too. The search ends at an object that is nested too deep for the JSON decoder of Python, without a line in the log. If the search finds an object with a `name` and `arguments` or `parameters` that breaks a rule, the server log has a line at INFO with the reason and no text of the answer: `JSON object not used as a tool call: unknown tool name`.

The XML form of Qwen3.5 has no check of the name.

## Advanced Features

### Multiple Tool Calls

Models can call multiple tools in a single response:

```json
{
  "message": {
    "role": "assistant",
    "tool_calls": [
      {
        "id": "call_0a1b2c3d",
        "function": {
          "index": 0,
          "name": "get_weather",
          "arguments": {"location": "Paris"}
        }
      },
      {
        "id": "call_7e2f4b9c",
        "function": {
          "index": 1,
          "name": "get_time",
          "arguments": {"timezone": "Europe/Paris"}
        }
      }
    ]
  }
}
```

### Tool Calls on `/v1/chat/completions`

This section is about `.rkllm` models. For a `.gguf` model, llama-server makes the answer and reads the request.

With and without a stream, each tool call has an `id` (`call_...`), `type: "function"`, an `index` that counts from 0, and `function.arguments` as a string that holds a JSON object. Ollama has the same fields. OpenAI has `index` only in a stream. On `/api/chat`, `index` is inside `function`, `arguments` is an object, and there is no `type`.

```json
{
  "id": "call_0a1b2c3d",
  "type": "function",
  "index": 0,
  "function": {
    "name": "get_weather",
    "arguments": "{\"location\": \"Paris\"}"
  }
}
```

In the next request, send the message with the calls back unchanged. Then send one message for each call, with the role `tool`, the `id` of the call as `tool_call_id`, and the result as `content`:

```json
{"role": "tool", "tool_call_id": "call_0a1b2c3d", "content": "18 degrees, sunny"}
```

rkllama gives the arguments to the chat template as an object, as Ollama does. Arguments that are neither a JSON object nor a string that holds one answer **HTTP 400** `invalid tool call arguments`, before the model loads. Ollama refuses an object that is not in a string.

### Streaming Tool Calls

With streaming, the server looks for a call only in the first 100 tokens of the answer (thinking text not counted) and holds those tokens back while it looks (thinking text is not held, it is sent as it arrives):

- A `<tool_call>` tag within those 100 tokens, or an answer shorter than 100 tokens that holds a call: the call is sent as one chunk with `tool_calls` and `content: ""`, followed by the final chunk with `done_reason: "stop"`, as in Ollama. On `/v1/chat/completions` the `finish_reason` is `tool_calls`. If the token limit cut the answer, both are `length`.
- A `<tool_call>` tag but no call that can be parsed from it: the answer is sent as text and ends with `done_reason: "stop"`, or `length` if the token limit cut it.
- A call that starts after the first 100 tokens is **not detected**: it is streamed as plain text, without `tool_calls`, and ends with `done_reason: "stop"`, or `length` if the token limit cut it. Use `stream: false` when a model writes text before its calls.
- A timeout or a worker error while tokens are still held back: the held tokens are sent first, then the error line. A pending tool call is not sent: the token that holds the `<tool_call>` tag and everything after it are dropped (only when one token holds the whole tag: a tag split over several tokens is not detected, so its tokens are sent as text).

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "messages": [{"role": "user", "content": "Get weather for NYC"}],
    "tools": [/* tool definitions */],
    "stream": true
  }'
```

### Tool Call Detection Methods

RKLLama uses a multi-stage detection system:

1. **Standard Format Detection**: Looks for `<tool_call>...</tool_call>` tags; a block starting with `<function=` is parsed as the XML form, any other block as JSON
2. **Generic JSON Extraction**: When no block gives a call, searches the whole answer for JSON objects that are a call of a declared tool, see "Rules for JSON Calls" (skipped when the answer holds an XML block, so a parameter value that looks like JSON is never taken for a call)
3. **Format Normalization**: Sends `parameters` as `arguments` if the call has no usable `arguments`

### Tool Calls with Thinking

With thinking on (`think` / `enable_thinking` in the request, `true` or a level such as `"high"`, a `/v1` reasoning effort that turns thinking on, `ENABLE_THINKING` in the Modelfile, or, with none of these, a model whose chat template reads `enable_thinking`; see `ollama-compatibility.md`, "Thinking"), the thinking text is split from the answer as Ollama does, and calls are searched only in the answer, streamed or not:

- The thinking starts when the rendered prompt ends with `<think>`, or when the model writes `<think>` before any other text. Its text is in `message.thinking` (`reasoning` on `/v1/chat/completions`), not in `content`, and its `<think>` and `</think>` tags are not sent. A model that writes no `<think>` after a prompt that does not end with it gives no thinking: its whole text is the answer. The field is left out when there is no thinking.
- A call the model only drafts inside `<think>` is not a call: no `tool_calls`, `done_reason: "stop"`, or `length` if the token limit cut the answer.
- An answer whose thinking started and that ends without `</think>` (for example cut by the token limit while thinking, with the end reason `length`) is all thinking and has no calls.
- A tool-call answer keeps its thinking in `message.thinking`. Its `content` follows the rules above: empty for the JSON form, and in a non-streamed answer the text around the XML blocks.
- With streaming, the thinking is sent in `thinking` chunks as it arrives, before the tool chunk.
- A client that sends an assistant message back with its `thinking` keeps that reasoning in the prompt: rkllama passes it to the chat template as `reasoning_content`, which a template such as Qwen3.5's renders for the turns of a tool loop.

## Complete Examples

### Example 1: Weather Tool

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "messages": [
      {"role": "user", "content": "What is the weather like in Tokyo?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_current_weather",
          "description": "Get the current weather in a location",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {
                "type": "string",
                "description": "The city name"
              },
              "unit": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature unit"
              }
            },
            "required": ["location"]
          }
        }
      }
    ]
  }'
```

### Example 2: Calculator Tool

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "messages": [
      {"role": "user", "content": "Calculate 25 * 4 + 10"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "calculator",
          "description": "Perform mathematical calculations",
          "parameters": {
            "type": "object",
            "properties": {
              "expression": {
                "type": "string",
                "description": "Mathematical expression to evaluate"
              }
            },
            "required": ["expression"]
          }
        }
      }
    ]
  }'
```

### Example 3: Multiple Tools

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "messages": [
      {"role": "user", "content": "Get the weather in Paris and current time there"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get weather information",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {"type": "string"}
            },
            "required": ["location"]
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "get_time",
          "description": "Get current time in a timezone",
          "parameters": {
            "type": "object",
            "properties": {
              "timezone": {"type": "string"}
            },
            "required": ["timezone"]
          }
        }
      }
    ]
  }'
```

## Error Handling

### Common Issues and Solutions

#### 1. Tool Not Called
**Problem**: Model doesn't call the tool despite appropriate prompt.

**Solutions**:
- Make tool descriptions more specific
- Use more explicit language in your prompt
- Try different model (Qwen models work best)

#### 2. Invalid JSON Format
**Problem**: Model outputs malformed JSON.

**Solution**: RKLLama includes robust JSON parsing with automatic fixes for:
- Single quotes → double quotes
- Missing quotes around keys
- Extra text around JSON

#### 3. Missing Required Parameters
**Problem**: Tool call missing required fields.

**Solution**: Check the response for validation errors:
```json
{
  "error": "Missing required field: location"
}
```

## Best Practices

### 1. Tool Design

- **Clear descriptions**: Be specific about what each tool does
- **Descriptive parameters**: Include good descriptions for all parameters
- **Proper types**: Use appropriate JSON schema types
- **Required fields**: Mark essential parameters as required

### 2. Prompt Engineering

- **Be specific**: "Get the weather in Paris" vs "What's the weather?"
- **Include context**: Mention when you want tools to be used
- **Use examples**: Show the model how to use tools

### 3. Model Selection

- **Qwen models**: Best native tool calling support
- **Llama 3.2+**: Good JSON output, works well with generic detection
- **Other models**: May work but require more specific prompting

## Debugging

### Enable Debug Mode

For detailed tool calling logs:

```bash
rkllama_server --debug
```

This provides detailed logs showing:
- Tool call detection process
- JSON parsing attempts
- Validation results
- Error details

### Debug Logs Example

```
2024-12-21 10:30:00 - rkllama.format_utils - DEBUG - Searching tool calls in <tool_call> blocks: extract_tool_calls
2024-12-21 10:30:00 - rkllama.format_utils - DEBUG - Searching tools with generic method: get_tool_calls_generic
2024-12-21 10:30:00 - rkllama.server_utils - DEBUG - Tool calls detected: [{'function': {'name': 'get_weather', 'arguments': {'location': 'Paris'}}}]
```

## Troubleshooting

### Common Error Messages

| Error | Cause | Solution |
|-------|-------|----------|
| `"No tools called"` | Model didn't use any tools | Improve prompt or tool descriptions |
| `"Invalid JSON in tool call"` | Malformed JSON | Check model output, try different model |
| `"Missing required field: X"` | Tool call missing required parameter | Verify tool definition and model output |
| `"Tool call detection failed"` | Unable to parse tool calls | Enable debug mode for detailed logs |

### Tips for Success

1. **Start simple**: Begin with one tool and basic parameters
2. **Test incrementally**: Add complexity gradually
3. **Use debug mode**: Enable logging to see what's happening
4. **Check model compatibility**: Qwen models work best
5. **Validate responses**: Always check for `tool_calls` in responses

## Integration Examples

### Python Client

```python
import requests

def call_with_tools(prompt, tools):
    response = requests.post('http://localhost:8080/api/chat', json={
        'model': 'qwen2.5:3b',
        'messages': [{'role': 'user', 'content': prompt}],
        'tools': tools,
        'stream': False
    })
    
    data = response.json()
    if 'tool_calls' in data.get('message', {}):
        return data['message']['tool_calls']
    return None

# Example usage
weather_tool = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather information",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"}
            },
            "required": ["location"]
        }
    }
}

tools_called = call_with_tools("What's the weather in Tokyo?", [weather_tool])
if tools_called:
    print("Tools called:", tools_called)
```

### Node.js Client

```javascript
const axios = require('axios');

async function callWithTools(prompt, tools) {
    try {
        const response = await axios.post('http://localhost:8080/api/chat', {
            model: 'qwen2.5:3b',
            messages: [{role: 'user', content: prompt}],
            tools: tools,
            stream: false
        });
        
        if (response.data.message?.tool_calls) {
            return response.data.message.tool_calls;
        }
        return null;
    } catch (error) {
        console.error('Error:', error.response?.data || error.message);
        return null;
    }
}

// Example usage
const weatherTool = {
    type: "function",
    function: {
        name: "get_weather",
        description: "Get weather information",
        parameters: {
            type: "object",
            properties: {
                location: {type: "string"}
            },
            required: ["location"]
        }
    }
};

callWithTools("What's the weather in Tokyo?", [weatherTool])
    .then(tools => console.log('Tools called:', tools));
```

## Summary

RKLLama's tool calling system provides:

- ✅ **Full Ollama compatibility**
- ✅ **Multiple model format support**
- ✅ **Robust JSON parsing**
- ✅ **Streaming support**
- ✅ **Comprehensive error handling**
- ✅ **Production-ready reliability**

With zero configuration required, tool calling works out of the box with any model that can output structured JSON, making RKLLama a powerful choice for building AI applications that need to interact with external systems.
