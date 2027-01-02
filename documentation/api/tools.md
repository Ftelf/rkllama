# Tool Calling Guide - RKLLama

RKLLama provides comprehensive tool/function calling capabilities with full Ollama API compatibility. This guide covers everything you need to know about using tools with RKLLama.

## Overview

Tool calling allows your language models to interact with external functions and APIs in a structured way. RKLLama's implementation supports:

- **Multiple LLM formats** (Qwen JSON, Qwen3.5 XML, Llama 3.2+, others)
- **Ollama API compatibility** 
- **Streaming and non-streaming modes**
- **The rules of Ollama for the place and the form of a call**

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
  "prompt_eval_cached_count": 0,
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
| **Qwen 2.5+** | `<tool_call></tool_call>` tags | Chat template | ✅ Native |
| **Qwen3.5** | `<tool_call>` with `<function=...>` XML | Answer parser `qwen3.5` | ✅ Native |
| **Granite 4.2** | `<tool_call>` with `<function=...>` XML | Chat template | ✅ Native |
| **Llama 3.2+** | JSON object without a tag | Chat template | ⚠️ No text before the call. A second call can be text |
| **Other LLMs** | JSON object without a tag | Chat template | ⚠️ As Llama 3.2. Calls in tags that rkllama does not know, for example those of Gemma 4, stay text (see `ollama-compatibility.md`, "Answer parsers") |

"Chat template" means that the model has no answer parser. "Models without an Answer Parser" has the rules.

### Qwen Models (Recommended)

Qwen models use built-in tool calling with `<tool_call>` tags:

```
<tool_call>
{"name": "get_weather", "arguments": {"location": "Tokyo"}}
</tool_call>
```

### Answer Parser of a Model

As in Ollama, a model can have its own parser for the thinking and the tool calls. rkllama has the parser `qwen3.5`, also under the names `qwen4` and `ornith`. The line `PARSER=qwen3.5` in the Modelfile selects it. Without this line, rkllama selects it from `tokenizer/config.json` of the model. If this file is missing, add the line. `ollama-compatibility.md`, "Answer parsers", has the details and the differences from Ollama.

With the parser `qwen3.5`:

- A call is found at any place in the answer, with and without a stream. The text around the calls is the `content`. In a stream, it goes out at once, and each call is one chunk.
- A call also counts if the model wrote no `</think>` before it. So a complete call that the model only drafts in its thinking is a real call.
- A closed call that cannot be parsed, also a call in JSON form, is an error if the request has `tools`: **HTTP 500**, or an error line if the stream has started. Without `tools`, it is text in the `content`, as the model wrote it.
- An unfinished call at the end of the answer is not sent. The server log says so.
- `null` is a JSON `null`, and a parameter with `boolean` as its only type that is not `true` or `false` is `false`.

"Models without an Answer Parser" does not hold for a model with a parser. The other sections of this page hold for each model.

### Tools in the Prompt of Qwen3.5

For Qwen3.5, Qwen3.6 and Qwen3-Next, rkllama writes the tools and the earlier calls into the prompt as Ollama does, not with the chat template. The line `RENDERER=none` in the Modelfile goes back to the chat template. A tool or a call with a field of a wrong type answers **HTTP 400** with the name of the field. `ollama-compatibility.md`, "Prompt of Qwen3.5 (renderer)", has the details and the differences from Ollama.

### Qwen3.5 and Granite 4.2 Models (XML form)

These models write the call as XML inside the `<tool_call>` tags:

```
<tool_call>
<function=get_weather>
<parameter=city>
Paris
</parameter>
</function>
</tool_call>
```

RKLLama returns this as a `tool_calls` entry:
`{"id": "call_9b1c4e7a", "function": {"index": 0, "name": "get_weather", "arguments": {"city": "Paris"}}}`.

The type of each value comes from the JSON schema of the tool in the request. `null` is a JSON `null` for each type. A parameter with `boolean` as its only type that is not `true` or `false` is `false`. Any other value that does not fit its type, and a value without a schema, is a string. `ollama-compatibility.md`, "Answer parsers", has the details.

### Llama 3.2+ Models

These models output JSON directly:

```json
{"name": "get_weather", "parameters": {"location": "Tokyo"}}
```

### Models without an Answer Parser

This section is about `.rkllm` models without an answer parser. rkllama finds the calls as Ollama v0.40.26 does (`tools/tools.go`), with and without a stream. The chat template of the model decides the form of a call:

1. The template has `<function=`: the XML form. rkllama reads the answer with the call code of the parser `qwen3.5`. So the text around the calls is the content, and a closed call that cannot be parsed is an error. This includes a call in JSON form.
2. Else, the template has `<tool_call>`: a JSON call after this tag. The tag can be at any place in the answer.
3. Else: a JSON object without a tag. It counts only if the answer starts with it. White space before it is allowed.

A request without `tools` gets no calls, and the answer is not changed.

For the JSON forms (2 and 3), these rules decide what a call is:

- The first name of a declared tool in the text is the name of the call, in the same letter case. If two names start at the same place, the longer one counts. The name does not need to be in the field `name`, and it can be a part of a longer word.
- The first complete JSON object holds the arguments. If it has the key `name`, they are its `arguments` or its `parameters`. An object with `name` but without usable arguments gives no call. Without the key `name`, the arguments are the object under the name of the tool. If there is none, the search goes on in the nested objects. If no object has a place for arguments, the first object itself is the arguments.
- The arguments are a JSON object, or a string that holds one. The client of `/api/chat` always gets an object. With `null`, a list, a number or another text there is no call.
- An object with `NaN`, with `Infinity`, or with a number that is too large, for example `1e999`, is no call.
- Other keys of the object, for example `id` or `index`, are not sent.

These rules decide what is sent as content:

- With the tag, the text before the first tag is the content. The text after the first tag is not sent, also if it holds no call that rkllama can use. The next calls in it count, with or without a tag of their own.
- With the tag, after an object with `name` but without usable arguments, rkllama finds no later call. If the first call names an unknown tool and a later one names a declared tool, the declared tool gets the arguments of the first call. The calls after it can be lost. Ollama does the same.
- Without the tag, an answer that does not start with `{` is all content. An object that is no call is content too.
- Without the tag, each call after the first depends on the tokens of the model, as in Ollama. If the last two braces of the later call come in one token, for example `"}}` of Llama 3.2, rkllama finds it. If they come in two tokens, it goes out as text, together with the closing brace of the call before it. After a call that went out as text, the rest of the answer is text too.
- Without the tag, a text after the last call is not sent. If this text has nested braces, for example `{"a": {"b": 1}}`, it can go out as text in the same way.
- If rkllama does not send a text after the last call, or a part of a tag at the end, the server log has a line at INFO with the number of characters. The line does not hold the text. A text between two calls is not sent and not in the log.

A tool with a short name that is also a part of the JSON keys, for example `name` or `arg`, gives wrong calls. Give each tool a longer name.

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

rkllama gives the arguments to the chat template as an object, as Ollama does. Arguments that are neither a JSON object nor a string that holds one answer **HTTP 400** `invalid tool call arguments`, before the model loads. Ollama refuses an object that is not in a string. It reads an empty string or one with only white space as `{}`, and it accepts the string `"null"`, see [issue #578](https://github.com/Ftelf/rkllama/issues/578).

### Streaming Tool Calls

This section is about `.rkllm` models, with and without an answer parser.

- rkllama sends text at once if it cannot be a part of a call. It holds only the text that can still become a tag or a call.
- Each complete call goes out as `tool_calls`, also after a long text. The `content` of this chunk is empty, unless the same piece of the answer also has text. Calls that are complete in the same piece of the answer share one chunk.
- The final chunk has the `done_reason` `"stop"`, as in Ollama. On `/v1/chat/completions`, the `finish_reason` is `tool_calls`. If the token limit cut the answer, both are `length`.
- After a timeout or a worker error, the held text is not sent. If nothing was sent before, the answer is an HTTP error. Else the stream ends with an error line.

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

### Tool Calls with Thinking

With thinking on (`think` / `enable_thinking` in the request, `true` or a level such as `"high"`, a `/v1` reasoning effort that turns thinking on, `ENABLE_THINKING` in the Modelfile, or, with none of these, a model that can think; see `ollama-compatibility.md`, "Thinking"), the thinking text is split from the answer as Ollama does, and calls are searched only in the answer, streamed or not:

- For a model without an answer parser, the thinking starts when the rendered prompt ends with `<think>`, or when the model writes `<think>` before any other text. With the parser `qwen3.5`, the answer starts as thinking, except if it continues a last message from the assistant (see `ollama-compatibility.md`, "Prompt of Qwen3.5 (renderer)"). The text of the thinking is in `message.thinking` (`reasoning` on `/v1/chat/completions`), not in `content`, and its `<think>` and `</think>` tags are not sent. Without an answer parser, a model that writes no `<think>` after a prompt that does not end with it gives no thinking: its whole text is the answer. The field is left out when there is no thinking.
- For a model without an answer parser, a call the model only drafts inside `<think>` is not a call: no `tool_calls`, `done_reason: "stop"`, or `length` if the token limit cut the answer.
- An answer whose thinking started and that ends without `</think>` (for example cut by the token limit while thinking, with the end reason `length`) is all thinking and has no calls. With the parser `qwen3.5`, a `<tool_call>` tag also ends the thinking.
- A tool-call answer keeps its thinking in `message.thinking`. Its `content` follows the rules of "Models without an Answer Parser" or of the answer parser.
- With streaming, the thinking is sent in `thinking` chunks as it arrives, before the tool chunk.
- A client that sends an assistant message back with its `thinking` keeps that reasoning in the prompt: rkllama passes it to the chat template as `reasoning_content`. The renderer of Qwen3.5 reads `thinking` itself and writes it for the turns of a tool loop.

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

RKLLama does not repair the JSON. A call with single quotes or with keys without quotes is not a call.

**Solution**: Try a different model.

#### 3. Missing Required Parameters
**Problem**: The arguments of a tool call do not have a required parameter.

RKLLama does not check the arguments against the `parameters` of the tool, and there is no error.

**Solution**: Check the arguments in your client before you run the tool.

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
- **Llama 3.2+**: Finds one call for each answer, a second one not always, see "Models without an Answer Parser"
- **Other models**: May work but require more specific prompting

## Debugging

### Enable Debug Mode

For detailed tool calling logs:

```bash
rkllama_server --debug
```

The log then has the prompt with the tools, and each request. A line at INFO, also without this mode, says that a part of the answer was not sent:

```
request 1f2e3d4c: the answer of model qwen2.5:3b ends with text in or after a tool call that is not usable (57 characters), which is not sent
```

## Troubleshooting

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

- ✅ **The behavior of Ollama v0.40.26, with the differences in `ollama-compatibility.md`**
- ✅ **Multiple model format support**
- ✅ **Streaming support**
- ✅ **Comprehensive error handling**
- ✅ **Production-ready reliability**

With zero configuration required, tool calling works with each model that writes its calls in the form that its chat template selects (see "Models without an Answer Parser"), making RKLLama a powerful choice for building AI applications that need to interact with external systems.
