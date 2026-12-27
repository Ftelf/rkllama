# RKLLAMA Configuration System

The RKLLAMA configuration system provides a flexible, type-safe mechanism for managing application settings from multiple sources with proper prioritization.

## Configuration Sources

Settings are loaded in order of increasing priority:

1. **Schema defaults** - Default values defined in the schema
2. **System settings** - System-wide configuration files
3. **User settings** - User-specific configuration files
4. **Project settings** - Local project configuration
5. **Environment variables** - Settings from environment variables
6. **Command-line arguments** - Highest priority settings

## Configuration Files

RKLLAMA searches for configuration files in the following locations:

### System Configuration
- `/etc/rkllama/rkllama.ini`
- `/etc/rkllama.ini`
- `/usr/local/etc/rkllama.ini`
- `<app_root>/system/rkllama.ini`

### User Configuration
- `~/.config/rkllama/rkllama.ini`
- `~/.config/rkllama.ini`
- `~/.rkllama.ini`

### Project Configuration
- `<app_root>/rkllama.ini`
- `<app_root>/config/rkllama.ini`

`<app_root>` is the folder of the Python package `rkllama.config`. This command prints it:

```bash
python -c "import rkllama.config; print(rkllama.config.config.app_root)"
```

rkllama does not create the folder `<app_root>/config` or an `rkllama.ini` at the start. Create them yourself. If you cannot write to `<app_root>`, use `~/.config/rkllama/rkllama.ini` or `/etc/rkllama/rkllama.ini`.

In Docker, `<app_root>` is inside the container, so a file there is lost when the container is created again. Mount your file, for example to `/etc/rkllama/rkllama.ini`, or set `RKLLAMA_<SECTION>_<KEY>` variables.

## Configuration Format

RKLLAMA uses standard INI format with sections and key-value pairs:

```ini
[server]
port = 8080
debug = false

[paths]
models = models
data = data
logs = logs/rkllama
```

A value is read as written. `%` has no special meaning: `models = /m/100%x` gives the path `/m/100%x`, `%%` stays `%%`, and a reference such as `%(name)s` is not replaced.

## Invalid Values

If rkllama cannot convert a value to the type of its key, it keeps the value of the source with the next lower priority. It logs a warning with the key, the invalid text and the value that it keeps. For example, if `rkllama.ini` has `port = 9999` and `RKLLAMA_SERVER_PORT` is `abc`, the port is 9999. The server still starts. A warning about a file or an environment variable goes only to the console, and not to `rkllama_server.log`, because rkllama reads these values before it opens the log file.

This rule also covers the numbers in the `[model]` section. The keys that start with `max_`, and `prefill_drop_kill_min_tokens`, `default_num_ctx`, `default_max_new_tokens`, `default_top_k` and `default_mirostat` are whole numbers. For these keys, `0.5`, `7.0` and `5m` are invalid.

## Environment Variables

Environment variables can override settings using the format `RKLLAMA_SECTION_KEY`.

For example:
- `RKLLAMA_SERVER_PORT=9090` sets the server port to 9090
- `RKLLAMA_PATHS_MODELS=/opt/models` sets the models path

Special environment variables:
- `RKLLAMA_DEBUG=(1|true|yes|on|y)` enables debug mode
- `RKLLAMA_DEBUG=(0|false|no|off|n)` disables debug mode

## Command-line Arguments

The command-line arguments of `rkllama_server` have the highest priority:

```bash
rkllama_server --port 8080 --debug --models /opt/models --processor rk3588 --llamacpp /opt/rk-llama.cpp/build/bin
```

Each argument is optional and sets one key:

| Argument | Section | Key |
|---|---|---|
| `--port <port>` | `[server]` | `port` |
| `--debug` | `[server]` | `debug` (sets it to `true`) |
| `--models <dir>` | `[paths]` | `models` |
| `--processor <rk3588 or rk3576>` | `[platform]` | `processor` |
| `--llamacpp <dir>` | `[paths]` | `llamacpp` (the folder with the `llama-server` executable) |

There is no argument for the other keys. Set them with an environment variable `RKLLAMA_<SECTION>_<KEY>` (see "Environment Variables") or in a configuration file.

## Using the Configuration API

### Basic Usage

```python
from rkllama import config

# Get values with automatic type inference
port = config.get("server", "port")
debug = config.get("server", "debug")

# Get values with explicit types
port = config.get("server", "port", 8080, as_type=int)
debug = config.get("server", "debug", False, as_type=bool)

# Get path values as absolute paths (see "Path Resolution")
models_dir = config.get_path("models")

# Set values
config.set("server", "port", 9090)
config.set("logging", "level", "DEBUG")
```

### Displaying and Saving Configuration

```python
# Display current configuration
config.display()

# Validate configuration
if not config.validate():
    print("Configuration validation failed!")

# Save to project configuration file
config.save_to_project_ini()
```

### Reloading Configuration

```python
# Reload configuration from all sources
config.reload_config()
```

## Type Conversion

A key of the schema (`config_schema.py`) has a fixed type. For a boolean key, `true`, `yes`, `on`, `1` and `y` mean `True`, and `false`, `no`, `off`, `0` and `n` mean `False`. Upper and lower case do not matter. Any other text is invalid (see "Invalid Values"). A path is always text, also if it is a number or has a comma.

For any other key, the text decides the type:

- `true`, `yes`, `on`, `1` → Boolean `True`
- `false`, `no`, `off`, `0` → Boolean `False`
- Numeric strings → integers or floats
- Comma-separated values → lists
- Everything else → strings

## Path Resolution

The start folder of a relative path depends on its source:

| Source | Start folder |
|---|---|
| `--models` and `--llamacpp` | The working directory of `rkllama_server` |
| Configuration file | `<app_root>`, not the folder of the file |
| Environment variable `RKLLAMA_PATHS_<KEY>` | `<app_root>` |
| Schema default, for example `models` | `<app_root>` |

"Project Configuration" explains `<app_root>`. An empty `--models` or `--llamacpp` has no effect: the value of the source with the next lower priority stays.

For all sources, `~/models` starts in the home directory, and an environment variable such as `$HOME/data` is replaced. A path that starts with `/` is used as written.

At each start, the server logs the full path of the models folder: `Models folder: /opt/models`.

Resolved paths are cached for performance, particularly for frequently accessed paths.
