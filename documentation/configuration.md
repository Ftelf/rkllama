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

## Environment Variables

Environment variables can override settings using the format `RKLLAMA_SECTION_KEY`.

For example:
- `RKLLAMA_SERVER_PORT=9090` sets the server port to 9090
- `RKLLAMA_PATHS_MODELS=/opt/models` sets the models path

Special environment variables:
- `RKLLAMA_DEBUG=(1|true|yes|on)` enables debug mode
- `RKLLAMA_DEBUG=(0|false|no|off)` disables debug mode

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

# Get path values (resolved against app_root)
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

The configuration system automatically handles type conversion based on the schema or heuristic detection:

- `true`, `yes`, `on`, `1` → Boolean `True`
- `false`, `no`, `off`, `0` → Boolean `False`
- Numeric strings → integers or floats
- Comma-separated values → lists
- Everything else → strings

## Path Resolution

Paths are automatically resolved relative to the application root directory. The system also supports:

- Absolute paths
- Environment variable expansion (`$HOME/data`)
- User home expansion (`~/models`) 

Resolved paths are cached for performance, particularly for frequently accessed paths.
