from enum import Enum
from typing import Dict, Any, Optional, List, Union, Type, TypeVar, Generic, get_type_hints

class FieldType(Enum):
    STRING = "string"
    INTEGER = "integer"
    FLOAT = "float" 
    BOOLEAN = "boolean"
    LIST = "list"
    PATH = "path"

T = TypeVar('T')

class ConfigField(Generic[T]):
    def __init__(
        self, 
        field_type: FieldType,
        default: T, 
        description: str = "",
        min_value: Optional[Union[int, float]] = None,
        max_value: Optional[Union[int, float]] = None,
        options: Optional[List[Any]] = None,
        item_type: Optional[FieldType] = None,
        required: bool = False
    ):
        self.field_type = field_type
        self.default = default
        self.description = description
        self.min_value = min_value
        self.max_value = max_value
        self.options = options
        self.item_type = item_type
        self.required = required
        
    def validate(self, value: Any) -> T:
        """Convert a value to the type of the field and check its range and options. None gives the
        default, which is not converted or checked.

        Raises ValueError for a text that does not convert, for a value outside the range or the
        options, and for None in a required field."""
        if value is None:
            if self.required:
                raise ValueError(f"Field is required but value is None")
            return self.default
            
        converted_value = self._convert_value(value)
            
        if self.field_type in [FieldType.INTEGER, FieldType.FLOAT]:
            if self.min_value is not None and converted_value < self.min_value:
                raise ValueError(f"Value {converted_value} is less than minimum {self.min_value}")
            if self.max_value is not None and converted_value > self.max_value:
                raise ValueError(f"Value {converted_value} is greater than maximum {self.max_value}")
                
        if self.options is not None and converted_value not in self.options:
            raise ValueError(f"Value {converted_value} is not in allowed options: {self.options}")
            
        return converted_value
        
    def _convert_value(self, value: Any) -> T:
        try:
            if self.field_type == FieldType.STRING:
                return str(value)
            elif self.field_type == FieldType.INTEGER:
                if isinstance(value, str):
                    return int(value)
                return int(value)
            elif self.field_type == FieldType.FLOAT:
                if isinstance(value, str):
                    return float(value)
                return float(value)
            elif self.field_type == FieldType.BOOLEAN:
                if isinstance(value, str):
                    if value.lower() in ('true', 'yes', '1', 'on', 'y'):
                        return True
                    if value.lower() in ('false', 'no', '0', 'off', 'n'):
                        return False
                    raise ValueError("not a boolean")
                return bool(value)
            elif self.field_type == FieldType.LIST:
                if isinstance(value, str):
                    items = [item.strip() for item in value.split(',') if item.strip()]
                    if self.item_type:
                        temp_field = ConfigField(self.item_type, None)
                        return [temp_field._convert_value(item) for item in items]
                    return items
                elif isinstance(value, list):
                    return value
                else:
                    raise ValueError(f"Cannot convert {value} to list")
            elif self.field_type == FieldType.PATH:
                return str(value)
            else:
                return value
        except (ValueError, TypeError, OverflowError) as e:
            raise ValueError(f"Failed to convert value {value} to {self.field_type.value}: {str(e)}")

class ConfigSectionSchema:
    def __init__(self, description: str = ""):
        self.description = description
        self.fields: Dict[str, ConfigField] = {}
        
    def add_field(self, name: str, field: ConfigField):
        self.fields[name] = field
        return self
        
    def string(self, name: str, default: str = "", description: str = "", options: List[str] = None, required: bool = False):
        self.fields[name] = ConfigField(
            FieldType.STRING, 
            default, 
            description,
            options=options,
            required=required
        )
        return self
        
    def integer(self, name: str, default: int = 0, description: str = "", min_value: int = None, 
                max_value: int = None, required: bool = False):
        self.fields[name] = ConfigField(
            FieldType.INTEGER, 
            default, 
            description,
            min_value=min_value,
            max_value=max_value,
            required=required
        )
        return self
        
    def float(self, name: str, default: float = 0.0, description: str = "", 
              min_value: float = None, max_value: float = None, required: bool = False):
        self.fields[name] = ConfigField(
            FieldType.FLOAT, 
            default, 
            description,
            min_value=min_value,
            max_value=max_value,
            required=required
        )
        return self
        
    def boolean(self, name: str, default: bool = False, description: str = "", required: bool = False):
        self.fields[name] = ConfigField(
            FieldType.BOOLEAN, 
            default, 
            description,
            required=required
        )
        return self
        
    def list(self, name: str, default: List = None, description: str = "", 
             item_type: FieldType = None, required: bool = False):
        if default is None:
            default = []
        self.fields[name] = ConfigField(
            FieldType.LIST, 
            default, 
            description,
            item_type=item_type,
            required=required
        )
        return self
    
    def path(self, name: str, default: str = "", description: str = "", required: bool = False):
        self.fields[name] = ConfigField(
            FieldType.PATH,
            default,
            description,
            required=required
        )
        return self
        
    def validate_section(self, values: Dict[str, Any]) -> Dict[str, Any]:
        """Convert and check the values with their fields, and add the default of each missing key. An
        added default is not converted. An unknown key stays unchanged. Raises ValueError for the first
        invalid value."""
        validated = {}
        
        for name, field in self.fields.items():
            validated[name] = field.default
            
        if values:
            for name, value in values.items():
                if name in self.fields:
                    try:
                        validated[name] = self.fields[name].validate(value)
                    except ValueError as e:
                        raise ValueError(f"Validation error for {name}: {str(e)}")
                else:
                    validated[name] = value
                    
        return validated

class ConfigSchema:
    def __init__(self):
        self.sections: Dict[str, ConfigSectionSchema] = {}
        
    def add_section(self, name: str, section: ConfigSectionSchema = None, description: str = ""):
        if section is None:
            section = ConfigSectionSchema(description)
        self.sections[name] = section
        return section
        
    def get_section(self, name: str) -> ConfigSectionSchema:
        return self.sections.get(name)
        
    def validate(self, config: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Apply validate_section to each section of the schema, also to a missing one. An unknown
        section stays unchanged."""
        validated = {}
        
        for section_name, section_schema in self.sections.items():
            validated[section_name] = section_schema.validate_section({})
            
        if config:
            for section_name, section_values in config.items():
                if section_name in self.sections:
                    validated[section_name] = self.sections[section_name].validate_section(section_values)
                else:
                    validated[section_name] = section_values
                    
        return validated

def create_rkllama_schema() -> ConfigSchema:
    schema = ConfigSchema()
    
    server = schema.add_section("server", description="Server configuration settings")
    server.integer("port", 8080, "Server port number", min_value=1, max_value=65535)
    server.string("host", "0.0.0.0", "Server host address")
    server.boolean("debug", False, "Enable debug mode")
    server.string("origins", "", "Web origins that can use the API besides the default ones, separated by commas, with * for any text")
    
    paths = schema.add_section("paths", description="Path configuration")
    paths.path("models", "models", "Path to model files")
    paths.path("logs", "logs", "Path to log files")
    paths.path("data", "data", "Path to data files")
    paths.path("src", "src", "Path to source files")
    paths.path("lib", "lib", "Path to library files")
    paths.path("temp", "temp", "Path to temporary files")
    paths.path("llamacpp", "", "Path to the folder with the llama-server executable")
    
    model = schema.add_section("model", description="Model configuration")
    model.string("default", "", "Default model to use")
    model.float("default_temperature", 0.5, "Default temperature for the model to use")
    model.boolean("default_enable_thinking", False, "Default Enable Thinking for the model to use")
    model.integer("default_num_ctx", 4096, "Default Context Length for the model to use")
    model.integer("default_max_new_tokens", 1024, "Default Max New Tokens for the model to use")
    model.integer("default_top_k", 7, "Default Top K for the model to use")
    model.float("default_top_p", 0.5, "Default Top P for the model to use")
    model.float("default_repeat_penalty", 1.1, "Default Repeat Penalty for the model to use")
    model.float("default_frequency_penalty", 0.0, "Default Frequency Penalty for the model to use")
    model.float("default_presence_penalty", 0.0, "Default Presence Penalty for the model to use")
    model.integer("default_mirostat", 0, "Default Mirostat for the model to use")
    model.float("default_mirostat_tau", 3, "Default Mirostat Tau for the model to use")
    model.float("default_mirostat_eta", 0.1, "Default Mirostat Eta for the model to use")
    model.integer("max_minutes_loaded_in_memory", 30, "Max minutes allowed to be load in memory a model without any activity/inference")
    model.integer("max_number_models_loaded_in_memory", 9, "Max number of RKLLM/GGUF models loaded at once, and number of NPU domains that they share (a large GGUF model can take several). Loading another one unloads the least recently used idle model, or waits while all are busy")
    model.integer("max_seconds_waiting_worker_response", 300, "Max number of seconds waiting for a worker response in an inference, for a free model slot while all loaded models are busy, or for another image request")
    model.integer("max_days_prompt_cache", 1, "Max number of days to wait before delete unused prompt cache files")
    model.integer("max_image_pixels", 89478485, "Max pixels (width x height) of one image in a request to an RKLLM vision model. 0 turns the limit off")
    model.integer("prefill_drop_kill_min_tokens", 1000, "Min prompt tokens of an RKLLM text request whose client left before the first token for its worker to be killed (the prefill cannot be aborted); the next request loads the model again. 0 turns it off")

    
    

    platform = schema.add_section("platform", description="Platform configuration")
    platform.string("processor", "rk3588", "Target processor", 
                   options=["rk3588", "rk3576"])
    
    return schema

RKLLAMA_SCHEMA = create_rkllama_schema()
