import os


def loaded_model(model_runtime, folder, extension):
    """The loaded model of the first file with this extension directly in the folder. model_runtime maps
    the path of each model file to its loaded model, and its order is arbitrary."""
    for path, model in model_runtime.items():
        if os.path.dirname(path) == folder and path.endswith(extension):
            return model
    raise FileNotFoundError(f"No {extension} file in {folder}")


def read_file(path, parse):
    """parse(file) for the open text file. Each error names the path."""
    try:
        with open(path, encoding="utf-8") as file:
            return parse(file)
    except Exception as e:
        # No repr: the one of a UnicodeDecodeError has the content of the file
        raise ValueError(f"Cannot read {path}: {type(e).__name__}: {e}") from e
