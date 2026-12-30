def load_rknn_file(runtime, path):
    """Load an .rknn file into the RKNNLite object ``runtime``. Raises RuntimeError with the file and the
    step that failed. RKNNLite prints the reason and returns -1."""
    if runtime.load_rknn(path) != 0:
        raise RuntimeError(f"Cannot read the RKNN model {path} (load_rknn failed)")
    if runtime.init_runtime() != 0:
        raise RuntimeError(f"Cannot load the RKNN model {path} into the NPU (init_runtime failed)")
