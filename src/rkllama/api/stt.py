import logging
import os

logger = logging.getLogger("rkllama.stt")

WHISPER = "whisper.ini"
OMNI_ASR = "omniasr.txt"
    
def generate_transcription(model_runtime,model_path,file,language) -> str:
    """
    Generate a transcription
    
    model_path (str): Path of the stt model
    file (file): Audio file to trancribe
    language: Language of the text

    Returns:
        str: Transcription text
    """

    model_type = check_stt_model_type(model_path)    
    logger.debug(f"Detected STT model = {model_type}")

    if model_type == WHISPER:
        from .models.audio.whisper import WhisperSTTModelRKNN
        model = WhisperSTTModelRKNN(model_runtime,model_path)
    else:
        from .models.audio.omniasr import OmniCtcSTTModelRKNN
        model = OmniCtcSTTModelRKNN(model_runtime,model_path)

    transcription = model.get_transcription(file,language)
    logger.debug(f"Returned transcription = {transcription}")

    return transcription


def generate_translation(model_runtime,model_path,file,language) -> str:
    model_type = check_stt_model_type(model_path)    
    logger.debug(f"Detected STT model = {model_type}")

    if model_type == WHISPER:
        from .models.audio.whisper import WhisperSTTModelRKNN
        model = WhisperSTTModelRKNN(model_path)

    translation = model.get_translation(file,language)
    logger.debug(f"Returned translation = {translation}")

    return translation


def check_stt_model_type(model_path: str) -> str:
    """
    Check the STT model type.

    Returns:
        Type of the STT model

    """
    if not os.path.isdir(model_path):
        raise NotADirectoryError(f"Not a model directory: {model_path}")

    if os.path.isfile(os.path.join(model_path, WHISPER)):
        return WHISPER
    else:    
        return OMNI_ASR