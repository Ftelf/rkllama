import logging
import os

logger = logging.getLogger("rkllama.stt")

WHISPER = "whisper.ini"
OMNI_ASR = "omniasr.txt"
    
def generate_transcription(model_runtime,model_path,file,language) -> str:
    """Returns the text. file is the content of an audio file. language is the language of the audio,
    and only a Whisper model uses it."""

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

    if model_type != WHISPER:
        raise ValueError(f"Not a Whisper model, it cannot translate: {model_path}")

    from .models.audio.whisper import WhisperSTTModelRKNN
    model = WhisperSTTModelRKNN(model_runtime,model_path)

    translation = model.get_translation(file,language)
    logger.debug(f"Returned translation = {translation}")

    return translation


def check_stt_model_type(model_path: str) -> str:
    """Returns WHISPER if the folder has that file. Every other folder counts as OMNI_ASR, also without
    an omniasr.txt. Raises NotADirectoryError if model_path is not a folder."""
    if not os.path.isdir(model_path):
        raise NotADirectoryError(f"Not a model directory: {model_path}")

    if os.path.isfile(os.path.join(model_path, WHISPER)):
        return WHISPER
    else:    
        return OMNI_ASR


def whisper_language(value):
    """The Whisper code of a language code ("fr"), a language tag ("fr-CA") or an English language name
    ("French"), in any letter case. None if Whisper does not know the language."""
    from transformers.models.whisper.tokenization_whisper import LANGUAGES, TO_LANGUAGE_CODE

    name = value.strip().lower()
    code = TO_LANGUAGE_CODE.get(name) or name.split("-")[0]
    # Whisper has only the old code of Javanese, and one code for Norwegian and its form Bokmål
    code = {"jv": "jw", "nb": "no"}.get(code, code)
    return code if code in LANGUAGES else None
