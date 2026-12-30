import logging
import os

logger = logging.getLogger("rkllama.tts")

PIPER = "piper.json"
MMS_TTS = "mms_tts.json"
    

def generate_speech(model_runtime, model_path,input,voice,response_format,stream_format,speed) -> bytes:
    """Returns the tuple (audio bytes, media type), not only bytes."""

    model_type = check_tts_model_type(model_path)    
    logger.debug(f"Detected TTS model = {model_type}")

    if model_type == PIPER:
        from .models.audio.piper import PiperVoiceRKNN
        model = PiperVoiceRKNN.load(model_runtime = model_runtime, model_path= model_path)
    elif model_type == MMS_TTS:   
        from .models.audio.mms_tts import MMSTTSModelRKNN
        model = MMSTTSModelRKNN(model_runtime = model_runtime, model_path=model_path)
   
    logger.debug(f"Generating speech for model {model_type} for text = {input}")
    speech = model.generate_speech(input,voice,response_format,stream_format,speed)

    return speech


def check_tts_model_type(model_path: str) -> str:
    """Returns MMS_TTS if the folder has that file, else PIPER if it has that one."""
    for name in (MMS_TTS, PIPER):
        if os.path.isfile(os.path.join(model_path, name)):
            return name
    raise FileNotFoundError(f"No {PIPER} and no {MMS_TTS} in {model_path}")
    