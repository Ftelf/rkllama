import numpy as np
import os
import re
import soundfile as sf
from rknnlite.api.rknn_lite import RKNNLite
import configparser
import json
import io
import logging
import time

from .audio_format import convert_wav_to_bytes
from .model_files import loaded_model, read_file


logger = logging.getLogger("rkllama.audio.mms_tts")

class MMSTTSModelRKNN:
    """MMS-TTS with the encoder and the decoder on the NPU. The token ids and the attention follow
    rknn_model_zoo, examples/mms_tts/python/mms_tts.py. model_runtime maps the path of each model file to
    its loaded model."""

    def __init__(
        self,
        model_runtime: dict,
        model_path: str,
    ):

        self.encoder_rknn = loaded_model(model_runtime, os.path.join(model_path, "encoder"), ".rknn")
        self.decoder_rknn = loaded_model(model_runtime, os.path.join(model_path, "decoder"), ".rknn")

        self.vocab = read_file(os.path.join(model_path, "mms_tts.json"), self.load_vocab)

        self.load_inputs_outputs_from_rknn_models()
    

    def load_vocab(self, file):
        vocab = json.load(file)
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError("no vocabulary")
        return vocab

    def load_inputs_outputs_from_rknn_models(self):
        """Set max_length, the number of token ids that the encoder takes, and the tensor names of the
        decoder."""

        encoder_runtime = self.encoder_rknn.rknn_runtime
        n_input_encoder, n_output_encoder = encoder_runtime.get_in_out_num()

        decoder_runtime = self.decoder_rknn.rknn_runtime
        n_input_decoder, n_output_decoder = decoder_runtime.get_in_out_num()

        self.decoder_rknn_order_inputs_names = [ decoder_runtime.get_tensor_attr(i, is_output=False).name.decode("utf-8") for i in range(n_input_decoder) ]
        self.decoder_rknn_order_output_names = [ decoder_runtime.get_tensor_attr(i, is_output=True).name.decode("utf-8") for i in range(n_output_decoder) ]

        self.max_length = encoder_runtime.get_tensor_attr(0, is_output=False).dims[1]


    def release_rknn_models(self):
        self.encoder_rknn.release()
        self.decoder_rknn.release()
        
    def run_encoder(self,input_ids_array, attention_mask_array):
        log_duration, input_padding_mask, prior_means, prior_log_variances = self.encoder_rknn.inference(inputs=[input_ids_array, attention_mask_array])
        
        return log_duration, input_padding_mask, prior_means, prior_log_variances

    def run_decoder(self, attn, output_padding_mask, prior_means, prior_log_variances):
        waveform  = self.decoder_rknn.inference(inputs=[attn, output_padding_mask, prior_means, prior_log_variances])[0]
        
        return waveform

    def token_ids(self, text):
        ids = [0]
        for char in text.lower():
            char = " " if char.isspace() else char
            if char in self.vocab:
                ids += [int(self.vocab[char]), 0]
        return ids

    def speak(self, text, speed):
        """Returns the audio of the text as a list of arrays. Cuts a text in two (best_cut) if it does not
        fit into the max_length ids of the encoder or into the max_length * 2 output frames of the
        decoder."""
        ids = self.token_ids(text)
        if len(ids) == 1:
            return []
        if len(ids) <= self.max_length:
            padding = [0] * (self.max_length - len(ids))
            encoder_start = time.time()
            log_duration, input_padding_mask, prior_means, prior_log_variances = self.run_encoder(
                np.array([ids + padding]), np.array([[1] * len(ids) + padding]))
            logger.debug(f"Encoder time: {(time.time() - encoder_start):.2f}s")

            max_frames = self.max_length * 2
            durations = np.ceil(np.exp(log_duration) * input_padding_mask / speed).astype(int).ravel()
            frames = durations.sum()
            if frames <= max_frames:
                attn = np.zeros((1, 1, max_frames, self.max_length), np.float32)
                attn[0, 0, np.arange(frames), np.repeat(np.arange(self.max_length), durations)] = 1
                output_padding_mask = (np.arange(max_frames) < frames).astype(np.float32)[None, None]

                decoder_start = time.time()
                waveform = self.run_decoder(attn, output_padding_mask, prior_means, prior_log_variances)
                logger.debug(f"Decoder time: {(time.time() - decoder_start):.2f}s")
                # 256 audio samples for each output frame: the product of the default upsample_rates in
                # VitsConfig of transformers
                # A copy, so that the next run cannot change it if the runtime uses its buffer again
                return [np.array(waveform[0][:frames * 256])]
        cut = best_cut(text)
        parts = [part for part in (text[:cut], text[cut:]) if part.strip()]
        return [audio for part in parts for audio in self.speak(part, speed)]

    def generate_speech(self, input,voice = None,response_format = None,stream_format = None,speed = None) -> tuple[bytes, str]:
        """Returns the audio bytes and their media type. response_format is required, although its
        default is None. speed is the speaking_rate of VitsModel in transformers: each id gets at least
        one frame, so a high speed is weaker than asked. voice and stream_format are not used."""
        dropped = sum(char.isalnum() and char not in self.vocab for char in input.lower())
        if dropped:
            logger.warning(f"{dropped} letters or digits of the text are not in the vocabulary of the model and are not spoken")

        pieces = self.speak(input, speed or 1)
        if not pieces:
            raise ValueError("No character of the text is in the vocabulary of the model")

        wav_data = io.BytesIO()
        sf.write(file=wav_data, data=np.concatenate(pieces), samplerate=16000, format="WAV")

        return convert_wav_to_bytes(wav_data, response_format)


def best_cut(text):
    """The end of a sentence or of a line, else the end of a space, else the middle. If there are more, the
    one next to the middle of the text."""
    for pattern in (r"[.!?\u2026]\s+|[\u3002\uff01\uff1f\n]", r"\s+", ""):
        cuts = [match.end() for match in re.finditer(pattern, text) if 0 < match.end() < len(text)]
        if cuts:
            return min(cuts, key=lambda cut: abs(cut - len(text) // 2))
    raise ValueError("One character of the text does not fit into the model")
