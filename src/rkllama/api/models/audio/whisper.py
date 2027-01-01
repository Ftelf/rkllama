import numpy as np
import itertools
import logging
import os
import whisper
import time
import configparser
import ast
from transformers import WhisperTokenizerFast
from rknnlite.api import RKNNLite

from ...audio_input import load_mono
from .model_files import loaded_model

logger = logging.getLogger("rkllama.audio.whisper")

# The first length is the window of Whisper. The others are for audio with too many tokens for the decoder
PIECE_SECONDS = (30, 15, 7.5, 3.75)


def piece_length(samples, sample_rate, max_seconds):
    """The length of the first piece of samples, by the rule of Ollama (mlxrunner/model/audio/audio.go,
    Split): the fewest pieces of at most max_seconds, each cut at the quietest point near an even share.
    Ollama always looks 2 seconds to each side, here it is less for a max_seconds under 8."""
    longest = int(max_seconds * sample_rate)
    pieces = -(-len(samples) // longest)
    if pieces <= 1:
        return len(samples)

    share = len(samples) // pieces
    span = min(2 * sample_rate, longest // 4)
    # The rest must fit into the other pieces
    low = max(share - span, len(samples) - (pieces - 1) * longest)
    high = min(share + span, longest)
    return low + quietest_point(samples[low:high], sample_rate // 10)


def quietest_point(samples, window):
    """The center of the window with the lowest energy, the latest one on a tie."""
    if len(samples) <= window:
        return len(samples) // 2

    squares = np.square(samples, dtype=np.float64)
    energy = np.cumsum(np.concatenate((squares[:window], squares[window:] - squares[:-window])))[window - 1:]
    return len(energy) - 1 - int(np.argmin(energy[::-1])) + window // 2


class WhisperSTTModelRKNN:
    """Whisper with three models on the NPU: the encoder, a decoder for the first step and a decoder
    with past for the next steps. whisper.ini gives the start and end token ids.
    model_runtime maps the path of each model file to its loaded model."""

    def __init__(
        self,
        model_runtime: dict,
        model_path: str,
    ):

        self.encoder_rknn = loaded_model(model_runtime, os.path.join(model_path, "encoder"), ".rknn")
        self.decoder_rknn = loaded_model(model_runtime, os.path.join(model_path, "decoder"), ".rknn")
        self.decoder_with_past_rknn = loaded_model(model_runtime, os.path.join(model_path, "decoder_with_past"), ".rknn")

        self.tokenizer = WhisperTokenizerFast.from_pretrained(os.path.join(model_path, "tokenizer"))

        self.configuration = configparser.ConfigParser()
        self.configuration.read(os.path.join(model_path, "whisper.ini"))
    
        self.load_inputs_outputs_from_rknn_models()


    def load_inputs_outputs_from_rknn_models(self):
        """Set the tensor names of both decoders, n_mel (the mel bins that the encoder takes) and
        max_past, the longest past that the decoder with past accepts."""

        encoder_runtime = self.encoder_rknn.rknn_runtime
        n_input_encoder, n_output_encoder = encoder_runtime.get_in_out_num()

        decoder_runtime = self.decoder_rknn.rknn_runtime
        n_input_decoder, n_output_decoder = decoder_runtime.get_in_out_num()

        decoder_with_past_runtime = self.decoder_with_past_rknn.rknn_runtime
        n_input_decoder_with_past, n_output_decoder_with_past = decoder_with_past_runtime.get_in_out_num()

        self.decoder_rknn_order_inputs_names = [ decoder_runtime.get_tensor_attr(i, is_output=False).name.decode("utf-8") for i in range(n_input_decoder) ]
        self.decoder_rknn_order_output_names = [ decoder_runtime.get_tensor_attr(i, is_output=True).name.decode("utf-8") for i in range(n_output_decoder) ]

        self.decoder_with_past_rknn_order_inputs_names = [ decoder_with_past_runtime.get_tensor_attr(i, is_output=False).name.decode("utf-8") for i in range(n_input_decoder_with_past) ]
        self.decoder_with_past_rknn_order_output_names = [ decoder_with_past_runtime.get_tensor_attr(i, is_output=True).name.decode("utf-8") for i in range(n_output_decoder_with_past) ]

        self.n_mel = encoder_runtime.get_tensor_attr(0, is_output=False).dims[1]

        # Read before the first run of the loaded model, because after a run the runtime may report the length
        # of the last past. Input 1 is a past in its NHWC order: batch, past length, size of a head, heads
        if not hasattr(self.decoder_with_past_rknn, "max_past"):
            self.decoder_with_past_rknn.max_past = decoder_with_past_runtime.get_tensor_attr(1, is_output=False).dims[1]
        self.max_past = self.decoder_with_past_rknn.max_past



    def nchw_to_nhwc(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 4:
            return x

        return np.transpose(x, (0, 2, 3, 1))

    
    
    def decode_tokens(self, tokens):

        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        
        return text
        

    def remove_pad_from_tensor_dim3(self, tensor, num3):
        orig_shape = tensor.shape

        if num3 > orig_shape[2]:
            raise ValueError("num3 must be <= original third dimension")
        fixed = tensor[:,:, :num3, :]
        return fixed


    def remove_pad_from_tensor_dim2(self, tensor, num2):
        orig_shape = tensor.shape

        if num2 > orig_shape[1]:
            raise ValueError("num2 must be <= original second dimension")

        fixed = tensor[:, :num2, :]

        return fixed


    def init_past(self, instructions, decoder_rknn, hidden_states):
        """Run the decoder without past on the instructions. Returns the logits and the past without
        the padding. The decoder takes 5 token ids, so more instructions raise ValueError."""
        
        input_ids = np.array([instructions], dtype=np.int64)

        padded_z = np.zeros((input_ids.shape[0], 5), dtype=np.float32)
        padded_z[:, :input_ids.shape[1]] = input_ids
        
        decoder_start = time.time()
        decoder_output = decoder_rknn.inference(inputs=[padded_z, hidden_states], data_format="nchw")
        logger.debug(f"Decoder time: {(time.time() - decoder_start):.2f}s")
        
        logits = self.remove_pad_from_tensor_dim2(decoder_output[0],input_ids.shape[1])

        past = {}
        for i,output in enumerate(self.decoder_rknn_order_output_names):
            if output.startswith("present."):
                new_past_key_name = output.replace('present', 'past_key_values')
                if "decoder" in output:
                    past[new_past_key_name] = self.remove_pad_from_tensor_dim3(decoder_output[i],input_ids.shape[1])
                else:
                    past[new_past_key_name] = decoder_output[i]
        return logits, past
        

    def transcribe(self, instructions, wav_file):
        """Returns the text of wav_file, the content of an audio file. If a piece reaches max_past before
        the end token, the audio from the start of that piece is cut into shorter pieces. If the piece is
        already too short for that, its text stays, with a warning, and the next piece can be long again,
        because such a piece is usually a model that repeats itself, and not fast speech."""

        sample_rate = int(self.configuration["DEFAULT"]["SAMPLE_RATE"])
        # One NaN sample makes the complete mel spectrogram of its piece NaN
        samples = np.clip(np.nan_to_num(load_mono(wav_file, sample_rate)), -1.0, 1.0)

        all_tokens = []
        start = 0
        max_seconds = PIECE_SECONDS[0]
        while start < len(samples):
            end = start + piece_length(samples[start:], sample_rate, max_seconds)
            logger.debug(f"Piece from {start / sample_rate:.2f}s to {end / sample_rate:.2f}s")

            audio = whisper.pad_or_trim(samples[start:end])
            mel = whisper.log_mel_spectrogram(audio, n_mels = self.n_mel)
            arr_expanded = np.expand_dims(mel.numpy(), axis=0)
            
            encoder_start = time.time()
            hidden_states = self.encoder_rknn.inference(inputs=[arr_expanded], data_format="nchw")[0]
            logger.debug(f"Encoder time: {(time.time() - encoder_start):.2f}s")

            logits, past = self.init_past(instructions, self.decoder_rknn, hidden_states)

            tokens = []
            at_limit = False
            for step in itertools.count():
                logger.debug(f"Current loop by decoder with past ={step}")
                
                next_token = int(np.argmax(logits[0, -1]))
                logger.debug(f"Generated token = {next_token}")
                

                if next_token == int(self.configuration["DEFAULT"]["EOS_TOKEN_ID"]):
                    break

                tokens.append(next_token)

                # The next run would get a past of the instructions and of all tokens before next_token
                at_limit = len(instructions) + step > self.max_past
                if at_limit:
                    break

                input_ids = np.array([[next_token]], dtype=np.int64)
                inputs = {"input_ids": input_ids}
                inputs.update(past)

                decoder_with_past_start = time.time()
                decoder_output = self.decoder_with_past_rknn.inference(inputs=[self.nchw_to_nhwc(inputs[key]) for key in inputs.keys() ], data_format="nhwc")
                logger.debug(f"Decoder With Past time: {(time.time() - decoder_with_past_start):.2f}s")
                

                logits = decoder_output[0]
                
                new_past_rknn = {}
                for i,output in enumerate(self.decoder_with_past_rknn_order_output_names):
                    if output.startswith("present.") and "decoder" in output:
                        new_past_rknn[output.replace('present', 'past_key_values')] = decoder_output[i]

                # The encoder past from init_past stays for the whole piece
                for k in past:
                    if "encoder" in k:
                        new_past_rknn[k] = past[k]
                
                # inference takes the inputs by position, so the past needs the order of the model
                # inputs. The past from init_past has the order of the outputs of the decoder without
                # past
                ordered_past_rknn ={}
                for input in self.decoder_with_past_rknn_order_inputs_names:
                    if input in new_past_rknn.keys():
                        ordered_past_rknn[input] =new_past_rknn[input]
                

                past = ordered_past_rknn

            if at_limit:
                shorter = [seconds for seconds in PIECE_SECONDS if seconds * sample_rate < end - start]
                if shorter:
                    max_seconds = shorter[0]
                    logger.debug(f"The audio from {start / sample_rate:.2f}s to {end / sample_rate:.2f}s reached the token limit of the model (a past of {self.max_past}), so it is cut again into pieces of at most {max_seconds}s")
                    continue
                logger.warning(f"The audio from {start / sample_rate:.2f}s to {end / sample_rate:.2f}s reached the token limit of the model (a past of {self.max_past}), so its text can be incomplete")
                max_seconds = PIECE_SECONDS[0]

            all_tokens.extend(tokens)
            start = end

        transcription_text = self.decode_tokens(all_tokens)

        return transcription_text
    
    def release_rknn_models(self):
        self.encoder_rknn.release()
        self.decoder_rknn.release()
        self.decoder_with_past_rknn.release()


    def get_transcription(self,file,language, is_translation=False) -> str:
        """Returns the text. file is the content of an audio file. language is a Whisper code, for
        example "en". Without language, LANGUAGE of whisper.ini counts. Raises ValueError if the model
        has no token for the language. If INSTRUCTIONS of whisper.ini is set, language and
        is_translation have no effect. TRANSLATE_TOKEN_ID and TRANSCRIBE_TOKEN_ID of whisper.ini are not
        used, because the ids differ between Whisper models."""
        
        
        
        start_token_id = int(self.configuration["DEFAULT"]["START_TOKEN_ID"])
        
        logger.debug(f"Is it a translation?: {is_translation}")
        task_token_id = self.tokenizer.convert_tokens_to_ids("<|translate|>" if is_translation else "<|transcribe|>")
        
        language_source = "the request"
        if not language:
            language = self.configuration["DEFAULT"]["LANGUAGE"]
            language_source = "LANGUAGE in whisper.ini"

        instructions_str = self.configuration["DEFAULT"]["INSTRUCTIONS"]
        instructions = ast.literal_eval(instructions_str) if instructions_str else None

        if not instructions:

            if language:
                language_token_id = self.tokenizer.convert_tokens_to_ids(f"<|{language.lower()}|>")
                if language_token_id == self.tokenizer.unk_token_id:
                    raise ValueError(f"The model has no token for the language '{language}' of {language_source}")

                instructions = [start_token_id,language_token_id,task_token_id]
            
            else:
                instructions = [start_token_id,task_token_id]

        logger.debug(f"Instructions to execute: {instructions}")
        
        
        transcription = self.transcribe(instructions, file)

        return transcription
    

    def get_translation(self,file,language) -> str:
        """get_transcription with the translate token. Whisper translates to English (openai-whisper
        whisper/decoding.py, DecodingOptions.task). language is the language of the audio."""

        translation = self.get_transcription(file,language, is_translation=True)

        return translation
    