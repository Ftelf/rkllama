import codecs
import ctypes
import logging
import numpy as np
from .classes import *

logger = logging.getLogger("rkllama.callback")

# Why the current run has no valid answer, or None. The worker reads it
run_error = None
global_text = []
# A character that the end of the run cuts is not part of the answer, as in the streams of llama-server
# (llama.cpp tools/server/server-context.cpp, process_token)
utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
last_embeddings = []
global_metrics = []
# Set by a token that gives only a part of a character. The next whole text clears it, and so does the
# worker after its one extra run
character_open = False


def callback_impl(result, userdata, status):
    global run_error, global_text, last_embeddings, global_metrics, character_open

    try:
        if status == LLMCallState.RKLLM_RUN_FINISH:
            prefill_tokens = result.contents.perf.prefill_tokens
            generate_tokens = result.contents.perf.generate_tokens
            # Ollama durations are integers (api/types.go, Metrics)
            prefill_time_ms = int(result.contents.perf.prefill_time_ms)
            generate_time_ms = int(result.contents.perf.generate_time_ms)

            global_metrics.clear()
            global_metrics.append(prefill_tokens)
            global_metrics.append(generate_tokens)
            global_metrics.append(prefill_time_ms)
            global_metrics.append(generate_time_ms)
        elif status == LLMCallState.RKLLM_RUN_ERROR:
            run_error = "The RKLLM runtime reported an error for this run (RKLLM_RUN_ERROR)."
            logger.error("The RKLLM runtime reported an error for the current run (RKLLM_RUN_ERROR)")
        elif status == LLMCallState.RKLLM_RUN_WAITING:
            character_open = True
        elif status == LLMCallState.RKLLM_RUN_NORMAL:
            if result:
                character_open = False
                text = utf8_decoder.decode(result.contents.text or b"")
                if text:
                    global_text.append(text)

            if result and result.contents and result.contents.last_hidden_layer.hidden_states and result.contents.last_hidden_layer.embd_size > 0:
                num_tokens = result.contents.last_hidden_layer.num_tokens
                embd_size = result.contents.last_hidden_layer.embd_size

                if num_tokens > 0:
                    last_token_embedding = np.array([
                        result.contents.last_hidden_layer.hidden_states[(num_tokens-1) * embd_size + i] 
                        for i in range(embd_size)
                    ])
                    embeddings = {
                        'embedding': last_token_embedding,
                        'embd_size': embd_size,
                        'num_tokens': num_tokens
                    }

                    last_embeddings.append(embeddings)

    except Exception as e:
        # An exception can repeat for each token, and an RKLLM_RUN_ERROR of the same run is the better reason
        if run_error is None:
            run_error = "rkllama failed to process a result of the RKLLM runtime. Check the rkllama server log."
            # The text of the exception can contain a part of the answer
            logger.error(f"Failed to process a result of the RKLLM runtime: {type(e).__name__} at line {e.__traceback__.tb_lineno}")

    # 0: continue the inference (rkllm.h, LLMResultCallback)
    return 0      
