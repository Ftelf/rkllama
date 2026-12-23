import ctypes, sys
import numpy as np
from .classes import *

global_status = -1
global_text = []
split_byte_data = bytes(b"")
last_embeddings = []
global_metrics = []


def callback_impl(result, userdata, status):
    global split_byte_data, global_status, global_text, last_embeddings, global_metrics

    if status == LLMCallState.RKLLM_RUN_FINISH:
        global_status = status
        
        prefill_tokens = result.contents.perf.prefill_tokens
        generate_tokens = result.contents.perf.generate_tokens
        prefill_time_ms = int(result.contents.perf.prefill_time_ms) # Float to Int for compliance Ollama Pyhton package
        generate_time_ms = int(result.contents.perf.generate_time_ms) # Float to Int for compliance Ollama Pyhton package

        global_metrics.clear()
        global_metrics.append(prefill_tokens)
        global_metrics.append(generate_tokens)
        global_metrics.append(prefill_time_ms)
        global_metrics.append(generate_time_ms)
        
        print("\n")
        sys.stdout.flush()
    elif status == LLMCallState.RKLLM_RUN_ERROR:
        global_status = status
        print("Execution Error")
        sys.stdout.flush()
    elif status == LLMCallState.RKLLM_RUN_NORMAL:
        global_status = status
        try:
            if result and result.contents and result.contents.text:
                text_bytes = result.contents.text
                if not isinstance(text_bytes, bytes):
                    try:
                        text_bytes = bytes(text_bytes)
                    except:
                        text_bytes = b""
                        
                try:
                    decoded_text = (split_byte_data + text_bytes).decode('utf-8')
                    global_text.append(decoded_text)
                    print(decoded_text, end='')
                    split_byte_data = bytes(b"")
                except UnicodeDecodeError:
                    # Handle incomplete UTF-8 sequences
                    split_byte_data += text_bytes
            else:
                if split_byte_data:
                    try:
                        decoded_text = split_byte_data.decode('utf-8')
                        global_text.append(decoded_text)
                        print(decoded_text, end='')
                        split_byte_data = bytes(b"")
                    except UnicodeDecodeError:
                        # Still incomplete, keep for next time
                        pass
            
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
                    print(f"\n✅ Embeddings Shape: {last_token_embedding.shape}")
        
        except Exception as e:
            print(f"\nError processing callback: {str(e)}", end='')
            
        sys.stdout.flush() 

    # Success return required for new callback sgtructure convertion
    return 0      
