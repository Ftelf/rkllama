import os
import json
import datetime
import logging
import threading
import time
from rkllama.config import is_debug_mode


DEBUG_MODE = is_debug_mode()

logging_level = logging.DEBUG if DEBUG_MODE else logging.INFO
logger = logging.getLogger("rkllama.debug_utils")

class StreamDebugger:
    def __init__(self, stream_name="unnamed"):
        self.stream_name = stream_name
        self.chunks = []
        
    def add_chunk(self, chunk):
        self.chunks.append(chunk)
        if DEBUG_MODE:
            logger.debug(f"Stream '{self.stream_name}' chunk {len(self.chunks)}: {chunk[:50]}...")
    
    def get_summary(self):
        return {
            "stream_name": self.stream_name,
            "chunks": len(self.chunks),
            "total_length": sum(len(c) for c in self.chunks),
            "last_chunk": self.chunks[-1] if self.chunks else None
        }

def check_response_format(response_text):
    """
    Check if a response stream has the correct format
    
    Args:
        response_text: String containing newline-separated JSON responses
        
    Returns:
        List of issues found, or empty list if format is correct
    """
    issues = []
    
    if not response_text:
        return ["Empty response stream"]
    
    lines = response_text.strip().split('\n')
    
    if not lines:
        return ["No lines found in response"]
    
    parsed_chunks = []
    for i, line in enumerate(lines):
        try:
            chunk = json.loads(line)
            parsed_chunks.append(chunk)
        except json.JSONDecodeError:
            issues.append(f"Line {i+1} is not valid JSON: {line[:50]}...")
    
    if not parsed_chunks:
        return ["No valid JSON chunks found in response"]
    
    last_chunk = parsed_chunks[-1]
    if not last_chunk.get('done', False):
        issues.append("Last chunk does not have 'done' set to true")
    
    first_chunk = parsed_chunks[0]
    
    is_generate_format = 'response' in first_chunk
    is_chat_format = 'message' in first_chunk and isinstance(first_chunk.get('message', {}), dict)
    
    if not (is_generate_format or is_chat_format):
        issues.append(f"First chunk has neither 'response' nor 'message.content' field: {first_chunk}")
        
    for i, chunk in enumerate(parsed_chunks):
        if is_generate_format and 'response' not in chunk:
            issues.append(f"Chunk {i+1} missing 'response' field in generate format")
            
        if is_chat_format:
            if 'message' not in chunk:
                issues.append(f"Chunk {i+1} missing 'message' field in chat format")
            elif not isinstance(chunk['message'], dict):
                issues.append(f"Chunk {i+1} has 'message' that is not a dictionary")
            elif 'content' not in chunk['message']:
                issues.append(f"Chunk {i+1} missing 'message.content' field")
    
    return issues
