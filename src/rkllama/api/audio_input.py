"""The check of an uploaded audio file in the server, and its decode in the worker. A Python set without
the packages for RKNN models has no soundfile, so the functions import it."""
import io

# The limits of Ollama: server/transcription.go (maxAudioUploadBytes, maxAudioSeconds) and
# mlxrunner/model/audio/audio.go (maxSampleRate)
MAX_BYTES = 512 << 20
MAX_SECONDS = 7200
MAX_SAMPLE_RATE = 384000

BLOCK_FRAMES = 65536


def audio_problem(data):
    """The reason to refuse an audio file, or None. It reads only the header, so a file that is damaged
    after its header can pass."""
    if not data:
        return "audio file is empty"

    import soundfile
    try:
        with soundfile.SoundFile(io.BytesIO(data)) as file:
            sample_rate, frames = file.samplerate, file.frames
    except soundfile.LibsndfileError:
        return "audio file cannot be read, use WAV, FLAC, MP3 or OGG"
    if sample_rate > MAX_SAMPLE_RATE:
        return f"unsupported sample rate {sample_rate} Hz, the maximum is {MAX_SAMPLE_RATE} Hz"
    if frames > MAX_SECONDS * sample_rate:
        return f"audio longer than {MAX_SECONDS} seconds"
    return None


def load_mono(data, sample_rate):
    """The mean of all channels at sample_rate, as a float32 array. The memory for the decode does not grow
    with the channels and the sample rate of the file."""
    import numpy as np
    import soundfile
    import soxr

    samples = bytearray()
    with soundfile.SoundFile(io.BytesIO(data)) as file:
        # read() seeks after each block of a seekable file, and a seek in an MP3 file damages the next
        # samples (seen with soundfile 0.13.1 and libsndfile 1.2.2)
        file.seekable = lambda: False
        resampler = None
        if file.samplerate != sample_rate:
            resampler = soxr.ResampleStream(file.samplerate, sample_rate, 1, dtype="float64")
        # Fewer frames for more than two channels, and for a low sample rate, because the resample makes such a
        # block longer. The limit by the rate stays at 256 or more, because soxr gives nothing for many calls
        # with very small blocks
        block_frames = min(BLOCK_FRAMES, 2 * BLOCK_FRAMES // file.channels,
                           max(256, BLOCK_FRAMES * file.samplerate // sample_rate))
        end = False
        while not end:
            block = file.read(block_frames, always_2d=True).mean(axis=1)
            end = len(block) == 0
            if resampler:
                block = resampler.resample_chunk(block, last=end)
            samples += block.astype(np.float32).tobytes()
    return np.frombuffer(samples, dtype=np.float32)
