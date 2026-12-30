import io

from pydub import AudioSegment


def convert_wav_to_bytes(wav_data: io.BytesIO, output_format: str) -> tuple[bytes, str]:
    """Returns the audio bytes and their media type. Raises ValueError for an unknown format. pydub
    runs ffmpeg for each format except wav and pcm. pcm has no header, so it has the 24 kHz of
    Ollama (docs/api/openai-compatibility.mdx, /v1/audio/speech)."""

    output_format = output_format.lower()
    supported = {"mp3", "opus", "aac", "flac", "pcm", "wav"}
    if output_format not in supported:
        raise ValueError(f"Unsupported format: {output_format}")

    audio = AudioSegment.from_wav(wav_data)

    out_buffer = io.BytesIO()

    if output_format == "wav":
        audio.export(out_buffer, format="wav")
        media_type = "audio/wav"

    elif output_format == "mp3":
        audio.export(out_buffer, format="mp3")
        media_type = "audio/mpeg"

    elif output_format == "opus":
        audio.export(out_buffer, format="opus")
        media_type = "audio/opus"

    elif output_format == "aac":
        audio.export(out_buffer, format="adts")
        media_type = "audio/aac"

    elif output_format == "flac":
        audio.export(out_buffer, format="flac")
        media_type = "audio/flac"

    elif output_format == "pcm":
        out_buffer.write(audio.set_frame_rate(24000).raw_data)
        media_type = "audio/pcm"

    return out_buffer.getvalue(), media_type
