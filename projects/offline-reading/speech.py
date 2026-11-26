"""Shared Whisper decoding and audio preparation for the local reading lab."""

import io
import subprocess
import wave

SAMPLE_RATE = 16000
TINY_REVISION = "d90ca5fe260221311c53c58e660288d3deb8d356"


def prepare_audio(contents):
    pcm = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-t", "31", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"],
        input=contents, capture_output=True, check=True, timeout=12,
    ).stdout
    samples = len(pcm) // 2
    if not (0 < samples <= SAMPLE_RATE * 30):
        raise ValueError("expected audio of up to 30 seconds")
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(pcm)
    return output.getvalue(), samples / SAMPLE_RATE


def load_whisper(compute_type, threads=5):
    from faster_whisper import WhisperModel

    return WhisperModel("tiny", device="cpu", compute_type=compute_type, cpu_threads=threads,
                        local_files_only=True, revision=TINY_REVISION)


def decode(model, audio_file, language, *, initial_prompt=None, beam_size=5, word_timestamps=True):
    segments, _ = model.transcribe(
        str(audio_file), language=language, task="transcribe", beam_size=beam_size, temperature=0.0,
        condition_on_previous_text=False, vad_filter=False, word_timestamps=word_timestamps,
        initial_prompt=initial_prompt, max_new_tokens=160,
    )
    segments = list(segments)
    return {
        "text": " ".join(segment.text.strip() for segment in segments),
        "segments": [{"start": segment.start, "end": segment.end, "avg_logprob": segment.avg_logprob,
                      "no_speech_prob": segment.no_speech_prob} for segment in segments],
        "words": [{"word": word.word.strip(), "start": word.start, "end": word.end, "probability": word.probability}
                  for segment in segments for word in segment.words or []],
    }
