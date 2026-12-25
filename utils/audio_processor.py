import yt_dlp
from pydub import AudioSegment
import os
import shutil
import imageio_ffmpeg

DOWNLOAD_DIR = 'downloaded_audio'
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

# Ensure ffmpeg binary is copied as ffmpeg.exe and added to system PATH for Whisper / pydub
def _setup_ffmpeg():
    exe_path = imageio_ffmpeg.get_ffmpeg_exe()
    bin_dir = os.path.dirname(exe_path)
    ffmpeg_alias = os.path.join(bin_dir, "ffmpeg.exe")
    if not os.path.exists(ffmpeg_alias):
        try:
            shutil.copyfile(exe_path, ffmpeg_alias)
        except Exception:
            pass
    if bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    return ffmpeg_alias if os.path.exists(ffmpeg_alias) else exe_path

ffmpeg_path = _setup_ffmpeg()
AudioSegment.converter = ffmpeg_path

def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(id)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "noplaylist": True,
        "ffmpeg_location": ffmpeg_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "postprocessor_args": ["-ac", "1", "-ar", "16000"],
        "extractor_args": {
            "youtube": {
                "player_client": ["mweb", "web", "android"]
            }
        },
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base_filename = ydl.prepare_filename(info)
        wav_filename = os.path.splitext(base_filename)[0] + ".wav"
    return wav_filename



def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000) # 16khz
    audio.export(output_path, format="wav")
    return output_path



def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000 

    chunks = []

    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")

        chunks.append(chunk_path)
    
    return chunks

def process_input(source: str) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks

