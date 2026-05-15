import os
import json
import subprocess
import threading
import uuid
import re
from pathlib import Path
from flask import Flask, request, jsonify, send_file, render_template_string
import yt_dlp
import anthropic
import whisper

app = Flask(__name__)
whisper_model = whisper.load_model("base")

BASE_DIR = Path(__file__).parent
DOWNLOADS_DIR = BASE_DIR / "downloads"
CLIPS_DIR = BASE_DIR / "clips"
DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(exist_ok=True)

jobs = {}  # job_id -> status dict

def seconds_to_hms(s):
    s = int(s)
    return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"

def get_video_info(url):
    ydl_opts = {"quiet": True, "no_warnings": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return info

def download_video(url, job_id):
    out_path = str(DOWNLOADS_DIR / f"{job_id}.%(ext)s")
    ydl_opts = {
        "outtmpl": out_path,
        "format": "bestvideo[height<=1080]+bestaudio/best[height<=1080]",
        "quiet": True,
        "no_warnings": True,
        "merge_output_format": "mp4",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    # Find the downloaded file
    for f in DOWNLOADS_DIR.glob(f"{job_id}.*"):
        return str(f)
    return None

def get_transcript(url):
    """Try to get auto-generated subtitles/transcript."""
    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "writeautomaticsub": True,
        "writesubtitles": True,
        "subtitleslangs": ["en"],
        "skip_download": True,
        "outtmpl": str(DOWNLOADS_DIR / "%(id)s"),
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_id = info.get("id", "")
        # Look for subtitle file
        for ext in [".en.vtt", ".en.srt", ".en-orig.vtt"]:
            sub_file = DOWNLOADS_DIR / f"{video_id}{ext}"
            if sub_file.exists():
                content = sub_file.read_text(errors="ignore")
                return content, info
        return None, info
    except Exception as e:
        return None, {}

def parse_vtt_to_text_with_times(vtt_content):
    """Parse VTT subtitles into timed text blocks."""
    blocks = []
    lines = vtt_content.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        # Match timestamp lines like: 00:00:01.000 --> 00:00:05.000
        ts_match = re.match(r"(\d+:\d+:\d+[\.,]\d+)\s*-->\s*(\d+:\d+:\d+[\.,]\d+)", line)
        if ts_match:
            start = ts_match.group(1).replace(",", ".")
            end = ts_match.group(2).replace(",", ".")
            text_lines = []
            i += 1
            while i < len(lines) and lines[i].strip():
                text_line = re.sub(r"<[^>]+>", "", lines[i].strip())
                if text_line:
                    text_lines.append(text_line)
                i += 1
            if text_lines:
                blocks.append({"start": start, "end": end, "text": " ".join(text_lines)})
        else:
            i += 1
    return blocks

def time_str_to_seconds(t):
    parts = t.replace(",", ".").split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h)*3600 + int(m)*60 + float(s)
    elif len(parts) == 2:
        m, s = parts
        return int(m)*60 + float(s)
    return float(parts[0])

def identify_viral_moments_with_claude(transcript_blocks, video_info):
    """Use Claude to identify top viral moments from transcript."""
#    client = anthropic.Anthropic()
    
    title = video_info.get("title", "Unknown")
    duration = video_info.get("duration", 0)
    description = video_info.get("description", "")[:500]
    
    # Build transcript summary for Claude
    transcript_text = ""
    for block in transcript_blocks[:300]:  # limit tokens
        transcript_text += f"[{block['start']} - {block['end']}] {block['text']}\n"
    
    prompt = f"""You are a viral content expert. Analyze this YouTube video transcript and identify the TOP 5 most viral-worthy moments.

Video Title: {title}
Duration: {seconds_to_hms(duration)} ({duration}s)
Description: {description}

Transcript (with timestamps):
{transcript_text}

For each viral moment, identify a clip that is 30-60 seconds long. Choose moments that are:
- Emotionally charged (funny, shocking, inspiring, controversial)
- Self-contained and understandable without context
- High energy or dramatic
- Quotable or shareable

Respond ONLY with a valid JSON array like this:
[
  {{
    "title": "Short catchy title for the clip",
    "start_seconds": 45,
    "end_seconds": 105,
    "reason": "Why this moment is viral-worthy",
    "vibe": "funny|shocking|inspiring|dramatic|controversial"
  }}
]

Rules:
- start_seconds and end_seconds must be integers
- Duration of each clip must be between 30 and 60 seconds
- Do not exceed video duration of {duration} seconds
- Return exactly 5 moments, ordered by viral potential (best first)
- Return ONLY the JSON array, no other text"""

    class FakeResponse:
        class Content:
            text = '''
[
  {
    "title": "🔥 Viral Gaming Moment",
    "start_seconds": 10,
    "end_seconds": 40,
    "reason": "High energy gaming reaction moment",
    "vibe": "funny"
  }
]
'''

        content = [Content()]

    response = FakeResponse()

    raw = response.content[0].text.strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    moments = json.loads(raw)
    return moments

def identify_viral_moments_heuristic(video_info):
    """Fallback: generate evenly spaced clips when no transcript."""
    duration = video_info.get("duration", 300)
    title = video_info.get("title", "Video")
    
    # Skip intro (first 10%), skip outro (last 10%)
    start_offset = int(duration * 0.1)
    end_offset = int(duration * 0.9)
    usable = end_offset - start_offset
    
    moments = []
    vibes = ["dramatic", "funny", "shocking", "inspiring", "controversial"]
    labels = ["Opening Hook", "Rising Action", "Peak Moment", "Key Insight", "Closing Impact"]
    
    for i in range(5):
        seg_start = start_offset + int((usable / 5) * i)
        seg_end = min(seg_start + 55, int(duration * 0.9))
        if seg_end - seg_start < 20:
            continue
        moments.append({
            "title": labels[i],
            "start_seconds": seg_start,
            "end_seconds": seg_end,
            "reason": f"Key segment {i+1} from '{title}'",
            "vibe": vibes[i]
        })
    return moments

def add_watermark_and_extract_clip(video_path, start, end, clip_path, watermark_text="BREME"):
    """Extract clip with BREME watermark using FFmpeg."""
    duration = end - start
    result = whisper_model.transcribe(video_path)
    subtitle_text = result["text"][:80].replace(":", "").replace("'", "")
   
 
    
    # FFmpeg command: extract + add text watermark
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", video_path,
        "-t", str(duration),
     "-vf", (
            "scale=1080:1920:force_original_aspect_ratio=increase,"
            "crop=1080:1920,"

            f"drawtext=text='{subtitle_text}':"
            "fontsize=36:"
            "fontcolor=white:"
            "box=1:"
            "boxcolor=black@0.5:"
            "x=(w-text_w)/2:"
            "y=h-200,"

            f"drawtext=text='{watermark_text}':" 
            "fontsize=48:"
            "fontcolor=white@0.85:"
            "x=w-tw-30:"
            "y=h-th-30:"
            "shadowcolor=black@0.6:"
            "shadowx=2:"
            "shadowy=2"
        ),
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "128k",
        clip_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {result.stderr[-500:]}")

def process_job(job_id, url):
    try:
        jobs[job_id]["status"] = "fetching_info"
        jobs[job_id]["message"] = "Fetching video information..."

        # Get transcript + info
        transcript_content, video_info = get_transcript(url)
        
        if not video_info:
            video_info = get_video_info(url)

        jobs[job_id]["video_title"] = video_info.get("title", "Unknown Video")
        jobs[job_id]["video_duration"] = video_info.get("duration", 0)
        jobs[job_id]["thumbnail"] = video_info.get("thumbnail", "")

        # Identify viral moments
        jobs[job_id]["status"] = "analyzing"
        jobs[job_id]["message"] = "Analyzing viral moments with AI..."

        if transcript_content:
            blocks = parse_vtt_to_text_with_times(transcript_content)
            if blocks:
                moments = identify_viral_moments_with_claude(blocks, video_info)
            else:
                moments = identify_viral_moments_heuristic(video_info)
        else:
            moments = identify_viral_moments_heuristic(video_info)

        jobs[job_id]["moments"] = moments
        jobs[job_id]["message"] = f"Found {len(moments)} viral moments. Downloading video..."
        jobs[job_id]["status"] = "downloading"

        # Download video
        video_path = download_video(url, job_id)
        if not video_path:
            raise RuntimeError("Failed to download video")

        jobs[job_id]["status"] = "extracting"
        jobs[job_id]["clips"] = []

        for i, moment in enumerate(moments):
            jobs[job_id]["message"] = f"Extracting clip {i+1}/{len(moments)}: {moment['title']}..."
            clip_filename = f"{job_id}_clip{i+1}.mp4"
            clip_path = str(CLIPS_DIR / clip_filename)

            add_watermark_and_extract_clip(
                video_path,
                moment["start_seconds"],
                moment["end_seconds"],
                clip_path
            )

            clip_info = {
                "index": i + 1,
                "title": moment["title"],
                "reason": moment["reason"],
                "vibe": moment.get("vibe", "viral"),
                "start": moment["start_seconds"],
                "end": moment["end_seconds"],
                "duration": moment["end_seconds"] - moment["start_seconds"],
                "filename": clip_filename,
            }
            jobs[job_id]["clips"].append(clip_info)

        # Cleanup downloaded video
        try:
            os.remove(video_path)
        except:
            pass

        jobs[job_id]["status"] = "done"
        jobs[job_id]["message"] = f"All {len(moments)} clips ready!"

    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["message"] = str(e)

@app.route("/")
def index():
    return send_file(str(BASE_DIR / "index.html"))

@app.route("/api/process", methods=["POST"])
def process():
    data = request.json
    url = data.get("url", "").strip()
    if not url:
        return jsonify({"error": "No URL provided"}), 400
    
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {
        "status": "queued",
        "message": "Starting...",
        "clips": [],
        "moments": [],
        "video_title": "",
        "video_duration": 0,
        "thumbnail": "",
    }
    
    thread = threading.Thread(target=process_job, args=(job_id, url))
    thread.daemon = True
    thread.start()
    
    return jsonify({"job_id": job_id})

@app.route("/api/status/<job_id>")
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)

@app.route("/api/download/<filename>")
def download_clip(filename):
    clip_path = CLIPS_DIR / filename
    if not clip_path.exists():
        return jsonify({"error": "File not found"}), 404
    return send_file(str(clip_path), as_attachment=True, download_name=filename)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
