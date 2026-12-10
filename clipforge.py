#!/usr/bin/env python3
"""
ClipForge - turn long streams / gameplay VODs into short, finished highlight clips.

Pipeline
  1. Analyse the whole video: loudness, sudden volume spikes, "excited" bright audio,
     and scene cuts -> an excitement score for every half second.
  2. Pick the best non-overlapping moments (the climax lands ~65% into each clip,
     so viewers get the build-up AND the reaction).
  3. (optional, recommended) Transcribe candidate moments with Whisper, boost clips
     with hype words ("no way", "let's go", "clip that"...), snap cuts to sentence edges.
  4. Render each clip: 9:16 vertical (blur / crop / facecam-stack) or 16:9,
     word-by-word animated captions, hook title, punch-in zoom on the peak,
     progress bar, fades, AI voiceover hook (+ outro), background music that
     auto-ducks under the gameplay, loudness normalised to -14 LUFS.
  5. Join everything into one final highlight reel + thumbnails + a JSON report.

Requires: ffmpeg + ffprobe on PATH, Python 3.9+, numpy.
Optional: faster-whisper (captions), edge-tts or pyttsx3 (voiceover), yt-dlp (URLs).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# keep the log readable: hide harmless Hugging Face download warnings (symlinks, no token, progress bars)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
if getattr(sys, "frozen", False):   # packaged app: keep the Whisper models next to the app (e.g. on D:), not on C:
    os.environ.setdefault("HF_HOME", str(Path(sys.executable).parent / "models"))
import logging  # noqa: E402
import warnings  # noqa: E402
warnings.filterwarnings("ignore", module="huggingface_hub")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def _bundled(name: str) -> str:
    """Use ffmpeg.exe/ffprobe.exe shipped next to ClipForge.exe when running as the packaged app."""
    exe = name + (".exe" if os.name == "nt" else "")
    for d in (Path(sys.executable).parent, Path(getattr(sys, "_MEIPASS", "")), Path(__file__).parent):
        if (d / exe).is_file():
            return str(d / exe)
    return name


FFMPEG = os.environ.get("FFMPEG") or _bundled("ffmpeg")
FFPROBE = os.environ.get("FFPROBE") or _bundled("ffprobe")
# yt-dlp's partial-download check only looks on PATH, so put our bundled ffmpeg there
if os.path.isabs(FFMPEG):
    os.environ["PATH"] = str(Path(FFMPEG).parent) + os.pathsep + os.environ.get("PATH", "")
# don't flash a black console window for every ffmpeg call on Windows
NOWIN = {"creationflags": 0x08000000} if os.name == "nt" else {}
HOP = 0.5  # analysis resolution in seconds

# phrase -> weight. Matched on the lower-cased transcript.
HYPE_PHRASES = {
    "no way": 2.0, "let's go": 2.0, "lets go": 2.0, "oh my god": 2.0, "omg": 1.5,
    "clip that": 3.0, "clip it": 3.0, "what the": 1.5, "holy": 1.5, "insane": 1.5,
    "crazy": 1.2, "are you kidding": 2.0, "you're kidding": 1.5, "unbelievable": 1.5,
    "oh no": 1.5, "wait wait": 1.5, "did you see": 1.5, "clutch": 1.5, "gg": 1.0,
    "yes": 0.6, "no no no": 2.0, "what": 0.4, "dude": 0.6, "bro": 0.5, "wow": 1.0,
    "run": 0.5, "help": 0.6, "dead": 0.6, "win": 0.6, "kill": 0.5, "ace": 1.0,
    "hahaha": 1.5, "haha": 1.0, "lmao": 1.0, "first try": 1.5, "world record": 2.0,
    # Hindi / Hinglish (Techno Gamerz & co.) - Devanagari as Whisper writes it, plus romanised
    "अरे": 1.2, "भाई": 0.6, "क्या": 0.6, "मर गया": 2.0, "मर गए": 2.0, "बचाओ": 2.0, "भागो": 1.5, "ओ तेरी": 2.0,
    "हाहा": 1.0, "बाप रे": 2.0, "गया": 0.4, "नहीं": 0.8, "arre": 1.2, "bhai": 0.6, "mar gaya": 2.0,
    "bachao": 2.0, "bhago": 1.5, "o teri": 2.0, "baap re": 2.0, "kya": 0.6,
}
STORY_HOOK_PHRASES = {
    "the truth is": 2.2, "nobody talks about": 2.5, "here's why": 2.0, "heres why": 2.0,
    "the secret": 2.0, "biggest mistake": 2.4, "imagine if": 1.8, "the craziest part": 2.2,
    "never told": 2.2, "did you know": 2.0, "unpopular opinion": 2.2, "plot twist": 2.2,
    "stop doing": 2.0, "listen to this": 1.8, "the reason why": 1.8, "funniest thing": 2.0,
    "most people don't": 2.2, "you won't believe": 2.2, "turns out": 1.6, "million dollars": 1.8,
    "life changed": 2.0, "first time": 1.5, "worst mistake": 2.2, "best advice": 2.0,
    "real reason": 2.0, "never forget": 1.8, "exposed": 1.8, "rule number one": 2.0,
    "went wrong": 2.0, "caught on camera": 2.2, "actually happened": 1.8, "how i made": 2.0,
    "secret": 1.2, "honestly": 0.8, "literally": 0.6, "suddenly": 1.2, "until": 0.7,
    # Hindi / Hinglish storytelling & YT hooks
    "sach bolu": 2.0, "sach mein": 1.5, "ek baat batau": 2.0, "bhai sun": 1.8, "sabse bada": 1.8,
    "asli sach": 2.2, "kisi ko nahi pata": 2.4, "galati": 1.4, "shocking": 1.5,
    "सच बोलूं": 2.0, "सच में": 1.5, "एक बात बताऊं": 2.0, "भाई सुन": 1.8, "सबसे बड़ा": 1.8,
    "असली सच": 2.2, "गलती": 1.4,
}
SPONSOR_CHAPTER_RE = re.compile(
    r"(?i)\b(sponsor|sponsored|advertisement|ad\s+read|promo|promotion|intro|outro|end\s+screen|"
    r"credits|subscribe|merch|patreon|nordvpn|surfshark|expressvpn|squarespace|audible|"
    r"raid\s+shadow|betterhelp|brilliant|skillshare|honey|factor\s+meals|athletic\s+greens)\b"
)
SPONSOR_TEXT_RE = re.compile(
    r"(?i)(this video is sponsored by|today'?s sponsor|thanks to .* for sponsoring|"
    r"thank you .* for (making this|sponsoring)|made possible by|"
    r"use (my )?(promo )?code|link in the description.*(off|free|discount|trial|download)|"
    r"download .{1,30} (for free|right now|today|on (ios|android|apple|google play))|"
    r"on android (and|or) (ios|apple)|get it on google play|app store and google play|"
    r"\b(brawl stars|nordvpn|surfshark|expressvpn|squarespace|audible|betterhelp|"
    r"brilliant|skillshare|raid shadow|honey|factor meals|athletic greens|established titles)\b|"
    r"percent off your first|first month free|go to [a-z0-9-]+\.com/)"
)
AUTO_EMOJIS = {
    "MONEY": "💰", "MILLION": "💸", "BILLION": "💸", "DOLLARS": "💵", "RICH": "💰", "PAISA": "💰",
    "CRAZY": "🤯", "INSANE": "🤯", "MIND": "🤯", "SHOCKED": "😱", "SHOCKING": "😱", "KHATARNAK": "😱",
    "FIRE": "🔥", "LIT": "🔥", "VIRAL": "🔥", "BRO": "🔥", "BHAI": "🔥",
    "SECRET": "🤫", "TRUTH": "🎯", "SACH": "🎯", "EXPOSED": "🚨", "SCAM": "🚨",
    "DEAD": "💀", "DIED": "💀", "KILLED": "💀", "FAIL": "💀", "WRONG": "❌", "MISTAKE": "❌", "GALATI": "❌",
    "LAUGH": "😭", "FUNNY": "😂", "HAHAHA": "😂", "LMAO": "😂", "CRYING": "😭",
    "WAIT": "⏳", "STOP": "🛑", "WARNING": "⚠️", "DANGER": "⚠️",
    "WIN": "🏆", "WON": "🏆", "CHAMPION": "🏆", "BEST": "👑", "KING": "👑", "GOAT": "🐐",
    "FAST": "⚡", "SPEED": "⚡", "LOVE": "❤️", "HEART": "❤️", "IDEA": "💡", "BRAIN": "🧠",
    "HUNDRED": "💯", "NEVER": "🚫", "WORLD": "🌍", "GOD": "🙏", "POLICE": "🚓", "FIGHT": "🥊",
}
HOOK_TITLES = ["WAIT FOR IT...", "THIS WAS INSANE", "NO WAY THIS HAPPENED",
               "CLUTCH MOMENT", "UNBELIEVABLE", "DID THAT JUST HAPPEN?",
               "WATCH TILL THE END", "PURE CHAOS", "THE BEST MOMENT"]
COMMENT_OPENERS = ["Everything was going fine... until this.", "This was supposed to be a normal moment.",
                   "Nobody was ready for what happened next.", "Pay close attention to this.",
                   "It all started so calm...", "Chat had no idea what was coming."]
COMMENT_TEASES = ["Wait for it...", "Watch closely...", "Here it comes...", "Look what happens next...",
                  "Three... two... one..."]
COMMENT_AFTERS = ["Nobody saw that coming.", "Yeah... that just happened.", "Chat went crazy after this.",
                  "Absolutely unbelievable.", "No way that just happened."]
HOOK_LINES = ["Wait for it...", "You will not believe what happens next.",
              "Watch this.", "This moment was absolutely insane.",
              "Keep watching, it gets crazy.", "Nobody expected this."]


# ----------------------------------------------------------------------------- utils
def log(msg: str) -> None:
    line = f"[clipforge] {msg}"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:   # old Windows consoles (cp1252) can't show emoji - never crash over a log line
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(line.encode(enc, "replace").decode(enc, "replace"), flush=True)


def run(cmd: list[str], cwd: str | None = None) -> subprocess.CompletedProcess:
    p = subprocess.run(**NOWIN, args=cmd, cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-3000:]}")
    return p


def probe(path: str) -> dict:
    out = run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", path]).stdout
    data = json.loads(out)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    dur = float(data["format"].get("duration") or (v or a or {}).get("duration") or 0)
    info = {"duration": dur, "has_audio": a is not None, "has_video": v is not None}
    if v:
        info["width"], info["height"] = int(v["width"]), int(v["height"])
        num, den = (v.get("avg_frame_rate") or "30/1").split("/")
        info["fps"] = float(num) / float(den) if float(den) else 30.0
    return info


def fmt_time(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / (mad + 1e-6)


def smooth(x: np.ndarray, sigma_s: float) -> np.ndarray:
    sigma = max(sigma_s / HOP, 1e-3)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(x, r, mode="edge"), k, mode="valid")


def parse_time(t) -> float | None:
    """'1:02:03', '62:03', '3723' or '' -> seconds."""
    if t is None or str(t).strip(" ,") == "":
        return None
    t = str(t).strip(" ,").lower()
    m = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?", t)
    if m and any(m.groups()):
        h, mi, se = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + se
    parts = [float(x) for x in str(t).strip().split(":")]
    sec = 0.0
    for x in parts:
        sec = sec * 60 + x
    return sec


def parse_sources(text: str) -> list[tuple[str, list[float]]]:
    """One source per line: 'https://... | 3:00:35, 1:22:10' (timestamps optional, after '|' or spaces).
    Several bare links on one line also work. A local file path (may contain spaces) is one source."""
    out = []
    for line in [l.strip() for l in text.strip().splitlines() if l.strip()]:
        if not re.match(r"^https?://", line):
            path, _, ts = line.partition("|")
            out.append((path.strip(), parse_moments(ts) if ts.strip() else []))
            continue
        if "|" in line:
            link, _, rest_ = line.partition("|")
            ts, _, lab = rest_.partition("|")
            out.append((link.strip(), parse_moments(ts), lab.strip()) if lab.strip() else
                       (link.strip(), parse_moments(ts)))
            continue
        parts = line.split()
        links = [p for p in parts if re.match(r"^https?://", p)]
        rest = " ".join(p for p in parts if not re.match(r"^https?://", p))
        if len(links) > 1:
            out += [(l, []) for l in links]
        else:
            out.append((links[0], parse_moments(rest) if rest else []))
    return out or [(text.strip(), [])]


def split_url_time(src: str):
    """'https://twitch.tv/videos/1?t=3h0m35s,' -> ('https://twitch.tv/videos/1', 10835.0)"""
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    src = src.strip().strip(",;")
    if not re.match(r"^https?://", src):
        return src, None
    u = urlsplit(src)
    q = parse_qsl(u.query, keep_blank_values=True)
    t = next((v for k, v in q if k in ("t", "start", "time_continue")), None)
    q = [(k, v) for k, v in q if k not in ("t", "start", "time_continue")]
    return urlunsplit((u.scheme, u.netloc, u.path, urlencode(q), "")), parse_time(t)


def parse_moments(text: str | None) -> list[float]:
    if not text:
        return []
    out = []
    for part in re.split(r"[,;\n ]+", text.strip()):
        if part:
            v = parse_time(part)
            if v is None:
                sys.exit(f"Could not read timestamp '{part}' - use like 3:00:35 or 3h0m35s")
            out.append(v)
    return sorted(set(out))


def ensure_space(folder: Path, need_bytes: float, what: str):
    free = shutil.disk_usage(folder).free
    gb = lambda b: f"{b / 1e9:.1f} GB"
    log(f"  {what}: needs about {gb(need_bytes)}, free on that drive: {gb(free)}")
    if free < need_bytes:
        sys.exit(f"Not enough disk space: {what} needs about {gb(need_bytes)} but only {gb(free)} is free "
                 f"on the drive of '{folder}'. Pick an output folder on a drive with more space, "
                 f"use Start/End time to clip a shorter part, or choose a lower quality.")


# rough download sizes per hour of video (bytes) incl. audio
MB_PER_HOUR = {"360": 600e6, "480": 900e6, "720": 1.8e9, "1080": 3.6e9, "best": 7e9}


def fetch_input(src: str, workdir: Path, start=None, end=None, quality="720") -> tuple[str, float]:
    """Returns (path, offset) where offset = seconds into the original video the file starts at."""
    offset = start or 0.0
    if re.match(r"^https?://", src):
        try:
            import yt_dlp
        except ImportError:
            sys.exit("Input is a URL but yt-dlp is not installed (pip install yt-dlp).")
        fmt = "bv*+ba/b" if quality == "best" else f"bv*[height<={quality}]+ba/b[height<={quality}]/b"
        opts = {"format": fmt, "merge_output_format": "mp4",
                "outtmpl": str(workdir / "source.%(ext)s"), "quiet": True, "noprogress": True}
        if os.path.isabs(FFMPEG):
            opts["ffmpeg_location"] = str(Path(FFMPEG).parent)
        log("Checking video ...")
        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            meta = ydl.extract_info(src, download=False)
        total = float(meta.get("duration") or 0)
        if total:
            log(f"  '{meta.get('title', '')}' - {fmt_time(total)} long")
        if end is None or (total and end > total):
            end = total or None
        if start is not None and end is not None and end <= start:
            sys.exit("End time must be after Start time.")
        length = (end or total or 3600) - (start or 0)
        ensure_space(workdir, MB_PER_HOUR.get(quality, 3.6e9) * length / 3600 * 1.3 + 3e8,
                     f"Downloading {fmt_time(length)} at {quality}p")
        if start is not None or (end is not None and total and end < total):
            from yt_dlp.utils import download_range_func
            opts["download_ranges"] = download_range_func(None, [(start or 0, end if end else float("inf"))])
            log(f"Downloading only {fmt_time(start or 0)} -> {fmt_time(end)} ...")
        else:
            log("Downloading video (this is the slow part) ...")
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([src])
        files = [f for f in workdir.glob("source.*") if not f.name.endswith((".part", ".ytdl"))]
        if not files:
            sys.exit("Download failed - no video file was produced.")
        return str(files[0]), offset
    if not os.path.exists(src):
        sys.exit(f"Input not found: {src}")
    if start is None and end is None:
        return src, 0.0
    # cut the wanted part out of a local file (fast, no re-encode)
    total = probe(src)["duration"]
    end = min(end, total) if end else total
    if end <= (start or 0):
        sys.exit("End time must be after Start time.")
    ensure_space(workdir, os.path.getsize(src) * (end - (start or 0)) / max(total, 1) * 1.2 + 2e8,
                 "Cutting the selected part")
    log(f"Using only {fmt_time(start or 0)} -> {fmt_time(end)} of the video ...")
    out = workdir / "section.mkv"
    run([FFMPEG, "-y", "-v", "error", "-ss", f"{start or 0:.3f}", "-to", f"{end:.3f}", "-i", src,
         "-map", "0:v:0", "-map", "0:a?", "-c", "copy", str(out)])
    return str(out), offset


MOTION_BEFORE, MOTION_AFTER = 8.0, 6.0   # roughly the clip itself, not just the peak second   # window around a peak that must actually show something moving


def _signal_frames(path: str, vf: str, start=None, dur=None) -> list[dict]:
    """Run ffmpeg signalstats and return one dict of lavfi.signalstats.* values per analysed frame."""
    cmd = [FFMPEG, "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{max(0.0, start):.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", path, "-an", "-sn", "-vf", vf + ",signalstats,metadata=print:file=-", "-f", "null", "-"]
    p = subprocess.run(**NOWIN, args=cmd, capture_output=True, text=True, errors="replace")
    frames, cur = [], None
    for line in p.stdout.splitlines():
        if line.startswith("frame:"):
            m = re.search(r"pts_time:([\d.]+)", line)
            cur = {"t": float(m.group(1)) if m else 0.0}
            frames.append(cur)
        elif cur is not None and "lavfi.signalstats." in line:
            k, _, v = line.split("lavfi.signalstats.", 1)[1].partition("=")
            try:
                cur[k.strip()] = float(v)
            except ValueError:
                pass
    return frames


def gameplay_stats(path: str, start: float | None = None, dur: float | None = None,
                   cam: str | None = None) -> dict | None:
    """How much is actually happening on screen: motion (YDIF), black/loading frames, cutscene letterbox."""
    fr = _signal_frames(path, "fps=5,scale=160:-2", start, dur)[1:]
    if not fr:
        return None
    ydif = np.array([f.get("YDIF", 0.0) for f in fr])
    yavg = np.array([f.get("YAVG", 128.0) for f in fr])
    # cinematic cutscenes in GTA & co. have black bars top and bottom; live gameplay/HUD fills the frame
    bands = _signal_frames(path, "fps=2,scale=160:-2,split[t][b];[t]crop=iw:ih*0.08:0:0[t2];"
                                 "[b]crop=iw:ih*0.08:0:ih-ih*0.08[b2];[t2][b2]vstack", start, dur)
    bmax = np.array([f.get("YMAX", 255.0) for f in bands]) if bands else np.array([255.0])
    letterbox = float(np.mean(bmax < 28)) if float(np.mean(yavg)) > 30 else 0.0
    # calibrated on real GTA streams (96 px, 4 fps): gameplay camera moving ~27-37, maps 6-16, menus ~6,
    # credits ~9, static cutscene shots ~1; maps/menus/browser are also flat or very bright
    sf = screen_frames(path, start, dur, cam=cam)
    reaction = None
    if sf:
        action = float(np.mean([f["diff"] >= 15 for f in sf]))
        # maps, menus, browser/Discord UI, loading art, and dark/night stretches where nothing moves
        ui = float(np.mean([(f["flat"] > 0.3) or (f["bright"] > 170 and f["diff"] < 15)
                            or (f["bright"] < 45 and f["diff"] < 15) for f in sf]))
        if "cam" in sf[0]:
            cm = np.array([f["cam"] for f in sf])
            reaction = float(np.percentile(cm, 75))   # streamer leaning in / yelling / laughing
        run_, longest = 0, 0
        for f in sf:   # longest stretch with no real camera movement
            run_ = run_ + 1 if f["diff"] < 15 else 0
            longest = max(longest, run_)
        dead = longest / 4.0
    else:
        action, ui, dead = 0.5, 0.0, 0.0
    # calibrated on real GTA streams (5 fps, 160 px): map/menu screens ~0-5, gameplay ~15-50
    return {"action": action, "ui": ui, "dead_s": dead, "reaction": reaction,
            "ydif": float(ydif.mean()), "still": float(np.mean(ydif < 3.0)),
            "black": float(np.mean(yavg < 22)), "letterbox": letterbox}


def motion_level(path: str, start: float | None = None, dur: float | None = None) -> float | None:
    st = gameplay_stats(path, start, dur)
    return st["ydif"] if st else None


def detect_facecam(path: str, start: float | None = None, dur: float | None = None, samples: int = 10):
    """Find a streamer facecam overlay: a face that stays in the same small spot across frames.
    Returns 'x:y:w:h' (fractions of the frame) for the whole webcam box, or None."""
    try:
        import cv2
    except ImportError:
        return None
    info = probe(path)
    d = dur if dur else info["duration"]
    s0 = start or 0.0
    cascades = [cv2.CascadeClassifier(cv2.data.haarcascades + n) for n in
                ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml",
                 "haarcascade_profileface.xml")]
    W = 1280
    faces = []   # (x, y, w, h, frame_no) as fractions of the frame
    for i in range(samples):
        t = s0 + d * (i + 0.5) / samples
        raw = subprocess.run(**NOWIN, args=[FFMPEG, "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                                             "-vf", f"scale={W}:-2,format=gray", "-f", "rawvideo", "-"],
                             capture_output=True).stdout
        if not raw:
            continue
        h = len(raw) // W
        img = np.frombuffer(raw[:W * h], np.uint8).reshape(h, W)
        for k, casc in enumerate(cascades):
            for flip in ((False, True) if k == 2 else (False,)):   # profile cascade only sees one side
                im = img[:, ::-1] if flip else img
                for (x, y, w, hh) in casc.detectMultiScale(im, scaleFactor=1.1, minNeighbors=3, minSize=(16, 16)):
                    if flip:
                        x = W - x - w
                    faces.append((x / W, y / h, w / W, hh / h, i))
    if len(faces) < 2:
        return None
    # group detections that stay in the same spot; a facecam must show up in many frames
    groups = []
    for f in faces:
        cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
        grp = [g for g in faces if abs(g[0] + g[2] / 2 - cx) < 0.04 and abs(g[1] + g[3] / 2 - cy) < 0.06]
        groups.append(grp)
    need = max(3, int(samples * 0.6))   # a real facecam overlay is there in most frames ...
    good = []
    for g in groups:
        if len({x[4] for x in g}) < need:
            continue
        cxs = [x[0] + x[2] / 2 for x in g]
        cys = [x[1] + x[3] / 2 for x in g]
        if np.std(cxs) > 0.015 or np.std(cys) > 0.02:   # ... and does not move (IRL faces do)
            continue
        if float(np.median([x[2] for x in g])) > 0.10:    # overlay faces are small; big = IRL / camera content
            continue
        good.append(g)
    if not good:
        return None
    # two cams (streamer + guest)? the main streamer's cam is the bigger one
    def edge_score(g):
        cx = float(np.median([x[0] + x[2] / 2 for x in g]))
        cy = float(np.median([x[1] + x[3] / 2 for x in g]))
        at_edge = cx < 0.28 or cx > 0.72 or cy > 0.68
        return float(np.median([x[2] for x in g])) * (1.0 if at_edge else 0.25)
    best = max(good, key=lambda g: (edge_score(g), len(g)))
    cx = float(np.median([x[0] + x[2] / 2 for x in best]))
    if 0.28 <= cx <= 0.72 and float(np.median([x[1] + x[3] / 2 for x in best])) <= 0.68:
        return None   # only a centred face: probably a video/TikTok being watched, not the streamer's cam
    fx, fy, fw, fh = (float(np.median([g[k] for g in best])) for k in range(4))
    if fw * fh > 0.08:           # face fills the screen = IRL / full-cam stream, not an overlay
        return None
    # webcam box ~ 3x the face width, face sits in the upper-middle of it
    bw, bh = min(0.45, fw * 3.0), min(0.6, fh * 3.2)
    bx = min(max(0.0, fx + fw / 2 - bw / 2), 1 - bw)
    by = min(max(0.0, fy - bh * 0.30), 1 - bh)
    return f"{bx:.3f}:{by:.3f}:{bw:.3f}:{bh:.3f}"


def _merge_face_boxes(boxes: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    """Collapse duplicate cascade detections of the same face into one box per person."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for b in boxes:
        cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
        if any(abs(cx - (k[0] + k[2] / 2)) < max(b[2], k[2]) * 0.6 and
               abs(cy - (k[1] + k[3] / 2)) < max(b[3], k[3]) * 0.6 for k in kept):
            continue
        kept.append(b)
    return kept


def analyze_face_framing(path: str, start: float = 0.0, dur: float | None = None, samples: int = 12) -> dict:
    """Smart reframing for YouTube videos & podcasts (OpenCV Haar cascades, zero extra deps).
    Returns:
      - {'mode': 'split', 'left': (cx, cy), 'right': (cx, cy)} for 2-speaker podcast/interview shots
      - {'mode': 'track', 'knots': [(rel_t, cx), ...], 'median_x': float} for 1-speaker face tracking
      - {'mode': 'crop'} when no reliable speaker faces are found.
    """
    try:
        import cv2
    except ImportError:
        return {"mode": "crop"}
    info = probe(path)
    d = dur if dur else info["duration"]
    if d <= 0.2:
        return {"mode": "crop"}
    cascades = [cv2.CascadeClassifier(cv2.data.haarcascades + n) for n in
                ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml",
                 "haarcascade_profileface.xml")]
    W = 640
    per_frame = []   # (rel_t, [(x, y, w, h), ...])
    for i in range(samples):
        rel_t = d * (i + 0.5) / samples
        t = max(0.0, start + rel_t)
        raw = subprocess.run(**NOWIN, args=[FFMPEG, "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                                             "-vf", f"scale={W}:-2,format=gray", "-f", "rawvideo", "-"],
                             capture_output=True).stdout
        if not raw:
            continue
        h = len(raw) // W
        if h < 40:
            continue
        img = np.frombuffer(raw[:W * h], np.uint8).reshape(h, W)
        found = []
        for k, casc in enumerate(cascades):
            for flip in ((False, True) if k == 2 else (False,)):
                im = img[:, ::-1] if flip else img
                for (x, y, w, hh) in casc.detectMultiScale(im, scaleFactor=1.12, minNeighbors=4, minSize=(26, 26)):
                    if flip:
                        x = W - x - w
                    if w / W >= 0.045:
                        found.append((x / W, y / h, w / W, hh / h))
        per_frame.append((rel_t, _merge_face_boxes(found)))
    if not per_frame:
        return {"mode": "crop"}
    # 1) Check for TRUE 2-speaker podcast/interview framing ONLY (never trigger on crowds/vlogs!)
    # Requires: exactly 2 prominent faces (no 3+ crowd faces), both sizable (>=8% frame width),
    # similar size ratio (<=1.8x), clearly separated left/right, AND steady positions across frames.
    two_pairs = []
    for _, fbs in per_frame:
        if len(fbs) == 2:
            left_b, right_b = sorted(fbs, key=lambda b: b[0])
            lw, rw = left_b[2], right_b[2]
            lcx, lcy = left_b[0] + lw / 2, left_b[1] + left_b[3] / 2
            rcx, rcy = right_b[0] + rw / 2, right_b[1] + right_b[3] / 2
            size_ratio = max(lw, rw) / max(min(lw, rw), 1e-4)
            if (lw >= 0.08 and rw >= 0.08 and size_ratio <= 1.8
                    and lcx < 0.45 and rcx > 0.55 and (rcx - lcx) >= 0.25):
                two_pairs.append(((lcx, lcy), (rcx, rcy)))
    if len(two_pairs) >= max(4, int(len(per_frame) * 0.50)):
        lxs = [p[0][0] for p in two_pairs]
        rxs = [p[1][0] for p in two_pairs]
        # Podcast cameras are steady; reject chaotic moving vlogs/crowds
        if float(np.std(lxs)) < 0.06 and float(np.std(rxs)) < 0.06:
            return {"mode": "split",
                    "left": (float(np.median(lxs)), float(np.median([p[0][1] for p in two_pairs]))),
                    "right": (float(np.median(rxs)), float(np.median([p[1][1] for p in two_pairs])))}
    # 2) Single-speaker shot-aware face tracking (snaps cleanly on camera cuts, smooths within shots)
    pts = []
    for rel_t, fbs in per_frame:
        if fbs:
            b = fbs[0]  # largest face
            pts.append((rel_t, b[0] + b[2] / 2))
    if len(pts) < max(2, int(len(per_frame) * 0.25)):
        return {"mode": "crop"}
    smoothed = []
    cur_x = pts[0][1]
    for rel_t, cx in pts:
        jump = abs(cx - cur_x)
        if jump > 0.24:
            # Hard camera cut (e.g. Host on left -> Guest on right): snap immediately instead of sliding
            if smoothed:
                smoothed.append((max(smoothed[-1][0] + 0.05, rel_t - 0.08), cur_x))
            cur_x = cx
        elif jump > 0.06:
            cur_x = 0.65 * cx + 0.35 * cur_x
        smoothed.append((rel_t, cur_x))
    if len(smoothed) > 8:
        idxs = np.linspace(0, len(smoothed) - 1, 8).astype(int)
        knots = [smoothed[j] for j in idxs]
    else:
        knots = smoothed
    return {"mode": "track", "knots": knots, "median_x": float(np.median([x for _, x in pts]))}


def build_track_crop_expr(knots: list[tuple[float, float]], sw: int, sh: int, out_w: int, out_h: int) -> str:
    """Build a safe, clamped FFmpeg crop x-expression (with escaped commas for filter_complex) that smoothly
    follows a speaker's horizontal face position across time."""
    if not knots or sh <= 0 or sw <= 0:
        return "(iw-ow)/2"
    # After scaling height to out_h (force_original_aspect_ratio=increase), scaled width is scaled_w >= out_w
    scale_f = max(out_w / sw, out_h / sh)
    scaled_w = sw * scale_f
    slack = max(0.0, scaled_w - out_w)
    if slack < 4.0:
        return "0"

    def cx_to_norm(cx: float) -> float:
        # Desired left edge in scaled coords: cx * scaled_w - out_w / 2, normalized to 0..1 of slack
        left = cx * scaled_w - out_w / 2.0
        return min(1.0, max(0.0, left / slack))

    norm_knots = [(float(t), cx_to_norm(cx)) for t, cx in knots]
    xs = [x for _, x in norm_knots]
    if max(xs) - min(xs) < 0.05 or len(norm_knots) == 1:
        med = float(np.median(xs))
        return f"clip((iw-ow)*{med:.4f}\\,0\\,iw-ow)"
    # Piecewise linear interpolation across knots: if(lt(t,t1), x0+(x1-x0)*(t-t0)/(t1-t0), ...)
    expr = f"{norm_knots[-1][1]:.4f}"
    for i in range(len(norm_knots) - 2, -1, -1):
        t0, x0 = norm_knots[i]
        t1, x1 = norm_knots[i + 1]
        dt = max(0.05, t1 - t0)
        if abs(x1 - x0) < 0.01:
            seg = f"{x0:.4f}"
        else:
            seg = f"({x0:.4f}+({x1 - x0:.4f})*clip((t-{t0:.2f})/{dt:.2f}\\,0\\,1))"
        expr = f"if(lt(t\\,{t1:.2f})\\,{seg}\\,{expr})"
    return f"clip((iw-ow)*({expr})\\,0\\,iw-ow)"


def screen_frames(path: str, start: float | None = None, dur: float | None = None, fps: float = 4.0,
                  cam: str | None = None):
    """Tiny grey frames (96x54) -> per frame: motion (mean abs diff, outside the facecam), flat (share of 8x8
    blocks with almost no texture: maps, menus, browser/Discord UI, loading art), brightness, and - if a facecam
    box is given - how much the streamer moves (reaction)."""
    cmd = [FFMPEG, "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{max(0.0, start):.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", path, "-an", "-sn", "-vf", f"fps={fps},scale=96:54,format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(**NOWIN, args=cmd, capture_output=True).stdout
    n = len(raw) // (96 * 54)
    if n < 2:
        return []
    fr = np.frombuffer(raw[:n * 96 * 54], np.uint8).reshape(n, 54, 96).astype(np.float32)
    mask = np.ones((54, 96), bool)
    box = None
    if cam:
        try:
            bx, by, bw, bh = (float(v) for v in cam.split(":"))
            box = (int(by * 54), int((by + bh) * 54), int(bx * 96), int((bx + bw) * 96))
            mask[box[0]:box[1], box[2]:box[3]] = False
        except ValueError:
            box = None
    out = []
    for i in range(n):
        blocks = fr[i, :48, :96].reshape(6, 8, 12, 8).swapaxes(1, 2).reshape(72, 64)
        flat = float(np.mean(blocks.std(axis=1) < 3.0))
        d = np.abs(fr[i] - fr[i - 1]) if i else np.zeros((54, 96), np.float32)
        f = {"t": i / fps, "diff": float(d[mask].mean()), "flat": flat, "bright": float(fr[i][mask].mean())}
        if box and box[1] > box[0] and box[3] > box[2]:
            f["cam"] = float(d[box[0]:box[1], box[2]:box[3]].mean())
        out.append(f)
    return out[1:]


def gameplay_factor(st: dict | None) -> tuple[float, str]:
    """0.1 (nothing happening) .. 1.15 (camera moving the whole time). Unknown -> 1 (no change)."""
    if not st:
        return 1.0, ""
    # any real gameplay motion gets full credit; MORE camera motion (walking/driving) earns nothing extra -
    # tested on real footage: a crash can move the picture less than plain driving. Impact sounds, the streamer's
    # reaction and what they say decide which gameplay moment is best.
    g = 0.15 + 1.0 * min(st.get("action", min(st["ydif"] / 12.0, 1.0)) / 0.4, 1.0)
    why = ""
    if st["black"] > 0.5:
        g, why = min(g, 0.12), "black / loading screen"
    elif st.get("ui", 0) > 0.4:
        g, why = g * 0.4, "map / menu / browser screen"
    elif st.get("action", 1) < 0.35:
        why = "barely any action on screen (map, loading art, standing around?)"
    if st.get("dead_s", 0) > 4.0:
        g *= 0.6
        why = why or f"{st['dead_s']:.0f}s with nothing moving"
    if st["letterbox"] > 0.6:
        g *= 0.5
        why = why or "cutscene (black bars)"
    r = st.get("reaction")
    if r is not None:
        # facecam movement: calm streamer (cutscene, dialogue, map) ~10, reacting ~25+ (calibrated on Kai)
        g *= 0.45 + 0.75 * min(r / 25.0, 1.0)
        if r < 12 and not why:
            why = "streamer barely reacting (cutscene / dialogue?)"
    return g, why


def apply_gameplay(c, st, offset=0.0):
    """Final score = streamer hype x gameplay action, so a 'wtf' over a boring screen ranks low."""
    hype = float(np.log1p(np.exp(min(c.score, 30.0))))   # softplus: always positive, keeps the order
    g, why = gameplay_factor(st)
    c.score = hype * g
    c.motion = st["ydif"] if st else None
    if why:
        log(f"  gameplay check {fmt_time(offset + c.peak).split('.')[0]}: {why} -> ranked down")


_META = {}


def fetch_meta(src: str) -> dict:
    """yt-dlp info for a link (cached): duration, title, heatmap, subtitles..."""
    if src not in _META:
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            _META[src] = ydl.extract_info(src, download=False) or {}
    return _META[src]


def heatmap_moments(meta: dict, n: int, length: float, start=None, end=None) -> list[tuple[float, float]]:
    """YouTube 'Most replayed' graph -> [(time, value)] of the n highest, well-separated peaks."""
    hm = meta.get("heatmap") or []
    total = float(meta.get("duration") or 0)
    pts = []
    for h in hm:
        try:
            t = (float(h["start_time"]) + float(h["end_time"])) / 2
            v = float(h["value"])
        except (KeyError, TypeError, ValueError):
            continue
        if start is not None and t < start or end is not None and t > end:
            continue
        if t < max(20.0, 0.02 * total):   # everyone watches the first seconds - not a real peak
            continue
        if t < min(1200.0, 0.1 * total):  # stream intros: just chatting / reacting to other videos
            v *= 0.6
        pts.append((t, v))
    if not pts:
        return []
    vals = np.array([v for _, v in pts])
    # a real peak sticks out from its neighbours
    pts.sort(key=lambda x: x[1], reverse=True)
    seg_w = total / max(1, len(hm)) if total else 0.0
    gap = max(length * 1.5, 30.0, 2.5 * seg_w)   # neighbouring high segments are one moment, not two
    out = []
    for t, v in pts:
        if v < np.median(vals) * 1.15:
            break
        if all(abs(t - o[0]) > gap for o in out):
            out.append((t, v))
        if len(out) >= n:
            break
    return sorted(out)


TS_RE = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])")


def comment_mentions(src: str, meta: dict, max_comments: int = 300) -> list[tuple[float, float, str]]:
    """Top YouTube comments like '3:45 LMAOOO' -> [(seconds, weight, text)]. Weight grows with likes.
    Real clippers use these: viewers literally point at the best moments."""
    if "youtube" not in (meta.get("extractor_key") or "").lower():
        return []
    try:
        import yt_dlp
        opts = {"quiet": True, "skip_download": True, "getcomments": True,
                "extractor_args": {"youtube": {"max_comments": [str(max_comments), "all", "0", "0"],
                                               "comment_sort": ["top"]}}}
        log("  reading top comments for timestamps ...")
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(src, download=False) or {}
        cms = info.get("comments") or []
        found = parse_comment_mentions(cms, float(meta.get("duration") or 0))
        log(f"  comments: read {len(cms)}, {len(found)} timestamp mention(s)")
        return found
    except Exception as e:
        log(f"  (comments not available: {type(e).__name__})")
        return []


def parse_comment_mentions(comments: list, total: float) -> list[tuple[float, float, str]]:
    out = []
    for cm in comments:
        text = str(cm.get("text") or "")
        likes = float(cm.get("like_count") or 0)
        for m in TS_RE.finditer(text):
            h, mi, se = m.groups()
            t = (int(h) * 3600 if h else 0) + int(mi) * 60 + int(se)
            if 0 < t and (not total or t < total) and int(se) < 60:
                out.append((float(t), 1.0 + float(np.log1p(likes)), text[:80]))
    return out


def is_edited_upload(meta: dict) -> bool:
    """A normal edited YouTube video (not a stream recording): heatmap peaks are often story beats."""
    live = (meta.get("live_status") or "").lower()
    return not meta.get("was_live") and live not in ("was_live", "is_live", "post_live") and \
        "twitch" not in (meta.get("extractor_key") or "").lower() and float(meta.get("duration") or 0) < 3 * 3600


def parse_vtt_segments(text: str) -> list[tuple[float, float, str]]:
    """Parse WebVTT subtitle text into clean non-duplicate (start, end, text) segments."""
    ts_re = re.compile(r"(\d{1,2}:)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(\d{1,2}:)?(\d{2}):(\d{2})[.,](\d{3})")
    def to_s(h, m, s, ms):
        return (int(h[:-1]) * 3600 if h else 0) + int(m) * 60 + int(s) + int(ms) / 1000.0
    segs, cur_t, buf = [], None, []
    for raw in text.splitlines():
        line = raw.strip()
        m = ts_re.search(line)
        if m:
            if cur_t and buf:
                txt = re.sub(r"<[^>]+>", "", " ".join(buf))
                txt = re.sub(r"\s+", " ", txt).strip()
                if txt and (not segs or segs[-1][2] != txt):
                    segs.append((cur_t[0], cur_t[1], txt))
            cur_t = (to_s(m.group(1), m.group(2), m.group(3), m.group(4)),
                     to_s(m.group(5), m.group(6), m.group(7), m.group(8)))
            buf = []
        elif not line:
            if cur_t and buf:
                txt = re.sub(r"<[^>]+>", "", " ".join(buf))
                txt = re.sub(r"\s+", " ", txt).strip()
                if txt and (not segs or segs[-1][2] != txt):
                    segs.append((cur_t[0], cur_t[1], txt))
            cur_t, buf = None, []
        elif cur_t is not None and not line.isdigit():
            buf.append(line)
    if cur_t and buf:
        txt = re.sub(r"<[^>]+>", "", " ".join(buf))
        txt = re.sub(r"\s+", " ", txt).strip()
        if txt and (not segs or segs[-1][2] != txt):
            segs.append((cur_t[0], cur_t[1], txt))
    # YouTube rolling auto-captions often overlap previous line's text; keep clean delta phrases
    cleaned = []
    for a, b, txt in segs:
        if b <= a:
            continue
        if cleaned and txt.startswith(cleaned[-1][2]) and len(txt) > len(cleaned[-1][2]):
            delta = txt[len(cleaned[-1][2]):].strip()
            if delta:
                cleaned.append((a, b, delta))
        else:
            cleaned.append((a, b, txt))
    return cleaned


def fetch_yt_transcript(src: str, meta: dict, workdir: Path, prefer_lang: str | None = None) -> list[tuple[float, float, str]]:
    """Download YouTube's built-in captions/auto-captions in ~1 second (50 KB, zero video download!)
    so ClipForge can scan the ENTIRE YouTube video for viral stories & sponsors before downloading video."""
    if "youtube" not in (meta.get("extractor_key") or "").lower():
        return []
    subs = meta.get("subtitles") or {}
    autos = meta.get("automatic_captions") or {}
    prefs = ([prefer_lang] if prefer_lang else []) + ["en", "en-US", "en-GB", "hi", "en-orig"]
    lang = next((l for l in prefs if l in subs), None) or next((l for l in prefs if l in autos), None)
    if not lang:
        return []
    use_auto = lang not in subs
    try:
        import yt_dlp
        sdir = Path(tempfile.mkdtemp(prefix="ytsub_", dir=workdir))
        opts = {
            "skip_download": True,
            "writesubtitles": not use_auto,
            "writeautomaticsub": use_auto,
            "subtitleslangs": [lang],
            "subtitlesformat": "vtt",
            "quiet": True,
            "no_warnings": True,
            "outtmpl": str(sdir / "sub.%(ext)s"),
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([src])
        vtt = next((f for f in sdir.glob("*.vtt") if f.is_file()), None)
        segs = parse_vtt_segments(vtt.read_text(encoding="utf-8", errors="replace")) if vtt else []
        shutil.rmtree(sdir, ignore_errors=True)
        if segs:
            log(f"  instant YouTube transcript: {len(segs)} lines ({lang}) scanned in <2s")
        return segs
    except Exception as e:
        log(f"  (instant transcript skipped: {type(e).__name__})")
        return []


def mine_transcript_stories(segs: list[tuple[float, float, str]], meta: dict, n: int,
                            target_len: float = 35.0, start=None, end=None,
                            mentions: list | None = None) -> list[tuple[float, float, str]]:
    """Scan an entire YouTube video's transcript to find the top self-contained viral stories
    (opening hook + narrative turns + hype + heatmap/comment alignment, auto-skipping sponsor ad reads!).
    Returns [(center_sec, score_0_to_1, reason)]."""
    total = float(meta.get("duration") or (segs[-1][1] if segs else 0))
    if not segs or total < 30.0:
        return []
    hm = meta.get("heatmap") or []
    hm_arr = np.zeros(int(total) + 1, dtype=np.float32)
    for h in hm:
        try:
            hm_arr[int(float(h["start_time"])):int(float(h["end_time"])) + 1] = float(h["value"])
        except (KeyError, TypeError, ValueError):
            pass
    cm_times = [t for t, _, _ in (mentions or [])]
    chapters = meta.get("chapters") or []
    sponsor_spans = []
    for ch in chapters:
        if SPONSOR_CHAPTER_RE.search(str(ch.get("title") or "")):
            try:
                sponsor_spans.append((float(ch["start_time"]), float(ch["end_time"])))
            except (KeyError, TypeError, ValueError):
                pass
    win = max(20.0, min(55.0, float(target_len)))
    step = 10.0
    lo_t = max(12.0, float(start or 0.0))
    hi_t = min(total - 8.0, float(end)) if end else (total - 8.0)
    cands = []
    t = lo_t
    while t + win * 0.5 <= hi_t:
        w_end = min(hi_t, t + win)
        w_segs = [g for g in segs if g[1] > t and g[0] < w_end]
        if len(w_segs) >= 2:
            full_txt = " ".join(g[2] for g in w_segs)
            open_txt = " ".join(g[2] for g in w_segs[:max(1, len(w_segs) // 3)])
            # Reject sponsor ad reads (in-transcript OR sponsor chapter)
            in_sponsor = any(a <= (t + w_end) / 2 <= b for a, b in sponsor_spans) or bool(SPONSOR_TEXT_RE.search(full_txt))
            if not in_sponsor:
                sh, sh_hits = story_hook_score(full_txt)
                open_sh, _ = story_hook_score(open_txt)
                hs, h_hits = hype_score(full_txt)
                wc = len(full_txt.split())
                wps = wc / max(1.0, w_end - t)
                hm_v = float(hm_arr[int(t):int(w_end) + 1].max()) if hm_arr.max() > 0 else 0.0
                cm_v = sum(1.0 for ct in cm_times if t - 8 <= ct <= w_end + 8)
                sc = (1.6 * min(open_sh, 4.0) + 1.1 * min(sh, 5.0) + 0.9 * min(hs, 5.0)
                      + 2.8 * hm_v + 1.4 * min(cm_v, 3.0)
                      + (1.0 if 1.8 <= wps <= 4.5 else -0.5)
                      + (0.8 if "?" in open_txt else 0.0))
                why_parts = []
                if sh_hits:
                    why_parts.append(f"hook '{sh_hits[0]}'")
                if hm_v >= 0.65:
                    why_parts.append("Most Replayed peak")
                if cm_v >= 1:
                    why_parts.append("viewer timestamp")
                if h_hits:
                    why_parts.append(f"reaction '{h_hits[0]}'")
                cands.append(((t + w_end) / 2.0, sc, " + ".join(why_parts[:3]) or "strong story window"))
        t += step
    if not cands:
        return []
    cands.sort(key=lambda x: x[1], reverse=True)
    mx = max(cands[0][1], 1e-6)
    gap = max(win * 1.15, 30.0)
    picked = []
    for center_t, sc, why in cands:
        if all(abs(center_t - o[0]) >= gap for o in picked):
            picked.append((center_t, min(1.0, max(0.1, sc / mx)), why))
        if len(picked) >= n:
            break
    return sorted(picked, key=lambda x: x[0])


def chapter_moments(meta: dict, n: int, length: float, start=None, end=None) -> list[tuple[float, float]]:
    """Extract non-sponsor YouTube chapter starts as fallback story-beat candidates for edited videos."""
    chapters = meta.get("chapters") or []
    total = float(meta.get("duration") or 0)
    if not chapters or not total:
        return []
    out = []
    for ch in chapters:
        title = str(ch.get("title") or "").strip()
        if SPONSOR_CHAPTER_RE.search(title):
            continue
        try:
            a = float(ch.get("start_time") or 0)
            b = float(ch.get("end_time") or total)
        except (TypeError, ValueError):
            continue
        t = a + min(12.0, max(0.0, (b - a) * 0.25))
        if t < 15.0 or (start is not None and t < start) or (end is not None and t > end):
            continue
        if b - a < 10.0:
            continue
        out.append((t, 0.7))
    if len(out) <= n:
        return out
    idxs = np.linspace(0, len(out) - 1, n).astype(int)
    return [out[i] for i in idxs]


def viewer_moments(meta: dict, mentions: list, n: int, length: float, start=None, end=None):
    """Combine YouTube 'Most replayed', comment timestamps, and chapter beats (downranking sponsors)
    -> [(time, strength 0-1)]."""
    total = float(meta.get("duration") or 0)
    chapters = meta.get("chapters") or []
    hm = meta.get("heatmap") or []
    if not total:
        return heatmap_moments(meta, n, length, start, end)
    if not mentions and not chapters:
        return heatmap_moments(meta, n, length, start, end)
    if not mentions and not hm:
        return chapter_moments(meta, n, length, start, end)
    T = int(total) + 1
    H = np.zeros(T)
    for h in hm:
        try:
            H[int(float(h["start_time"])):int(float(h["end_time"])) + 1] = float(h["value"])
        except (KeyError, TypeError, ValueError):
            pass
    C = np.zeros(T)
    for t, w, _ in (mentions or []):
        C[min(T - 1, int(t))] += w
    if C.max() > 0:
        k = np.exp(-0.5 * (np.arange(-20, 21) / 6.0) ** 2)
        C = np.convolve(C, k / k.sum(), mode="same")
        C = C / C.max()
    edited = is_edited_upload(meta)
    if hm and C.max() > 0:
        combo = (0.7 if edited else 1.0) * H + (1.5 if edited else 0.6) * C
    elif hm:
        combo = H.copy()
    else:
        combo = C.copy()
    # Chapter intelligence for edited YouTube videos: boost story chapter beats, suppress sponsor/intro/outro
    if chapters:
        non_sponsor = [ch for ch in chapters if not SPONSOR_CHAPTER_RE.search(str(ch.get("title") or ""))]
        for ch in chapters:
            title = str(ch.get("title") or "")
            try:
                ca, cb = max(0, int(float(ch.get("start_time") or 0))), min(T, int(float(ch.get("end_time") or total)))
            except (TypeError, ValueError):
                continue
            if cb <= ca:
                continue
            if SPONSOR_CHAPTER_RE.search(title) and non_sponsor:
                combo[ca:cb] *= 0.12
            elif edited and cb - ca >= 15:
                boost_end = min(cb, ca + 20)
                combo[ca:boost_end] += 0.22
    lo = int(max(15.0 if edited else 20.0, (0.015 if edited else 0.02) * total))
    combo[:lo] = 0
    if not edited:
        combo[:int(min(1200.0, 0.1 * total))] *= 0.6   # stream intros: just chatting / reacting to other videos
    if start is not None:
        combo[:int(start)] = 0
    if end is not None:
        combo[int(end):] = 0
    seg_w = total / max(1, len(hm)) if hm else 0.0
    gap = int(max(length * 1.5, 30.0, 2.5 * seg_w))
    floor = (np.median(combo[combo > 0]) * 1.15) if (combo > 0).any() else 0
    out, c = [], combo.copy()
    while len(out) < n and c.max() > max(floor, 0.05):
        i = int(c.argmax())
        out.append((float(i), float(min(1.0, combo[i] / max(combo.max(), 1e-9)))))
        c[max(0, i - gap):i + gap] = 0
    return sorted(out)


def parse_chat_file(f: Path, n_hops: int, offset: float = 0.0):
    """YouTube live_chat (.json lines, videoOffsetTimeMsec) or Twitch rechat (content_offset_seconds)
    -> (messages per HOP shifted 4 s earlier, all message times). (None, times) if too few messages."""
    times = []
    for line in Path(f).read_text(encoding="utf-8", errors="replace").splitlines():
        for m in re.finditer(r'"videoOffsetTimeMsec"\s*:\s*"?(\d+)', line):
            times.append(int(m.group(1)) / 1000)
        for m in re.finditer(r'"content_offset_seconds"\s*:\s*([\d.]+)', line):
            times.append(float(m.group(1)))
    if len(times) < 50:
        return None, times
    rate = np.zeros(n_hops, dtype=np.float32)
    for t in times:
        i = int((t - offset - 4.0) / HOP)
        if 0 <= i < n_hops:
            rate[i] += 1
    return rate, times


def chat_rate(src: str, meta: dict, workdir: Path, n_hops: int, offset: float = 0.0) -> np.ndarray | None:
    """Messages per HOP from the chat replay (YouTube live_chat / Twitch rechat), shifted ~4 s earlier
    because chat reacts after the moment. None if the site gives no chat replay."""
    subs = {**(meta.get("subtitles") or {}), **(meta.get("automatic_captions") or {})}
    key = next((k for k in ("live_chat", "rechat") if k in subs), None)
    if not key:
        return None
    try:
        import yt_dlp
        opts = {"skip_download": True, "writesubtitles": True, "subtitleslangs": [key], "quiet": True,
                "outtmpl": str(workdir / "chat.%(ext)s")}
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([src])
        f = next((x for x in workdir.glob("chat*") if x.is_file()), None)
        if not f:
            return None
        rate, times = parse_chat_file(f, n_hops, offset)
        f.unlink(missing_ok=True)
        if rate is None:
            return None
        log(f"  chat replay: {len(times)} messages - using chat spikes as a signal")
        return rate
    except Exception as e:
        log(f"  (chat replay not available: {type(e).__name__})")
        return None


CHAT_TIMES: dict = {}
CHAT_NOTE = {"text": ""}


def _yt_id(url: str):
    m = re.search(r"(?:v=|youtu\.be/|/live/|/shorts/)([\w-]{11})", url)
    return m.group(1) if m else None


def youtube_chat_window(url: str, a: float, b: float, max_mb: float = 20.0, max_s: float = 60.0):
    """Chat-replay message times between a and b seconds ONLY (seeks with playerOffsetMs, never the whole replay).
    Stops at b, ~20 MB or ~60 s. None if it can't seek (then no chat is used - never a full download)."""
    import time
    import yt_dlp
    from yt_dlp.networking import Request
    from yt_dlp.extractor.youtube import YoutubeBaseInfoExtractor
    vid = _yt_id(url)
    if not vid:
        return None
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True}) as ydl:
        ie = YoutubeBaseInfoExtractor(ydl)
        page = ydl.urlopen(f"https://www.youtube.com/watch?v={vid}").read().decode("utf-8", "replace")
        data, ytcfg = ie.extract_yt_initial_data(vid, page), ie.extract_ytcfg(vid, page)
        cont = data["contents"]["twoColumnWatchNextResults"]["conversationBar"]["liveChatRenderer"][
            "continuations"][0]["reloadContinuationData"]["continuation"]
        api_key, ctx = ytcfg["INNERTUBE_API_KEY"], ytcfg["INNERTUBE_CONTEXT"]
        visitor = (ctx.get("client") or {}).get("visitorData")
        try:   # switch from "Top chat" to the full chat
            p2 = ydl.urlopen("https://www.youtube.com/live_chat_replay?continuation=" + cont).read().decode(
                "utf-8", "replace")
            d2 = ie.extract_yt_initial_data(vid, p2)
            cont = d2["continuationContents"]["liveChatContinuation"]["header"]["liveChatHeaderRenderer"][
                "viewSelector"]["sortFilterSubMenuRenderer"]["subMenuItems"][1]["continuation"][
                "reloadContinuationData"]["continuation"]
        except Exception:
            pass
        api = "https://www.youtube.com/youtubei/v1/live_chat/get_live_chat_replay?key=" + api_key
        headers = {**ie.generate_api_headers(ytcfg=ytcfg, visitor_data=visitor), "content-type": "application/json"}
        times, got_bytes, t0, off_ms, first = [], 0, time.time(), int(max(0.0, a) * 1000), True
        while cont and time.time() - t0 < max_s and got_bytes < max_mb * 1e6:
            body = {"context": ctx, "continuation": cont, "currentPlayerState": {"playerOffsetMs": str(off_ms)}}
            raw = ydl.urlopen(Request(api, data=json.dumps(body).encode(), headers=headers)).read()
            got_bytes += len(raw)
            lcc = (json.loads(raw).get("continuationContents") or {}).get("liveChatContinuation") or {}
            last = None
            for act in lcc.get("actions") or []:
                r = act.get("replayChatItemAction")
                if r and r.get("videoOffsetTimeMsec") is not None:
                    last = int(r["videoOffsetTimeMsec"]) / 1000.0
                    if a <= last <= b:
                        times.append(last)
            if last is None or last > b:
                break
            if first and last < a - 120:
                return None        # the seek was ignored: would mean reading the whole replay -> give up
            first = False
            off_ms = max(off_ms + 1000, int(last * 1000))
            try:
                cont = lcc["continuations"][0]["liveChatReplayContinuationData"]["continuation"]
            except (KeyError, IndexError, TypeError):
                break
        return times


def chat_times(src: str, meta: dict, workdir: Path, a: float = 0.0, b: float | None = None):
    """Chat message times for one hot window [a, b]. YouTube: only that window is fetched (capped).
    Other sites: the whole chat replay only when the stream is <= 2 h (it's small then), else no chat."""
    key = (src, int(a), int(b or 0))
    if key in CHAT_TIMES:
        return CHAT_TIMES[key]
    subs = {**(meta.get("subtitles") or {}), **(meta.get("automatic_captions") or {})}
    has = next((k for k in ("live_chat", "rechat") if k in subs), None)
    total = float(meta.get("duration") or 0)
    times = None
    if not has:
        CHAT_NOTE["text"] = "chat: none (no chat replay on this video)"
    elif "youtube" in (meta.get("extractor_key") or "").lower() and b:
        try:
            times = youtube_chat_window(src, a, b)
            CHAT_NOTE["text"] = (f"chat: {len(times)} messages in this window" if times is not None
                                 else "chat: skipped (YouTube wouldn't jump to this time)")
        except Exception as e:
            CHAT_NOTE["text"] = f"chat: skipped ({type(e).__name__})"
    elif total and total <= 2 * 3600:
        full = CHAT_TIMES.get((src, "full"))
        if full is None:
            try:
                import yt_dlp
                cdir = Path(tempfile.mkdtemp(prefix="chat_", dir=workdir))
                with yt_dlp.YoutubeDL({"skip_download": True, "writesubtitles": True, "subtitleslangs": [has],
                                       "quiet": True, "outtmpl": str(cdir / "chat.%(ext)s")}) as ydl:
                    ydl.download([src])
                f = next((x for x in cdir.glob("chat*") if x.is_file()), None)
                full = parse_chat_file(f, 1, 0.0)[1] if f else []
                shutil.rmtree(cdir, ignore_errors=True)
            except Exception:
                full = []
            CHAT_TIMES[(src, "full")] = full
        times = [t for t in full if a <= t <= (b or 1e12)]
        CHAT_NOTE["text"] = f"chat: {len(times)} messages in this window"
    else:
        CHAT_NOTE["text"] = "chat: skipped (stream over 2 h - whole replay would be huge)"
    if times is not None and len(times) < 10:
        times = None
    CHAT_TIMES[key] = times
    log(f"  {CHAT_NOTE['text']}")
    return times


def chat_curve(times, offset: float, n_hops: int) -> np.ndarray | None:
    """Messages per HOP inside a downloaded section (shifted 4 s earlier: chat reacts after the moment)."""
    if not times:
        return None
    rate = np.zeros(n_hops, dtype=np.float32)
    for t in times:
        i = int((t - offset - 4.0) / HOP)
        if 0 <= i < n_hops:
            rate[i] += 1
    return rate if rate.sum() >= 10 else None


def chat_boost(rate: np.ndarray) -> np.ndarray:
    """Chat spikes as a 0-5 score (ignores partial chat coverage so an incomplete tail never biases the start)."""
    nz = np.where(rate > 0)[0]
    if len(nz) < 2:
        return np.zeros(len(rate), dtype=np.float32)
    span = int(nz[-1] - nz[0]) + 1
    if len(rate) >= 20 and span < int(0.40 * len(rate)):
        return np.zeros(len(rate), dtype=np.float32)
    sm = smooth(rate, 2.0)
    return np.clip((sm - np.median(sm)) / (sm.std() + 1e-6), 0, 5)


def peak_signals(c, loud, scenes, chat, offset: float) -> str:
    """Human-readable reasons for the chosen peak (logged in clip_XX.txt / moments.txt)."""
    i = min(len(loud) - 1, max(0, int(c.peak / HOP)))
    w = int(2.0 / HOP)
    parts = [f"peak {fmt_time(offset + c.peak).split('.')[0]}"]
    if chat is not None:
        here = float(chat[max(0, i - w):i + w].sum()) / 4.0
        avg = float(chat.sum()) / max(1.0, len(chat) * HOP)
        parts.append(f"chat {here:.1f} msg/s (section avg {avg:.1f})")
    lo = loud[max(0, i - w):i + w]
    parts.append(f"loudness {float(lo.max()):.0f} dB (section median {float(np.median(loud)):.0f})")
    if scenes is not None and len(scenes):
        sc = scenes[max(0, i - w):min(len(scenes), i + w)]
        if len(sc):
            parts.append(f"scene change {float(sc.max()):.2f}")
    if c.hype_hits:
        parts.append("words: " + ", ".join(c.hype_hits[:5]))
    return "; ".join(parts)


def section_strip(src: str, dur: float, offset: float, c, score, chat, out: Path, workdir: Path, n: int = 12):
    """Find-only preview: 12 frames spread over the WHOLE hot section with timestamps, the peak frame outlined
    in red, frames inside the planned cut marked green, and a per-second excitement (+chat) chart underneath."""
    try:
        import cv2
    except ImportError:
        cv2 = None
    ts = list(np.linspace(0.5, max(0.6, dur - 0.5), n))
    k = int(np.argmin([abs(t - c.peak) for t in ts]))
    ts[k] = c.peak
    if cv2 is None:
        run([FFMPEG, "-y", "-v", "error", "-i", src, "-vf",
             f"fps={n}/{max(1.0, dur):.2f},scale=256:-2,tile=4x3", "-frames:v", "1", "-q:v", "3", str(out)])
        return
    W, tiles = 320, []
    for j, t in enumerate(ts):
        fp = workdir / f"strip_{j}.jpg"
        run([FFMPEG, "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", src, "-frames:v", "1",
             "-vf", f"scale={W}:-2", "-q:v", "3", str(fp)])
        im = cv2.imread(str(fp)) if fp.exists() else None
        fp.unlink(missing_ok=True)
        if im is None:
            im = np.zeros((180, W, 3), np.uint8)
        im = cv2.resize(im, (W, int(W * 9 / 16)))
        h = im.shape[0]
        if c.start <= t <= c.end:
            cv2.rectangle(im, (0, 0), (W - 1, 7), (60, 200, 60), -1)
        label = fmt_time(offset + t).split(".")[0] + ("  PEAK" if j == k else "")
        cv2.rectangle(im, (0, h - 26), (W, h), (0, 0, 0), -1)
        cv2.putText(im, label, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if j == k:
            cv2.rectangle(im, (0, 0), (W - 1, h - 1), (0, 0, 255), 6)
        tiles.append(im)
    rows = [np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(len(tiles) // 4)]
    grid = np.vstack(rows)
    # chart: excitement per second (white), chat (orange), planned cut (green), peak (red)
    CW, CH = grid.shape[1], 220
    ch = np.full((CH, CW, 3), 24, np.uint8)
    per_s = max(1, int(1.0 / HOP))

    def line(v, color):
        v = np.asarray(v, float)
        v = v[:len(v) // per_s * per_s].reshape(-1, per_s).mean(1) if len(v) >= per_s else v
        if len(v) < 2 or v.max() - v.min() < 1e-9:
            return
        y = (v - v.min()) / (v.max() - v.min())
        x = np.linspace(10, CW - 10, len(v))
        pts = np.stack([x, CH - 30 - y * (CH - 60)], 1).astype(np.int32)
        cv2.polylines(ch, [pts], False, color, 2, cv2.LINE_AA)

    def xs(t):
        return int(10 + (CW - 20) * t / max(1.0, dur))
    cv2.rectangle(ch, (xs(c.start), 20), (xs(c.end), CH - 25), (40, 90, 40), -1)
    line(score, (235, 235, 235))
    if chat is not None:
        line(smooth(chat, 1.0), (0, 160, 255))
    cv2.line(ch, (xs(c.peak), 15), (xs(c.peak), CH - 20), (0, 0, 255), 2)
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        cv2.putText(ch, fmt_time(offset + frac * dur).split(".")[0], (min(CW - 72, max(2, xs(frac * dur) - 30)), CH - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(ch, "excitement per second" + (" / orange = chat" if chat is not None else "") +
                " / green = planned cut / red = peak", (10, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
                cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([grid, ch]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def marathon_windows(meta: dict, args, src: str):
    """Very long VODs (6 h+): the Most replayed graph's segments are 4-15 min wide - too coarse to cut from,
    but good for choosing WHERE to listen. Scan the top graph segments + comment hotspots instead of all 24 h."""
    total = float(meta.get("duration") or 0)
    if total < 6 * 3600 or args.start or args.end:
        return None
    hm = meta.get("heatmap") or []
    wins = []
    if hm:
        seg = total / len(hm)
        top = sorted(hm, key=lambda h: float(h.get("value") or 0), reverse=True)[:max(6, args.num * 3)]
        wins += [(max(0.0, float(h["start_time"]) - 60), min(total, float(h["end_time"]) + 60)) for h in top]
    if args.comments:
        for t, _, _ in comment_mentions(src, meta)[:40]:
            wins.append((max(0.0, t - 180), min(total, t + 180)))
    if not wins:
        return None
    wins.sort()
    merged = [list(wins[0])]
    for a, b in wins[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    scan = sum(b - a for a, b in merged)
    log(f"Marathon stream ({fmt_time(total).split('.')[0]}): scanning {len(merged)} hot windows "
        f"({fmt_time(scan).split('.')[0]}) picked from Most replayed + comments, not the whole stream")
    return [tuple(w) for w in merged]


def pick_mode(args, src: str) -> str:
    """'smart' (audio-first, for long Twitch/Kick streams) or 'full' (download + scan, for short videos)."""
    if args.mode in ("smart", "twitch"):
        log("Mode: Twitch / long stream -> Smart scan")
        return "smart"
    if args.mode in ("full", "youtube"):
        log("Mode: YouTube / short video -> full scan")
        return "full"
    # auto: decide by how much we would have to download
    try:
        import yt_dlp
        with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
            total = float(ydl.extract_info(src, download=False).get("duration") or 0)
    except Exception:
        total = 0
    s0, e0 = parse_time(args.start) or 0, parse_time(args.end) or total
    span = (e0 or 0) - s0
    smart = span > 45 * 60 or (total == 0 and re.search(r"twitch\.tv|kick\.com", src))
    log(f"Mode: auto -> {'Smart scan (long stream)' if smart else 'full scan (short video)'}"
        + (f", {fmt_time(span).split('.')[0]} to scan" if span > 0 else ""))
    return "smart" if smart else "full"


def preview_stats(src: str, t: float, workdir: Path) -> dict | None:
    """Download a ~10 s lowest-quality video snippet around t and measure how much the picture moves."""
    import yt_dlp
    from yt_dlp.utils import download_range_func
    out = workdir / f"motion_{int(t * 10)}"
    a, b = max(0.0, t - MOTION_BEFORE), t + MOTION_AFTER
    opts = {"format": "worstvideo[vcodec!=none]/worst[vcodec!=none]/worst",
            "outtmpl": str(out) + ".%(ext)s", "quiet": True, "noprogress": True,
            "download_ranges": download_range_func(None, [(a, b)])}
    if os.path.isabs(FFMPEG):
        opts["ffmpeg_location"] = str(Path(FFMPEG).parent)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([src])
        files = [f for f in workdir.glob(out.name + ".*") if not f.name.endswith((".part", ".ytdl"))]
        if not files:
            return None
        v = gameplay_stats(str(files[0]))
        for f in workdir.glob(out.name + ".*"):
            f.unlink(missing_ok=True)
        return v
    except Exception as e:  # never let the preview break a run
        log(f"  (motion preview skipped at {fmt_time(t).split('.')[0]}: {type(e).__name__})")
        return None


def _download_audio(src: str, a: float, b: float, workdir: Path, name: str) -> Path | None:
    import yt_dlp
    from yt_dlp.utils import download_range_func
    opts = {"format": "ba/bestaudio/worst", "outtmpl": str(workdir / f"{name}.%(ext)s"), "quiet": True,
            "noprogress": True, "download_ranges": download_range_func(None, [(max(0.0, a), b)])}
    if os.path.isabs(FFMPEG):
        opts["ffmpeg_location"] = str(Path(FFMPEG).parent)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([src])
    files = [f for f in workdir.glob(name + ".*") if not f.name.endswith((".part", ".ytdl"))]
    return files[0] if files else None


def _sig(bands, peak_rel):
    i0, i1 = int((peak_rel - 0.5) / HOP), int((peak_rel + 1.5) / HOP)
    seg = bands[max(0, i0):max(0, i1)] if bands is not None else []
    if len(seg) < 3:
        return None
    v = (seg - seg.mean()).ravel()
    return v / (np.linalg.norm(v) + 1e-9)


def smart_scan(args, tr, src: str, workdir: Path, start=None, end=None, windows=None,
               cache_root: Path | None = None) -> list[float]:
    """Audio-only pass over a long stream: find the best moments without downloading the video.
    Works in chunks (default 90 min): each chunk's audio is downloaded, analysed, cached in the output folder and
    deleted - so 24 h marathons fit on a small disk and a rerun resumes from the last finished chunk.
    Returns absolute timestamps (seconds) of the top moments."""
    import time
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        sys.exit("Smart scan needs yt-dlp (pip install yt-dlp).")
    meta = fetch_meta(src)
    total = float(meta.get("duration") or 0)
    s0 = start or 0.0
    e0 = min(end, total) if (end and total) else (end or total or 3600.0)
    if windows is None:
        windows = [(s0, e0)]
    step = max(60.0, args.chunk_min * 60.0)
    chunks = []
    for a, b in windows:
        t = a
        while t < b - 1:
            chunks.append((t, min(b, t + step)))
            t += step
    scan_len = sum(b - a for a, b in chunks)
    log(f"Smart scan: '{meta.get('title', '')}' ({fmt_time(total).split('.')[0]}) - listening to "
        f"{fmt_time(scan_len).split('.')[0]} of audio in {len(chunks)} chunk(s), ~{0.07 * scan_len / 3600:.2f} GB "
        f"in total but only one chunk on disk at a time")
    vid = re.sub(r"[^\w-]", "_", str(meta.get("id") or abs(hash(src))))[:60]
    cache = (cache_root or workdir) / ".clipforge_cache" / vid
    cache.mkdir(parents=True, exist_ok=True)
    chat_full = (chat_rate(src, meta, workdir, int((total or e0) / HOP) + 1, 0.0)
                 if getattr(args, "chat_peaks", False) and total and total <= 2 * 3600 else None)
    n_cand = args.num * 4 if tr else args.num * 3
    parts, t_start, fresh = [], time.time(), 0
    for k, (a, b) in enumerate(chunks, 1):
        cf = cache / f"chunk_{int(a)}_{int(b)}.npz"
        eta = ""
        if fresh:
            left = (time.time() - t_start) / fresh * sum(1 for x, y in chunks[k - 1:]
                                                         if not (cache / f"chunk_{int(x)}_{int(y)}.npz").exists())
            eta = f", ~{left / 60:.0f} min left"
        if cf.exists():
            log(f"  chunk {k}/{len(chunks)} ({fmt_time(a).split('.')[0]}-{fmt_time(b).split('.')[0]}): "
                f"already done (resumed)")
            d = np.load(cf)
            parts.append((a, d["loud"], d["bright"], d["boom"], d["bands"]))
        else:
            log(f"  chunk {k}/{len(chunks)} ({fmt_time(a).split('.')[0]}-{fmt_time(b).split('.')[0]}): "
                f"downloading + listening{eta}")
            ensure_space(workdir, 0.09e9 * (b - a) / 3600 * 1.3 + 2e8, f"Audio chunk {k}")
            f = _download_audio(src, a, b, workdir, f"chunk_{k}")
            if not f:
                log(f"  chunk {k}: audio download failed - skipped")
                continue
            loud, bright, boom = analyze_audio(str(f), probe(str(f))["duration"])
            np.savez_compressed(cf, loud=loud, bright=bright, boom=boom, bands=LAST_BANDS)
            parts.append((a, loud, bright, boom, LAST_BANDS))
            f.unlink(missing_ok=True)
            fresh += 1
    parts = [p_ for p_ in parts if len(p_[1]) >= 10]
    if not parts:
        return []
    # judge all chunks TOGETHER (one loudness scale for the whole stream), then map back to real times
    loud = np.concatenate([p_[1] for p_ in parts])
    bright = np.concatenate([p_[2] for p_ in parts])
    boom = np.concatenate([p_[3] for p_ in parts])
    bands = np.concatenate([p_[4] for p_ in parts])
    tvec = np.concatenate([p_[0] + np.arange(len(p_[1])) * HOP for p_ in parts])
    score, _ = excitement_curve(loud, bright, None, boom)
    if chat_full is not None:
        zc = np.clip(robust_z(smooth(chat_full, 3.0)), -2, 6)
        idx = np.clip((tvec / HOP).astype(int), 0, len(zc) - 1)
        score = score + 0.8 * zc[idx]
    # chunk joins (and the very start) create fake jumps: no moments in the first 6 s after a join
    pos = 0
    for a_, l_, *_ in parts:
        prev_end = tvec[pos - 1] + HOP if pos else None
        if prev_end is None or abs(prev_end - a_) > 1.0:
            score[pos:pos + int(6 / HOP)] = score.min()
        pos += len(l_)
    cands = []
    for c in pick_moments(score, len(loud) * HOP, n_cand, args.length, gap=20.0):
        c.sig = _sig(bands, c.peak)
        i = min(len(tvec) - 1, int(c.peak / HOP))
        shift = tvec[i] - c.peak
        c.start, c.end, c.peak = c.start + shift, c.end + shift, c.peak + shift
        cands.append(c)
    cands.sort(key=lambda c: c.score, reverse=True)
    cands = cands[:n_cand]
    if tr:
        log(f"  checking what was said in the top {len(cands)} moments (small audio snippets) ...")
        for i, c in enumerate(cands, 1):
            print(f"\r[clipforge]   {i}/{len(cands)}", end="", flush=True)
            sa = max(0.0, c.start - 6)
            f = _download_audio(src, sa, c.end + 6, workdir, f"snip_{i}")
            if not f:
                continue
            sd = probe(str(f))["duration"]
            c2 = Clip(start=c.start - sa, end=c.end - sa, peak=c.peak - sa, score=c.score)
            enrich_with_transcript(c2, tr, str(f), sd, args.min_len, args.max_len, workdir)
            c.score, c.hype_hits, c.text = c2.score, c2.hype_hits, c2.text
            f.unlink(missing_ok=True)
        print()
    # stream alerts: same sound fingerprint as another candidate
    for c in cands:
        twins = sum(1 for o in cands if o is not c and c.sig is not None and o.sig is not None
                    and len(o.sig) == len(c.sig) and float(c.sig @ o.sig) > 0.97)
        if twins:
            c.score -= 2.5
            log(f"  {fmt_time(c.peak).split('.')[0]}: same sound as {twins} other moment(s) (stream alert?) "
                f"-> ranked down")
    cands.sort(key=lambda c: c.score, reverse=True)
    if args.motion_check:
        probe_n = min(len(cands), args.num * 3)
        log(f"  checking the gameplay in the top {probe_n} moments (tiny 160p previews) ...")
        for c in cands[:probe_n]:
            apply_gameplay(c, preview_stats(src, c.peak, workdir), 0.0)
        cands = cands[:probe_n]   # only moments whose gameplay we actually checked
        cands.sort(key=lambda c: c.score, reverse=True)
    chosen = []
    for c in cands:
        if all(abs(c.peak - o.peak) > args.length for o in chosen):
            chosen.append(c)
        if len(chosen) >= args.num:
            break
    moments = sorted(c.peak for c in chosen)
    log("  best moments found: " + ", ".join(fmt_time(m).split(".")[0] for m in moments))
    return moments


def remove_dir(d: Path):
    """Delete a folder; retry because Windows keeps files locked for a moment after a process exits."""
    import time
    for _ in range(10):
        shutil.rmtree(d, ignore_errors=True)
        if not d.exists():
            return True
        time.sleep(1)
    return False


def clean_leftovers(base: Path):
    """Remove temp folders left behind by earlier runs that crashed."""
    for d in list(base.glob("clipforge_*")) + list(Path(tempfile.gettempdir()).glob("clipforge_*")):
        if d.is_dir():
            remove_dir(d)


# ----------------------------------------------------------------------------- analysis
LAST_BANDS = None   # (hops, 16) log band energies from the last analyze_audio call - sound fingerprints


def alert_duplicates(cands, bands, offset=0.0, thresh=0.97):
    """Stream alerts (donations, subs, TTS jingles) are the SAME sound every time. Candidates whose 2-second
    sound fingerprint matches another candidate's almost exactly are ranked down."""
    if bands is None or len(cands) < 2:
        return
    sigs = []
    for c in cands:
        i0, i1 = int((c.peak - 0.5) / HOP), int((c.peak + 1.5) / HOP)
        seg = bands[max(0, i0):max(0, i1)]
        if len(seg) < 3:
            sigs.append(None)
            continue
        v = (seg - seg.mean()).ravel()
        sigs.append(v / (np.linalg.norm(v) + 1e-9))
    for i, c in enumerate(cands):
        if sigs[i] is None:
            continue
        twins = sum(1 for j, o in enumerate(sigs) if j != i and o is not None and len(o) == len(sigs[i])
                    and float(sigs[i] @ o) > thresh)
        if twins:
            c.score -= 2.5
            c.hype_hits = c.hype_hits + ["repeated sound (alert?)"]
            log(f"  {fmt_time(offset + c.peak).split('.')[0]}: same sound as {twins} other moment(s) "
                f"(stream alert?) -> ranked down")


def analyze_audio(path: str, duration: float):
    """Stream audio through ffmpeg (low memory, works on 10h+ VODs)."""
    sr = 8000
    n = int(sr * HOP)
    proc = subprocess.Popen(**NOWIN, args=[FFMPEG, "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr),
                             "-f", "s16le", "-"], stdout=subprocess.PIPE)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    hi_mask = freqs > 1000
    low_mask = (freqs > 25) & (freqs < 150)   # voices sit above this; explosions / crashes / bass hits don't
    edges = np.geomspace(100, 3900, 17)
    band_idx = [np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0] for i in range(16)]
    bands = []
    win = np.hanning(n).astype(np.float32)
    loud, bright, boom = [], [], []
    buf = b""
    total = max(1, int(duration / HOP))
    while True:
        chunk = proc.stdout.read(n * 2 * 600)
        if not chunk:
            break
        buf += chunk
        k = len(buf) // (n * 2)
        if not k:
            continue
        frames = np.frombuffer(buf[:k * n * 2], dtype=np.int16).astype(np.float32).reshape(k, n) / 32768
        buf = buf[k * n * 2:]
        rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
        loud.extend(20 * np.log10(rms + 1e-6))
        spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
        bright.extend(spec[:, hi_mask].sum(1) / (spec.sum(1) + 1e-10))
        boom.extend(10 * np.log10(spec[:, low_mask].sum(1) + 1e-9))
        bands.extend(np.stack([np.log10(spec[:, ix].sum(1) + 1e-9) for ix in band_idx], axis=1).astype(np.float32))
        pct = min(100, len(loud) * 100 // total)
        print(f"\r[clipforge]   audio analysis {pct:3d}%", end="", flush=True)
    proc.wait()
    print()
    global LAST_BANDS
    LAST_BANDS = np.array(bands, dtype=np.float32).reshape(-1, 16)
    return (np.array(loud, dtype=np.float32), np.array(bright, dtype=np.float32),
            np.array(boom, dtype=np.float32))


def analyze_scenes(path: str, n_hops: int, fast: bool) -> np.ndarray:
    cmd = [FFMPEG, "-hide_banner", "-nostats"]
    if fast:
        cmd += ["-skip_frame", "nokey"]
    cmd += ["-i", path, "-an", "-sn", "-vf",
            "scale=160:-2,select='gt(scene\\,0.30)',showinfo", "-f", "null", "-"]
    proc = subprocess.Popen(**NOWIN, args=cmd, stderr=subprocess.PIPE, text=True, errors="replace")
    counts = np.zeros(n_hops, dtype=np.float32)
    pat = re.compile(r"pts_time:([\d.]+)")
    for line in proc.stderr:
        m = pat.search(line)
        if m:
            i = int(float(m.group(1)) / HOP)
            if 0 <= i < n_hops:
                counts[i] += 1
    proc.wait()
    return counts


def _spike(x, window_s=10.0):
    """How far above its own previous ~10 s average a signal jumps (only upward jumps count)."""
    n = len(x)
    c = np.concatenate([[0], np.cumsum(x)])
    w = int(window_s / HOP)
    idx = np.arange(n)
    lo = np.maximum(0, idx - w)
    prev_mean = np.where(idx > 0, (c[idx] - c[lo]) / np.maximum(1, idx - lo), x)
    return np.clip(x - prev_mean, 0, None)


def excitement_curve(loud, bright, scenes, boom=None):
    n = len(loud)
    zl = np.clip(robust_z(smooth(loud, 1.0)), -3, 6)
    zs = np.clip(robust_z(smooth(_spike(loud), 1.0)), -3, 6)
    zb = np.clip(robust_z(smooth(bright, 1.0)), -3, 6)
    zc = np.clip(robust_z(smooth(scenes[:n], 2.0)), -3, 6) if scenes is not None else 0
    # game events: sudden deep-bass hits (explosions, crashes, gunfire) - a streamer's voice barely moves this
    zg = np.clip(robust_z(smooth(_spike(boom[:n]), 0.8)), -3, 6) if boom is not None else 0
    # crashouts: loud for a long time (rage / yelling / laughing fits), not a single 1-second "wtf"
    zsus = np.clip(robust_z(smooth(loud, 4.0)), 0, 6)
    # sudden jumps (reactions, screams, crashes) matter more than steady loud game music / cutscenes
    score = 0.20 * zl + 0.35 * zs + 0.20 * zg + 0.20 * zsus + 0.05 * zb + 0.10 * zc
    silent = loud < np.percentile(loud, 25)
    return smooth(score, 1.5), silent


# ----------------------------------------------------------------------------- clips
@dataclass
class Clip:
    start: float
    end: float
    peak: float
    score: float
    title: str = ""
    text: str = ""
    words: list = field(default_factory=list)      # (start, end, word) absolute seconds
    segments: list = field(default_factory=list)   # (start, end, text) absolute seconds
    hype_hits: list = field(default_factory=list)
    motion: float | None = None
    cold_open: bool = False
    sig: object = None
    all_words: list = field(default_factory=list)
    all_segs: list = field(default_factory=list)
    payoff: float | None = None
    cut_why: str = ""
    peak_why: str = ""
    viral_score: int = 0
    viral_why: str = ""
    ai_hook_title: str = ""
    ai_titles: list = field(default_factory=list)
    ai_pinned_comment: str = ""
    framing: dict | None = None
    orig_start: float | None = None
    orig_end: float | None = None
    orig_peak: float | None = None

    @property
    def dur(self):
        return self.end - self.start


def pick_moments(score, duration, n, length, gap=3.0, peak_pos=0.65):
    chosen: list[Clip] = []
    for i in np.argsort(score)[::-1]:
        t = i * HOP
        s = t - peak_pos * length
        e = s + length
        if s < 0:
            s, e = 0.0, min(length, duration)
        if e > duration:
            e, s = duration, max(0.0, duration - length)
        if any(s < c.end + gap and e > c.start - gap for c in chosen):
            continue
        lo, hi = int(s / HOP), max(int(s / HOP) + 1, int(e / HOP))
        win_score = float(score[i] * 0.6 + np.mean(score[lo:hi]) * 0.4)
        chosen.append(Clip(start=s, end=e, peak=t, score=win_score))
        if len(chosen) >= n:
            break
    return chosen


def snap_to_silence(clip: Clip, silent, duration, min_len, max_len):
    def nearest_quiet(t, before, after):
        best = None
        for j in range(int((t - before) / HOP), int((t + after) / HOP) + 1):
            if 0 <= j < len(silent) and silent[j]:
                if best is None or abs(j * HOP - t) < abs(best - t):
                    best = j * HOP
        return t if best is None else best
    s = nearest_quiet(clip.start, 2.5, 1.0)
    e = nearest_quiet(clip.end, 1.0, 2.5)
    if min_len <= e - s <= max_len and s < clip.peak < e:
        clip.start, clip.end = max(0.0, s), min(duration, e)


class Transcriber:
    def __init__(self, model_name: str, language: str | None, hinglish: bool = False):
        from faster_whisper import WhisperModel  # noqa
        device, ctype = "cpu", "int8"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                device, ctype = "cuda", "float16"
        except Exception:
            pass
        if device == "cpu" and model_name.startswith(("medium", "large")) and not os.environ.get("CLIPFORGE_FORCE_MODEL"):
            log(f"  '{model_name}' is very slow without a graphics card (~5 min per 30 s here) -> using 'base'")
            model_name = "base"
        log(f"Loading Whisper '{model_name}' on {device} (first time: downloads the model, can take a few "
            f"minutes with no progress shown) ...")
        self.model = WhisperModel(model_name, device=device, compute_type=ctype)
        self.hinglish = bool(hinglish)
        self.language = "hi" if (hinglish and not language) else language

    def transcribe(self, src: str, start: float, end: float, workdir: Path):
        wav = workdir / f"seg_{start:.1f}.wav"
        run([FFMPEG, "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}",
             "-i", src, "-vn", "-ac", "1", "-ar", "16000", str(wav)])
        segs, _ = self.model.transcribe(str(wav), word_timestamps=True, vad_filter=True,
                                        language=self.language)
        words, segments = [], []
        for sg in segs:
            stxt = devanagari_to_hinglish(sg.text.strip()) if self.hinglish else sg.text.strip()
            segments.append((start + sg.start, start + sg.end, stxt))
            for w in (sg.words or []):
                wtxt = devanagari_to_hinglish(w.word.strip()) if self.hinglish else w.word.strip()
                words.append((start + w.start, start + w.end, wtxt))
        wav.unlink(missing_ok=True)
        return words, segments


_DEV_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
_DEV_MATRAS = {
    "ा": "a", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
_DEV_CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
_DEV_NUKTA = {"क": "q", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y"}


def devanagari_to_hinglish(text: str) -> str:
    """Lightweight phonetic Devanagari -> Romanized Hinglish transliterator (zero extra deps)."""
    if not text or not any("\u0900" <= ch <= "\u097f" for ch in text):
        return text
    out = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
            i += 1
        elif ch in _DEV_CONS:
            base = _DEV_CONS[ch]
            i += 1
            if i < n and text[i] == "\u093c":  # nukta
                base = _DEV_NUKTA.get(ch, base)
                i += 1
            if i < n and text[i] == "\u094d":  # halant (suppresses inherent 'a')
                out.append(base)
                i += 1
            elif i < n and text[i] in _DEV_MATRAS:
                out.append(base + _DEV_MATRAS[text[i]])
                i += 1
            else:
                # Schwa deletion at word end (e.g. 'भाई', 'मर' -> 'mar', not 'mara')
                at_end = i >= n or not ("\u0900" <= text[i] <= "\u097f")
                out.append(base if at_end else base + "a")
        elif ch in ("ं", "ँ"):
            out.append("n")
            i += 1
        elif ch == "ः":
            out.append("h")
            i += 1
        elif ch == "।":
            out.append(".")
            i += 1
        elif ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
            i += 1
        elif ch in ("\u094d", "\u093c"):
            i += 1
        else:
            out.append(ch)
            i += 1
    return re.sub(r"\s{2,}", " ", "".join(out)).strip()


def story_hook_score(text: str) -> tuple[float, list[str]]:
    """Score storytelling/YouTube-video hook strength (questions, plot turns, bold claims, Hinglish hooks)."""
    t = " " + "".join(ch if (ch.isalnum() or ch in "' " or unicodedata.category(ch).startswith("M")) else " "
                      for ch in (text or "").lower()) + " "
    hits, total = [], 0.0
    for p, w in STORY_HOOK_PHRASES.items():
        if re.search(r"(?<![\w'])" + re.escape(p) + r"(?![\w'])", t):
            hits.append(p)
            total += w
    q_marks = (text or "").count("?")
    ex_marks = (text or "").count("!")
    if q_marks:
        total += min(q_marks, 2) * 0.7
    if ex_marks:
        total += min(ex_marks, 3) * 0.4
    if re.search(r"\b(but|until|suddenly|turns out|actually|however|lekin|phir)\b", t):
        total += 0.8
    return total, hits


def compute_viral_score(clip: Clip) -> tuple[int, str]:
    """0-100 viral score + concise human reason (works 100% offline; Gemini can upgrade it if configured)."""
    if clip.viral_score and clip.viral_why:
        return clip.viral_score, clip.viral_why
    base = 48.0 + 18.0 * float(np.tanh(clip.score / 5.0))
    sh, sh_hits = story_hook_score(clip.text)
    hs, h_hits = hype_score(clip.text)
    wps = len(clip.words) / max(clip.dur, 1.0) if clip.words else 0.0
    reasons = []
    if sh >= 1.5:
        base += min(14.0, sh * 3.0)
        reasons.append("strong hook" + (f" ({sh_hits[0]})" if sh_hits else ""))
    if hs >= 1.5:
        base += min(12.0, hs * 2.2)
        reasons.append("high-energy reaction")
    if 2.0 <= wps <= 4.3:
        base += 7.0
        reasons.append("snappy pacing")
    elif wps > 0 and wps < 1.2:
        base -= 6.0
    if 18.0 <= clip.dur <= 55.0:
        base += 6.0
    if clip.segments and clip.segments[0][2].strip().endswith("?"):
        base += 4.0
        reasons.append("curiosity opener")
    score_i = int(round(min(98.0, max(35.0, base))))
    why = " + ".join(reasons[:3]) if reasons else "solid replay/audio peak"
    clip.viral_score, clip.viral_why = score_i, why
    return score_i, why


def _gemini_json_call(prompt: str, api_key: str, model: str = "gemini-2.5-flash", timeout: float = 25.0):
    """Lightweight Gemini Flash JSON call using Python stdlib urllib only (zero extra pip deps)."""
    import urllib.request
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key.strip()}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4},
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "ClipForge/2.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    txt = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(txt)


def gemini_enhance_clip(clip: Clip, meta: dict | None, api_key: str) -> None:
    """Optional AI Viral Brain: upgrades viral score, 3 viral title options, short hook banner, and pinned comment."""
    if not api_key or not clip.text.strip():
        return
    src_title = (meta or {}).get("title") or ""
    who = SOURCE_INFO.get("who") or (meta or {}).get("uploader") or ""
    prompt = (
        "You are an expert YouTube Shorts viral editor. Analyze this clip transcript and return STRICT JSON:\n"
        '{"viral_score": 0-100, "reason": "short <=10 word reason", "hook_title": "3-6 WORD ALL CAPS HOOK", '
        '"titles": ["title 1", "title 2", "title 3"], "pinned_comment": "short engaging question"}\n'
        f"Creator: {who}\nVideo title: {src_title}\nClip duration: {clip.dur:.0f}s\n"
        f"Transcript: {clip.text[:1200]}"
    )
    try:
        res = _gemini_json_call(prompt, api_key)
        if isinstance(res, dict):
            sc = res.get("viral_score")
            if isinstance(sc, (int, float)):
                clip.viral_score = int(min(99, max(1, round(sc))))
            if res.get("reason"):
                clip.viral_why = str(res["reason"]).strip()[:120]
            if res.get("hook_title"):
                clip.ai_hook_title = str(res["hook_title"]).strip().upper()[:48]
            if isinstance(res.get("titles"), list):
                clip.ai_titles = [str(t).strip() for t in res["titles"] if str(t).strip()][:3]
            if res.get("pinned_comment"):
                clip.ai_pinned_comment = str(res["pinned_comment"]).strip()[:160]
            log(f"  AI Viral Brain: {clip.viral_score}/100 ({clip.viral_why})")
    except Exception as e:
        log(f"  (AI Viral Brain skipped: {type(e).__name__})")


def gemini_pick_moments(segments: list, dur: float, meta: dict | None, n: int, api_key: str,
                        min_len: float = 15.0, max_len: float = 60.0) -> list[Clip]:
    """Optional AI Viral Brain for full YouTube videos: picks top N self-contained viral stories from transcript."""
    if not api_key or not segments:
        return []
    lines = []
    for a, b, txt in segments:
        if txt.strip():
            lines.append(f"[{a:.1f}-{b:.1f}] {txt.strip()}")
    transcript_block = "\n".join(lines)[:24000]
    src_title = (meta or {}).get("title") or ""
    who = SOURCE_INFO.get("who") or (meta or {}).get("uploader") or ""
    prompt = (
        f"You are an expert YouTube Shorts editor. Pick the top {n} most viral, self-contained moments "
        f"(complete Setup -> Climax -> Payoff, {int(min_len)}-{int(max_len)}s each, non-overlapping) from this video.\n"
        'Return STRICT JSON: {"clips": [{"start": float_sec, "end": float_sec, "peak": float_sec, '
        '"viral_score": 0-100, "reason": "short reason", "hook_title": "3-6 WORD HOOK", '
        '"titles": ["title 1", "title 2", "title 3"], "pinned_comment": "question"}]}\n'
        f"Creator: {who}\nVideo title: {src_title}\nDuration: {dur:.1f}s\nTranscript:\n{transcript_block}"
    )
    try:
        res = _gemini_json_call(prompt, api_key, timeout=35.0)
        raw_clips = res.get("clips") if isinstance(res, dict) else None
        if not isinstance(raw_clips, list):
            return []
        picked = []
        for item in raw_clips:
            try:
                s = max(0.0, float(item["start"]))
                e = min(dur, float(item["end"]))
                p = float(item.get("peak", (s + e) / 2))
                if e - s < max(8.0, min_len * 0.7) or e - s > max_len + 15.0:
                    continue
                p = min(max(s + 1.0, p), e - 1.0)
                vs = int(min(99, max(1, round(float(item.get("viral_score", 80))))))
                c_ = Clip(start=s, end=e, peak=p, score=vs / 10.0,
                          viral_score=vs, viral_why=str(item.get("reason") or "AI story pick")[:120],
                          ai_hook_title=str(item.get("hook_title") or "").strip().upper()[:48],
                          ai_titles=[str(x).strip() for x in (item.get("titles") or []) if str(x).strip()][:3],
                          ai_pinned_comment=str(item.get("pinned_comment") or "").strip()[:160])
                picked.append(c_)
            except (KeyError, TypeError, ValueError):
                continue
        if picked:
            log(f"  AI Viral Brain picked {len(picked)} self-contained story clip(s)")
        return picked[:n]
    except Exception as e:
        log(f"  (AI Viral Brain clip picker skipped: {type(e).__name__} -> using local brain)")
        return []


def hype_score(text: str):
    # keep letters of every script (Hindi Devanagari incl. vowel signs), drop punctuation
    t = " " + "".join(ch if (ch.isalnum() or ch in "' " or unicodedata.category(ch).startswith("M")) else " "
                      for ch in text.lower()) + " "
    hits, total = [], 0.0
    for p, w in HYPE_PHRASES.items():
        c = len(re.findall(r"(?<![\w'])" + re.escape(p) + r"(?![\w'])", t))
        if c:
            hits.append(p)
            total += w * min(c, 3)
    return total, hits


def enrich_with_transcript(clip: Clip, tr: Transcriber, src, duration, min_len, max_len, workdir):
    pad = 12.0 if COMPILE_STYLE["on"] else 4.0   # compilations need the setup line before the moment
    words, segs = tr.transcribe(src, max(0, clip.start - pad), min(duration, clip.end + pad), workdir)
    clip.all_words, clip.all_segs = words, segs
    # snap cut points to sentence boundaries so nobody is cut off mid-word
    starts = [s for s, _, _ in segs if clip.start - 3 <= s <= clip.start + 1.5 and s < clip.peak]
    ends = [e for _, e, _ in segs if clip.end - 2 <= e <= clip.end + 3 and e > clip.peak]
    s = min(starts, key=lambda x: abs(x - clip.start)) - 0.15 if starts else clip.start
    e = max(ends, key=lambda x: abs(x - clip.end)) + 0.35 if ends else clip.end
    if min_len <= e - s <= max_len:
        clip.start, clip.end = max(0.0, s), min(duration, e)
    clip.words = [w for w in words if w[0] >= clip.start - 0.05 and w[1] <= clip.end + 0.05]
    clip.segments = [g for g in segs if g[1] > clip.start and g[0] < clip.end]
    clip.text = " ".join(g[2] for g in clip.segments)
    hs, hits = hype_score(clip.text)
    sh, sh_hits = story_hook_score(clip.text)
    wps = len(clip.words) / max(clip.dur, 1)
    clip.hype_hits = list(dict.fromkeys(list(hits) + [h for h in sh_hits if h not in hits][:3]))
    clip.score += 0.6 * min(hs, 6) + 0.45 * min(sh, 5) + 0.25 * min(wps, 4)
    # platforms limit reach on drug talk: push those moments right down
    if re.search(r"\b(cocaine|meth|heroin|fentanyl|xanax|drugs|drug deal\w*|(sell|selling|sold|smoke|smoking)"
                 r" (crack|weed|coke)|crack (rock|house|cocaine)|weed)\b",
                 " ".join(w for a, _, w in words if clip.peak - 15 <= a <= clip.peak + 10).lower()):
        clip.score -= 4.0
        clip.hype_hits = clip.hype_hits + ["drug talk (skipped)"]
    # crashout = dense swearing / laughing / yelling around the moment, not one word
    rage = crashout_count(words, clip.peak)
    if rage >= 4:
        clip.score += 0.35 * min(rage, 8)
        clip.hype_hits = clip.hype_hits + [f"crashout x{rage}"]
    # almost nobody talking = usually game music, credits or a cutscene, not a streamer moment
    if wps < 0.7:
        clip.score -= 1.5


def crashout_count(words, peak: float) -> int:
    """How many DIFFERENT exclamations / swears (+ laughs) around the moment. 'bro bro bro' counts once."""
    keep = lambda w: "".join(ch for ch in w.lower()
                             if ch.isalnum() or ch == "'" or unicodedata.category(ch).startswith("M"))
    near = [keep(w) for a, _, w in words if peak - 10 <= a <= peak + 5]
    excl = {re.sub(r"(.)\1{2,}", r"\1\1", w) for w in near
            if re.fullmatch(r"(fuck\w*|shit\w*|bitch\w*|damn\w*|hell|wh?at+|why+|no{2,}|nah+|stop+|yo+|"
                            r"bruh+|oh+|god|omg|wait+|help+|run+|dude|"
                            r"अरे|बाप|मर|मरा|बचाओ|भागो|नहीं|तेरी|arre|bachao|bhago|nahi+)", w)}
    laughs = sum(1 for w in near if re.fullmatch(r"(ha){2,}h?|lmf?ao+|lol+|hehe+|(हा){2,}", w))
    return len(excl) + min(laughs, 3)


SWEARS = ["motherfucker", "motherfucking", "fucking", "fucked", "fucker", "fuck", "shit", "bullshit",
          "bitch", "bitches", "asshole", "dick", "pussy", "cunt", "bastard", "nigga", "niggas", "nigger",
          "damn", "goddamn", "whore", "slut"]


SLURS = re.compile(r"(?i)\b(n[i1]gg(a|as|az|er|ers|ah)|f[a@]gg?(ot|ots|s)?|retard(s|ed)?|chinks?|spics?|kikes?)\b")


def censor(text: str) -> str:
    """'WHAT THE FUCK' -> 'WHAT THE F**K' (keeps first + last letter)."""
    def rep(m):
        w = m.group(0)
        return w if len(w) <= 2 else w[0] + "*" * (len(w) - 2) + w[-1]
    text = re.sub(r"\s{2,}", " ", SLURS.sub("", text)).strip()   # slurs: gone entirely, never starred
    pat = r"(?i)\b(" + "|".join(sorted(SWEARS, key=len, reverse=True)) + r")\b"
    out = re.sub(pat, rep, text)
    # also catch swears glued to other letters, e.g. 'FUCKIN'
    return re.sub(r"(?i)fuck|shit|bitch|nigg", lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), out) \
        if re.search(r"(?i)fuck|shit|bitch|nigg", out) else out


MEME_RULES = [  # (regex on a lower-case word or 2-word phrase, sound, sticker text)
    (r"^(ha){2,}h?$|^lmf?ao+$|^lol+$|^hehe+$", None, "LMAOOO"),
    (r"^(let'?s go+|lets go+|let's goo+)$", "horn", "LET'S GOOO"),
    (r"^(oh no+|no{3,}|bruh+|oops)$", "trombone", "BRUHHH"),
    (r"^(what+|wait+|huh+|no way)$", "boom", "WHAT?!"),
    (r"^(gg|clutch|insane|ez|w)$", "horn", "W"),
]


def find_memes(words, start, D, avoid=(), max_events=2, gap=5.0):
    """Scan the transcript for meme-worthy words -> [(rel_time, sound, sticker)]."""
    toks = [(a - start, re.sub(r"[^a-z' ]", "", w.lower()).strip()) for a, _, w in words]
    cands = []
    for i, (t, w) in enumerate(toks):
        phrases = [w] + ([w + " " + toks[i + 1][1]] if i + 1 < len(toks) else [])
        for ph in phrases:
            for pat, sound, sticker in MEME_RULES:
                if ph and re.match(pat, ph):
                    cands.append((t, sound, sticker))
                    break
    out = []
    for t, sound, sticker in cands:
        if not (3.0 < t < D - 1.5):   # not while the title is on screen
            continue
        if any(a - 0.3 <= t <= b + 0.8 for a, b in avoid):
            continue
        if any(abs(t - o[0]) < gap for o in out):
            continue
        out.append((t, sound, sticker))
        if len(out) >= max_events:
            break
    return out


SOURCE_INFO = {"who": "", "game": "", "irl": False}   # filled from the link's metadata
COMPILE_STYLE = {"on": False}


def detect_game(title: str) -> str:
    t = (title or "").lower()
    for key, name in (("gta 6", "GTA 6"), ("gta vi", "GTA 6"), ("gta6", "GTA 6"), ("gta 5", "GTA 5"),
                      ("gta", "GTA"), ("minecraft", "MINECRAFT"), ("fortnite", "FORTNITE"), ("valorant", "VALORANT"),
                      ("roblox", "ROBLOX"), ("warzone", "WARZONE"), ("cs2", "CS2"), ("elden ring", "ELDEN RING"),
                      ("fifa", "FC"), ("ea fc", "FC"), ("rocket league", "ROCKET LEAGUE"), ("among us", "AMONG US")):
        if key in t:
            return name
    return ""


def make_title(clip: Clip, idx: int) -> str:
    """Title = the strongest line actually said around the moment. If nothing worth quoting was said, a neutral
    descriptive title (channel + game) - never a random hype line like 'CLUTCH MOMENT' on a fail."""
    best, best_s = None, -1.0
    for a, b, txt in clip.segments:
        words = txt.split()
        if not 3 <= len(words) <= 9:
            continue
        sc, _ = hype_score(txt)
        sc += 0.5 * txt.count("!") + 0.3 * txt.count("?")
        sc -= 0.08 * abs((a + b) / 2 - clip.peak)       # prefer what was said right at the moment
        if sc > best_s:
            best, best_s = txt, sc
    if best and best_s >= 0.3:
        t = re.sub(r"[^\w' ?!]", "", best).strip().upper()
        return f'"{t}"'
    who, game = SOURCE_INFO["who"].upper(), SOURCE_INFO["game"]
    if who and game:
        return f"{who} IN {game}"
    return who or game or ""


# ----------------------------------------------------------------------------- voice
_EDGE_OK = True


def tts(text: str, out: Path, voice: str, mood: str = "normal") -> Path | None:
    global _EDGE_OK
    try:
        if not _EDGE_OK:
            raise RuntimeError("edge-tts offline")
        import asyncio
        import edge_tts
        p = out.with_suffix(".mp3")
        rate, pitch = {"mysterious": ("-6%", "-4Hz"), "hype": ("+10%", "+2Hz")}.get(mood, ("+6%", "+0Hz"))
        asyncio.run(edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(str(p)))
        if p.exists() and p.stat().st_size > 1000:
            return p
    except Exception as e:  # offline or not installed
        try:
            out.with_suffix(".mp3").unlink(missing_ok=True)   # no empty leftovers
        except OSError:
            pass
        if _EDGE_OK:
            log(f"  edge-tts unavailable ({type(e).__name__}), using offline voice instead")
        _EDGE_OK = False
    try:
        import pyttsx3
        p = out.with_suffix(".wav")
        eng = pyttsx3.init()
        eng.save_to_file(text, str(p))
        eng.runAndWait()
        if p.exists() and p.stat().st_size > 1000:
            return p
    except Exception:
        pass
    for exe in ("espeak-ng", "espeak"):
        if shutil.which(exe):
            p = out.with_suffix(".wav")
            subprocess.run(**NOWIN, args=[exe, "-s", "165", "-w", str(p), text], capture_output=True)
            if p.exists():
                return p
    log("  no TTS engine found -> skipping voiceover (pip install edge-tts)")
    return None


# ----------------------------------------------------------------------------- captions
def pick_font(user_font: str | None) -> str:
    if user_font:
        return user_font
    prefs = ["Montserrat Black", "Arial Black", "Impact", "Inter Black", "Inter ExtraBold",
             "Anton", "DejaVu Sans"]
    if shutil.which("fc-list"):
        fams = subprocess.run(**NOWIN, args=["fc-list", ":", "family", "style"], capture_output=True,
                              text=True).stdout.lower()
        for f in prefs:
            last = f.split()[-1].lower()
            base = " ".join(f.split()[:-1]).lower() if len(f.split()) > 1 else f.lower()
            if f.lower() in fams or (base in fams and last in fams):
                return f
    return "Arial Black"


def ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass_clean(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def clean_caption_word(w: str) -> str:
    """Keep letters, digits, basic punctuation AND Unicode combining marks (fixes Devanagari/Hindi vowel stripping)."""
    return "".join(ch for ch in w if ch.isalnum() or ch in "'?!%$#-" or unicodedata.category(ch).startswith("M"))


FILLER_WORDS = {"UM", "UH", "UHH", "UMM", "ER", "ERR", "HMM"}


def build_ass(clip: Clip, W, H, font, title, outro_text, vertical, cap_color, words_per_line=3,
              clean=True, comments=None, layout="blur", stickers=None, name_tag="",
              caption_style="classic", framing_mode="crop", auto_emojis=False):
    D = clip.dur
    style_mode = (caption_style or "classic").lower()
    cs = int(H * (0.040 if vertical else 0.06))
    ts = int(H * (0.040 if vertical else 0.06))
    mv = int(H * (0.13 if vertical else 0.07))   # lower third, small: the moment is the content
    cap_align = 2
    cap_border_style = 1
    cap_back = "&H96000000"
    # Safe-zone margins on vertical Shorts/Reels: keep captions clear of right-side like/comment/share buttons
    cap_ml = 80 if vertical else 60
    cap_mr = 130 if vertical else 60
    if style_mode == "submagic" and vertical:
        cs = int(H * 0.050)
        mv = int(H * 0.24)
        words_per_line = 3
        auto_emojis = True
    elif style_mode == "hormozi" and vertical:
        cs = int(H * 0.048)
        mv = int(H * 0.23)
        words_per_line = 3
    elif style_mode == "clean" and vertical:
        cs = int(H * 0.038)
        mv = int(H * 0.14)
        words_per_line = 4
    elif style_mode == "podcast" and vertical:
        cs = int(H * 0.036)
        mv = int(H * 0.15)
        words_per_line = 4
        cap_border_style = 3
        cap_back = "&HB0101010"
    if framing_mode == "split" and vertical:     # 2-speaker split-screen: keep captions cleanly on center seam
        cap_align = 5
        mv = 0
        cap_mr = 80
    if COMPILE_STYLE["on"] and vertical:          # ranking Shorts: short centred captions
        cs, mv, cap_align = int(H * 0.048), int(H * 0.30), 2
    if layout == "stack":  # keep text off the streamer's face: put it on the seam below the facecam
        title_mv, comment_mv = int(H * 0.37), int(H * 0.45)
    else:
        title_mv, comment_mv = int(H * (0.13 if vertical else 0.06)), int(H * (0.25 if vertical else 0.2))
    hl = {"yellow": "&H0000FFFF&", "green": "&H0000FF7F&", "red": "&H004040FF&",
          "cyan": "&H00FFFF00&", "pink": "&H00B469FF&"}.get(cap_color, "&H0000FFFF&")
    cap_outline = max(5, cs // 9) if style_mode in ("submagic", "hormozi") else (
        max(8, cs // 5) if cap_border_style == 3 else max(3, cs // 12))
    cap_shadow = max(4, cs // 16) if style_mode in ("submagic", "hormozi") else (
        0 if cap_border_style == 3 else max(2, cs // 25))
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{font},{cs},&H00FFFFFF,&H000000FF,&H00000000,{cap_back},-1,0,0,0,100,100,1,0,{cap_border_style},"
        f"{cap_outline},{cap_shadow},{cap_align},{cap_ml},{cap_mr},{mv},1",
        f"Style: Title,{font},{ts},&H00101010,&H000000FF,&H0000D7FF,&H64000000,-1,0,0,0,100,100,1,0,3,"
        f"{max(8, ts // 4)},0,8,80,80,{title_mv},1",
        f"Style: Comment,{font},{int(ts * 0.9)},&H00FFFFFF,&H000000FF,&HB4000000,&H00000000,-1,0,0,0,100,100,1,0,3,"
        f"{max(8, ts // 4)},0,8,90,90,{comment_mv},1",
        f"Style: Sticker,{font},{int(ts * 1.5)},&H0000F0FF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,2,0,1,"
        f"{max(5, ts // 7)},4,5,40,40,0,1",
        f"Style: Name,{font},{int(H * 0.024)},&H00FFFFFF,&H000000FF,&H00000000,&H78000000,-1,0,0,0,100,100,1,0,3,"
        f"6,0,7,30,30,{int(H * 0.015)},1",
        f"Style: Outro,{font},{ts},&H00FFFFFF,&H000000FF,&H00000000,&H96000000,-1,0,0,0,100,100,1,0,1,"
        f"{max(3, ts // 12)},2,5,80,80,0,1",
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if title:
        lines.append(f"Dialogue: 1,{ass_time(0)},{ass_time(min(2.8, D))},Title,,0,0,0,,"
                     f"{{\\fad(120,300)\\fscx80\\fscy80\\t(0,180,\\fscx100\\fscy100)}}{ass_clean(title)}")
    # word-by-word captions, grouped into short punchy chunks
    words = [(s - clip.start, e - clip.start, clean_caption_word(w).upper())
             for s, e, w in clip.words]
    words = [w for w in words if w[2]]
    if style_mode in ("submagic", "hormozi", "podcast"):
        words = [w for w in words if w[2] not in FILLER_WORDS]
    if clean:
        words = [(a, b, censor(t)) for a, b, t in words]
        words = [w for w in words if w[2]]
        title = censor(title) if title else title
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= words_per_line or w[0] - cur[-1][1] > 0.6 or w[1] - cur[0][0] > 1.8):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    last_emoji_t = -9.0
    for ci, ch in enumerate(chunks):
        next_start = chunks[ci + 1][0][0] if ci + 1 < len(chunks) else D
        chunk_end = min(ch[-1][1] + 0.25, next_start, D)
        chunk_emoji = ""
        if auto_emojis and ch[0][0] - last_emoji_t >= 2.2:
            for _, _, wt in ch:
                key_w = re.sub(r"[^A-Z0-9]", "", wt)
                if key_w in AUTO_EMOJIS:
                    chunk_emoji = AUTO_EMOJIS[key_w]
                    last_emoji_t = ch[0][0]
                    break
        for wi, (ws, we, _) in enumerate(ch):
            ev_end = ch[wi + 1][0] if wi + 1 < len(ch) else chunk_end
            if ev_end <= ws:
                continue
            parts = []
            for k, (_, _, txt) in enumerate(ch):
                if k == wi:
                    if style_mode == "submagic":
                        parts.append(f"{{\\c{hl}\\fscx122\\fscy122\\b1}}{ass_clean(txt)}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}")
                    elif style_mode == "hormozi":
                        parts.append(f"{{\\c{hl}\\fscx116\\fscy116}}{ass_clean(txt)}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}")
                    else:
                        parts.append(f"{{\\c{hl}}}{ass_clean(txt)}{{\\c&H00FFFFFF&}}")
                else:
                    parts.append(ass_clean(txt))
            if style_mode == "submagic":
                pop = "{\\fscx118\\fscy118\\t(0,85,\\fscx100\\fscy100)}" if wi == 0 else ""
            elif style_mode == "hormozi":
                pop = "{\\fscx114\\fscy114\\t(0,85,\\fscx100\\fscy100)}" if wi == 0 else ""
            elif style_mode in ("clean", "podcast"):
                pop = ""
            else:
                pop = "{\\fscx112\\fscy112\\t(0,90,\\fscx100\\fscy100)}" if wi == 0 else ""
            line_txt = " ".join(parts)
            if chunk_emoji:
                line_txt = f"{chunk_emoji}\\N{line_txt}" if style_mode == "submagic" else f"{line_txt} {chunk_emoji}"
            lines.append(f"Dialogue: 0,{ass_time(ws)},{ass_time(ev_end)},Cap,,0,0,0,,{pop}{line_txt}")
    for cs_, ce_, ctext in (comments or []):
        lines.append(f"Dialogue: 3,{ass_time(cs_)},{ass_time(ce_)},Comment,,0,0,0,,"
                     f"{{\\fad(150,200)\\fscx90\\fscy90\\t(0,150,\\fscx100\\fscy100)}}{ass_clean(ctext)}")
    if name_tag:
        lines.append(f"Dialogue: 5,{ass_time(0)},{ass_time(D)},Name,,0,0,0,,@{ass_clean(name_tag)}")
    srnd = random.Random(int(clip.start * 10))
    for st_t, st_text in (stickers or []):
        x = int(W * srnd.uniform(0.28, 0.72))
        y = int(H * (srnd.uniform(0.40, 0.52) if layout == "stack" else srnd.uniform(0.30, 0.45)))
        rot = srnd.choice([-9, -6, 6, 9])
        lines.append(f"Dialogue: 4,{ass_time(st_t)},{ass_time(min(D, st_t + 1.1))},Sticker,,0,0,0,,"
                     f"{{\\pos({x},{y})\\frz{rot}\\fscx40\\fscy40\\t(0,120,\\fscx115\\fscy115)"
                     f"\\t(120,220,\\fscx100\\fscy100)\\fad(0,250)}}{ass_clean(st_text)}")
    if outro_text:
        lines.append(f"Dialogue: 2,{ass_time(max(0, D - 1.5))},{ass_time(D)},Outro,,0,0,0,,"
                     f"{{\\fad(200,0)}}{ass_clean(outro_text.upper())}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- render
def parse_facecam(spec: str, sw: int, sh: int):
    vals = [float(v) for v in re.split(r"[:,x ]", spec) if v]
    if len(vals) != 4:
        sys.exit("--facecam must be x:y:w:h (pixels, or fractions 0-1 of the frame)")
    if all(v <= 1.0 for v in vals):
        vals = [vals[0] * sw, vals[1] * sh, vals[2] * sw, vals[3] * sh]
    x, y, w, h = (int(v) // 2 * 2 for v in vals)
    return x, y, w, h


def find_speech_keeps(loud: np.ndarray | None, clip_start: float, clip_end: float, words: list,
                      min_silence: float = 0.65, pad: float = 0.14) -> list[tuple[float, float]]:
    """Find clip-relative [a, b] speech/action intervals, trimming dead-air silences >= min_silence seconds."""
    D = max(0.0, clip_end - clip_start)
    if D < 4.0:
        return [(0.0, D)]
    step = 0.05  # 50 ms resolution for crisp jump-cuts
    n_bins = max(1, int(np.ceil(D / step)))
    active = np.zeros(n_bins, dtype=bool)
    # 1) Mark Whisper word spans as active
    for ws, we, _ in (words or []):
        a = max(0.0, ws - clip_start - pad)
        b = min(D, we - clip_start + pad)
        if b > a:
            active[int(a / step):min(n_bins, int(np.ceil(b / step)))] = True
    # 2) Also mark loud audio frames as active (preserves reactions, laughs, music/SFX without words)
    if loud is not None and len(loud) > 0:
        i0 = max(0, int(clip_start / HOP))
        i1 = min(len(loud), int(np.ceil(clip_end / HOP)))
        sub = loud[i0:i1]
        if len(sub) >= 4:
            thresh = max(-40.0, float(np.percentile(sub, 30)) + 4.5)
            for k, val in enumerate(sub):
                if val >= thresh:
                    t0 = max(0.0, (i0 + k) * HOP - clip_start - pad)
                    t1 = min(D, (i0 + k + 1) * HOP - clip_start + pad)
                    active[int(t0 / step):min(n_bins, int(np.ceil(t1 / step)))] = True
    if not active.any() or active.all():
        return [(0.0, D)]
    # Collect active runs, then merge gaps shorter than min_silence
    runs = []
    in_run, s0 = False, 0
    for i, a in enumerate(active):
        if a and not in_run:
            in_run, s0 = True, i
        elif not a and in_run:
            runs.append([s0 * step, min(D, i * step)])
            in_run = False
    if in_run:
        runs.append([s0 * step, D])
    merged = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] < min_silence:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in merged if b - a >= 0.2]


def remap_time_for_keeps(t: float, keeps: list[tuple[float, float]]) -> float:
    """Map an original clip-relative time t to the new concatenated jump-cut timeline."""
    acc = 0.0
    for a, b in keeps:
        if t <= a:
            return acc
        if t <= b:
            return acc + (t - a)
        acc += (b - a)
    return acc


def make_viral_hook(clip: Clip) -> str:
    """Generate a punchy 3-6 word scroll-stopper hook banner from what's actually said (never generic creator name)."""
    if getattr(clip, "ai_hook_title", ""):
        return clip.ai_hook_title
    txt = (clip.text or "").strip()
    if not txt:
        return ""
    # 1) Money / huge stakes mentioned -> ultra high-CTR hook
    m_money = re.search(r"(\$[\d,]+(?:\s*(?:million|billion|thousand|k|m))?|\b\d+\s*(?:million|billion|thousand)\s*dollars?\b)", txt, re.I)
    if m_money:
        amt = m_money.group(1).upper()
        return f"WAIT FOR THIS {amt} MOMENT 😱"
    # 2) Best punchy quote (3-7 words) with hook/question/exclamation
    best, best_s = None, -1.0
    for a, b, seg in (clip.segments or []):
        ws = seg.split()
        if not 3 <= len(ws) <= 7:
            continue
        sh, _ = story_hook_score(seg)
        hs, _ = hype_score(seg)
        sc = sh * 1.4 + hs + (1.2 if "?" in seg else 0.0) + (0.6 if "!" in seg else 0.0)
        if sc > best_s:
            best, best_s = seg, sc
    if best and best_s >= 0.8:
        clean_b = re.sub(r"[^\w' ?!$-]", "", best).strip().upper()
        if 3 <= len(clean_b.split()) <= 7:
            return clean_b
    return ""


def apply_jump_cuts(src: str, info: dict, clip: Clip, loud: np.ndarray | None, cdir: Path,
                    fps: int = 30) -> tuple[str, float, bool]:
    """Trim boring dead-air pauses >= 0.75s inside a clip while preserving dramatic suspense (never under 12s or 65%)."""
    D = clip.dur
    keeps = find_speech_keeps(loud, clip.start, clip.end, clip.words, min_silence=0.75, pad=0.16)
    kept_d = sum(b - a for a, b in keeps)
    trimmed = D - kept_d
    if len(keeps) < 2 or trimmed < 0.8 or kept_d < max(12.0, 0.65 * D):
        return src, clip.start, False
    # Cap segments to avoid oversized filter graphs
    if len(keeps) > 25:
        return src, clip.start, False
    out_jc = cdir / "jumpcut.mp4"
    g = []
    has_a = info.get("has_audio", True)
    for i, (a, b) in enumerate(keeps):
        seg_d = max(0.05, b - a)
        g.append(f"[0:v]trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS[v{i}]")
        if has_a:
            fade = min(0.025, seg_d / 4.0)
            af_ = f"atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS"
            if i > 0:
                af_ += f",afade=t=in:d={fade:.3f}"
            if i < len(keeps) - 1:
                af_ += f",afade=t=out:st={max(0.0, seg_d - fade):.3f}:d={fade:.3f}"
            g.append(f"[0:a]{af_}[a{i}]")
    if has_a:
        cat = "".join(f"[v{i}][a{i}]" for i in range(len(keeps))) + f"concat=n={len(keeps)}:v=1:a=1[cv][ca]"
        maps = ["-map", "[cv]", "-map", "[ca]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    else:
        cat = "".join(f"[v{i}]" for i in range(len(keeps))) + f"concat=n={len(keeps)}:v=1:a=0[cv]"
        maps = ["-map", "[cv]"]
    g.append(cat)
    run([FFMPEG, "-y", "-v", "error", "-ss", f"{clip.start:.3f}", "-t", f"{D:.3f}",
         "-i", os.path.abspath(src), "-filter_complex", ";".join(g), *maps,
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(fps),
         str(out_jc)])
    # Remap clip metadata to the new jump-cut timeline (0 .. kept_d), preserving original times for credits/JSON
    orig_start = clip.start
    if clip.orig_start is None:
        clip.orig_start, clip.orig_end, clip.orig_peak = clip.start, clip.end, clip.peak
    new_words = []
    for ws, we, w in clip.words:
        rw0 = remap_time_for_keeps(ws - orig_start, keeps)
        rw1 = remap_time_for_keeps(we - orig_start, keeps)
        if rw1 > rw0 + 0.01:
            new_words.append((rw0, rw1, w))
    new_segs = []
    for gs, ge, txt in clip.segments:
        rg0 = remap_time_for_keeps(gs - orig_start, keeps)
        rg1 = remap_time_for_keeps(ge - orig_start, keeps)
        if rg1 > rg0 + 0.01:
            new_segs.append((rg0, rg1, txt))
    clip.words = new_words
    clip.segments = new_segs
    clip.peak = min(max(0.5, remap_time_for_keeps(clip.peak - orig_start, keeps)), max(0.6, kept_d - 0.5))
    clip.start = 0.0
    clip.end = kept_d
    log(f"  jump-cuts: trimmed {trimmed:.1f}s of dead air ({len(keeps)} cuts -> {kept_d:.1f}s)")
    return str(out_jc), 0.0, True


def video_filter(args, info, W, H, D, P, dark=None, bar=True, framing=None):
    sw, sh = info.get("width", 1920), info.get("height", 1080)
    fps = args.fps
    base = f"[0:v]setpts=PTS-STARTPTS,fps={fps},format=yuv420p"
    fmode = (framing or {}).get("mode", "crop")
    if args.layout == "landscape":
        g = f"{base},scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2[v0]"
    elif args.layout == "smart_face" and fmode == "split":
        # 2-speaker podcast / interview split-screen (top = left speaker, bottom = right speaker)
        half_h = H // 2
        lx, ly = framing.get("left", (0.28, 0.40))
        rx, ry = framing.get("right", (0.72, 0.40))
        scale_f = max(W / max(sw, 1), half_h / max(sh, 1))
        sc_w, sc_h = sw * scale_f, sh * scale_f
        slack_x = max(1.0, sc_w - W)
        slack_y = max(1.0, sc_h - half_h)
        lx_n = min(1.0, max(0.0, (lx * sc_w - W / 2.0) / slack_x))
        ly_n = min(1.0, max(0.0, (ly * sc_h - half_h * 0.42) / slack_y))
        rx_n = min(1.0, max(0.0, (rx * sc_w - W / 2.0) / slack_x))
        ry_n = min(1.0, max(0.0, (ry * sc_h - half_h * 0.42) / slack_y))
        g = (f"{base},split[s1][s2];"
             f"[s1]scale={W}:{half_h}:force_original_aspect_ratio=increase,"
             f"crop=w={W}:h={half_h}:x='(iw-ow)*{lx_n:.4f}':y='(ih-oh)*{ly_n:.4f}'[top];"
             f"[s2]scale={W}:{half_h}:force_original_aspect_ratio=increase,"
             f"crop=w={W}:h={half_h}:x='(iw-ow)*{rx_n:.4f}':y='(ih-oh)*{ry_n:.4f}'[bot];"
             f"[top][bot]vstack,drawbox=x=0:y={half_h - 2}:w=iw:h=4:color=black@0.9:t=fill[v0]")
    elif args.layout == "smart_face" and fmode == "track" and framing.get("knots"):
        x_expr = build_track_crop_expr(framing["knots"], sw, sh, W, H)
        g = (f"{base},scale={W}:{H}:force_original_aspect_ratio=increase,"
             f"crop=w={W}:h={H}:x='{x_expr}':y=0[v0]")
    elif args.layout in ("crop", "smart_face"):
        if args.hide_game_subs:   # zoom a little and drop the bottom ~14% where games print subtitles
            g = (f"{base},scale={W}:{int(H * 1.16) // 2 * 2}:force_original_aspect_ratio=increase,"
                 f"crop={W}:{H}:(iw-{W})/2:0[v0]")
        else:
            g = f"{base},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}[v0]"
    elif args.layout == "stack":
        # like top streamer Shorts: BIG facecam on top (~42% of the height, cropped to face / upper body),
        # the whole stream frame below (so the streamer's own chat overlay stays visible), blurred fill around it
        x, y, w, h = parse_facecam(args.facecam, sw, sh)
        cam_h = int(H * 0.42) // 2 * 2
        game_h = H - cam_h
        trim = ",crop=iw:ih*0.9:0:0" if args.hide_game_subs else ""   # drop the game's own subtitle line
        if args.game_fill:   # old style: zoom the game to fill the lower part (cuts the sides)
            game = (f"[b]{trim[1:] + ',' if trim else ''}scale=-2:{game_h},crop={W}:{game_h}[game];")
        else:
            game = (f"[b]{trim[1:] + ',' if trim else ''}split[g1][g2];"
                    f"[g1]scale={W // 4}:{game_h // 4}:force_original_aspect_ratio=increase,"
                    f"crop={W // 4}:{game_h // 4},boxblur=10:2,scale={W}:{game_h},eq=brightness=-0.12[gbg];"
                    f"[g2]scale={W}:{game_h}:force_original_aspect_ratio=decrease[gfg];"
                    f"[gbg][gfg]overlay=(W-w)/2:0[game];")
        g = (f"{base},split[a][b];"
             f"[a]crop={w}:{h}:{x}:{y},scale={W}:{cam_h}:force_original_aspect_ratio=increase:flags=lanczos,"
             f"crop={W}:{cam_h},unsharp=5:5:0.6[cam];"
             + game + "[cam][game]vstack[v0]")
    else:  # blur
        g = (f"{base},split[a][b];"
             f"[a]scale={W // 4}:{H // 4}:force_original_aspect_ratio=increase,crop={W // 4}:{H // 4},"
             f"boxblur=10:2,scale={W}:{H},eq=brightness=-0.08[bg];"
             f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease[fg];"
             f"[bg][fg]overlay=(W-w)/2:(H-h)/2[v0]")
    chain = "[v0]"
    if getattr(args, "video_polish", False):
        # Pro Shorts color punch + crisp sharpening (like Submagic / OpusClip)
        g += f";{chain}eq=contrast=1.05:saturation=1.10,unsharp=5:5:0.4[vp]"
        chain = "[vp]"
    dyn_zoom = getattr(args, "dynamic_zoom", False)
    if (args.zoom or dyn_zoom) and fmode != "split" and D > 2.0:
        # Peak punch-in + optional subtle periodic retention push-in (keeps talking-head Shorts visually alive)
        peak_term = f"{args.zoom:.3f}*exp(-pow((in_time-{P:.2f})/0.45\\,2))" if (args.zoom and 0.5 < P < D - 0.5) else "0"
        pulse_term = "+0.035*(0.5-0.5*cos(2*PI*in_time/7.0))" if dyn_zoom else ""
        z = f"1+{peak_term}{pulse_term}"
        zy = "ih*0.18-(ih/zoom/2)" if args.layout == "stack" else "ih/2-(ih/zoom/2)"   # stack: zoom on the face
        g += (f";{chain}zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='max(0\\,{zy})':d=1:s={W}x{H}:fps={fps}[vz]")
        chain = "[vz]"
    if dark:
        g += f";{chain}vignette=angle=PI/3:enable='between(t,{dark[0]:.2f},{dark[1]:.2f})'[vd]"
        chain = "[vd]"
    g += f";{chain}ass=subs.ass"
    if bar:
        # a full-width yellow strip that slides in from the left as the clip plays
        bh = max(6, H // 160) // 2 * 2
        g += (f"[vs];color=c=0xFFD700:s={W}x{bh}:r={fps}[bar];"
              f"[vs][bar]overlay=x='-w+w*t/{D:.3f}':y=H-h:shortest=1:eval=frame")
    g += f",fade=t=out:st={max(0, D - 0.45):.2f}:d=0.45[vout]"
    return g


def render_clip(args, src, info, clip: Clip, idx: int, outdir: Path, workdir: Path, font: str,
                loud: np.ndarray | None = None):
    cdir = workdir / f"clip{idx:02d}"
    cdir.mkdir(exist_ok=True)
    render_src = src
    render_start = clip.start
    if getattr(args, "jump_cuts", False) and not args.compile:
        try:
            render_src, render_start, _ = apply_jump_cuts(src, info, clip, loud, cdir, fps=args.fps)
        except Exception as e:
            log(f"  (jump-cuts skipped: {type(e).__name__})")
            render_src, render_start = src, clip.start
    D = clip.dur
    vertical = args.layout != "landscape"
    W, H = (1080, 1920) if vertical else (1920, 1080)
    P = clip.peak - clip.start
    framing = clip.framing
    if args.layout == "smart_face" and framing is None:
        framing = analyze_face_framing(render_src, render_start, D)
        clip.framing = framing
        log(f"  smart framing: {framing.get('mode', 'crop')}")

    hook_auto = make_viral_hook(clip) if getattr(args, "hook_banner", False) else ""
    title = args.title if args.title else (clip.ai_hook_title or hook_auto or (make_title(clip, idx) if args.auto_title else ""))
    name_for_file = title or make_title(clip, idx)
    outro = "" if args.compile else (args.outro or "")   # compilations: outro card at the end only
    if args.censor and title:
        title = censor(title)

    cmd = [FFMPEG, "-y", "-v", "error", "-stats", "-ss", f"{render_start:.3f}", "-t", f"{D:.3f}",
           "-i", os.path.abspath(render_src)]
    n_in = 1
    if info["has_audio"]:
        game = "[0:a]"
    else:
        cmd += ["-f", "lavfi", "-t", f"{D:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        game = f"[{n_in}:a]"
        n_in += 1

    # voice lines: (file, start_time); on-screen commentary: (start, end, text)
    voices, comments = [], []
    tease_window = None
    outro_file, outro_d = None, 0.0
    if outro:
        outro_file = tts(outro, cdir / "outro", args.voice)
        if outro_file:
            outro_d = probe(str(outro_file))["duration"]
    rnd = random.Random(idx * 7 + 3)
    if args.commentary != "off":
        if args.commentary == "auto":
            lines3 = [rnd.choice(COMMENT_OPENERS), rnd.choice(COMMENT_TEASES), rnd.choice(COMMENT_AFTERS)]
        else:
            lines3 = ([x.strip() for x in args.commentary.split("|")] + ["", "", ""])[:3]
        opener, tease, after = lines3
        files = {}
        for key, text in (("opener", opener), ("tease", tease), ("after", after)):
            if text:
                f_ = tts(text, cdir / f"c_{key}", args.voice, mood="mysterious")
                if f_:
                    files[key] = (f_, probe(str(f_))["duration"], text)
        end_limit = D - (outro_d + 0.6 if outro_file else 0.3)
        o_end = 0.0
        if "tease" in files:
            f_, d_, text = files["tease"]
            t_start = P - d_ - 0.25
            if t_start >= 0.3:
                if "opener" in files and 0.25 + files["opener"][1] + 0.4 > t_start:
                    files.pop("opener")  # not enough room before the moment - keep the tease
                voices.append((f_, t_start))
                comments.append((t_start, P, text))
                tease_window = (t_start, P)
        if "opener" in files:
            f_, d_, text = files["opener"]
            if 0.25 + d_ < end_limit:
                voices.append((f_, 0.25))
                comments.append((0.25, 0.25 + d_ + 0.3, text))
                o_end = 0.25 + d_
        if "after" in files:
            f_, d_, text = files["after"]
            a_start = max(P + 1.8, o_end + 0.4)
            if a_start + d_ <= end_limit:
                voices.append((f_, a_start))
                comments.append((a_start, a_start + d_ + 0.3, text))
        log(f"  commentary: {len(comments)} line(s)" + (" + suspense sound effects" if tease_window else ""))
    elif args.voiceover != "off":
        text = rnd.choice(HOOK_LINES) if args.voiceover == "auto" else args.voiceover
        v = tts(text, cdir / "hook", args.voice)
        if v:
            voices.append((v, 0.25))
    if outro_file:
        voices.append((outro_file, max(0.5, D - outro_d - 0.4)))

    memes = []
    if args.memes and clip.words:
        avoid = [(cs_, ce_) for cs_, ce_, _ in comments]
        if tease_window:
            avoid.append((P - 0.8, P + 0.8))  # the commentary boom already hits here
        memes = find_memes(clip.words, clip.start, D, avoid=avoid)
        if memes:
            log(f"  meme fx: " + ", ".join(f"{m[2]} @{m[0]:.1f}s" for m in memes))
    (cdir / "subs.ass").write_text(
        build_ass(clip, W, H, font, title, outro, vertical, args.caption_color, clean=args.censor,
                  comments=comments, layout=args.layout, stickers=[(m[0], m[2]) for m in memes],
                  name_tag=SOURCE_INFO["who"] if args.compile else "",
                  caption_style=getattr(args, "caption_style", "classic"),
                  framing_mode=(framing or {}).get("mode", "crop"),
                  auto_emojis=getattr(args, "auto_emojis", False)),
        encoding="utf-8")

    music = None
    style = (args.music or "").strip().lower().replace("built-in:", "").replace("builtin:", "").strip()
    if style in ("hype", "chill", "suspense", "auto"):
        import beats
        if style == "auto":
            style = "suspense" if clip.score < 1.5 else "hype"
        music = beats.make_beat(style, min(D + 2, 120), cdir / f"beat_{style}", seed=idx).resolve()
        log(f"  background music: built-in '{style}' beat")
    elif args.music:
        mp = Path(args.music)
        pool = [p for p in mp.iterdir() if p.suffix.lower() in (".mp3", ".wav", ".m4a", ".ogg", ".flac")] \
            if mp.is_dir() else [mp]
        if pool:
            music = random.Random(idx).choice(sorted(pool)).resolve()

    early_swears = [(a, b) for a, b, w in ((a - clip.start, b - clip.start, w) for a, b, w in clip.words)
                    if a < 5.0 and censor(re.sub(r"[^\w']", "", w)) != re.sub(r"[^\w']", "", w)] \
        if (args.censor and args.bleep) else []
    mute = "".join(f",volume=enable='between(t,{a - 0.03:.2f},{b + 0.03:.2f})':volume=0" for a, b in early_swears)
    vpolish = (",highpass=f=75,afftdn=nf=-25,equalizer=f=3200:t=q:w=1.5:g=2.5,"
               "acompressor=threshold=0.125:ratio=2.5:attack=10:release=120"
               if getattr(args, "voice_polish", False) else "")
    af = [f"{game}aresample=48000,aformat=channel_layouts=stereo{vpolish},volume={args.game_volume}{mute}[g0]"]
    g_label = "[g0]"
    mix_inputs = []
    if voices:
        vlabels = []
        for vi, (vp, vt) in enumerate(voices):
            cmd += ["-i", str(Path(vp).resolve())]
            ms = int(vt * 1000)
            af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,volume={args.voice_volume},"
                      f"adelay={ms}|{ms}[vo{vi}]")
            vlabels.append(f"[vo{vi}]")
            n_in += 1
        af.append(f"{''.join(vlabels)}amix=inputs={len(vlabels)}:normalize=0,apad=whole_dur={D:.3f},"
                  f"atrim=0:{D:.3f},asplit=3[vmix][vkey][vkey2]")
        # duck the gameplay while the narrator speaks
        af.append(f"{g_label}[vkey]sidechaincompress=threshold=0.02:ratio=8:attack=15:release=350:makeup=1[g1]")
        g_label = "[g1]"
        mix_inputs.append("[vmix]")
    if music:
        cmd += ["-stream_loop", "-1", "-i", str(music)]
        af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{D:.3f},"
                  f"volume={args.music_volume},afade=t=in:d=1.0,afade=t=out:st={max(0, D - 1.5):.2f}:d=1.5[m0]")
        n_in += 1
        af.append(f"{g_label}asplit=2[gmix][gkey]")
        key = "[gkey]"
        if voices:
            af.append("[gkey][vkey2]amix=inputs=2:normalize=0[key]")
            key = "[key]"
        # music automatically gets quieter when the game / streamer is loud
        af.append(f"[m0]{key}sidechaincompress=threshold=0.04:ratio=5:attack=30:release=600[m1]")
        mix_inputs = ["[gmix]"] + mix_inputs + ["[m1]"]
    else:
        mix_inputs = [g_label] + mix_inputs
        if voices:
            af = [a.replace("asplit=3[vmix][vkey][vkey2]", "asplit=2[vmix][vkey]") for a in af]
    if tease_window:
        import beats
        sfx = beats.make_sfx(D, tease_window[1], cdir / "sfx").resolve()
        cmd += ["-i", str(sfx)]
        af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,volume={args.sfx_volume}[sfx]")
        n_in += 1
        mix_inputs.append("[sfx]")
    swears = [(a - clip.start, b - clip.start) for a, b, w in clip.words
              if censor(re.sub(r"[^\w']", "", w)) != re.sub(r"[^\w']", "", w)]
    bleeps = [(a, b) for a, b in swears if args.bleep and a < 5.0] if args.censor else []
    if bleeps:
        import beats
        btrack = beats.make_beep_track(D, bleeps, cdir / "bleep").resolve()
        cmd += ["-i", str(btrack)]
        af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo[bleep]")
        n_in += 1
        mix_inputs.append("[bleep]")
        log(f"  bleeped {len(bleeps)} swear(s) in the first 5 s")
    meme_sounds = [(m[0], m[1]) for m in memes if m[1]]
    if meme_sounds:
        import beats
        mtrack = beats.make_meme_track(D, meme_sounds, cdir / "memes").resolve()
        cmd += ["-i", str(mtrack)]
        af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,volume={args.sfx_volume}[meme]")
        n_in += 1
        mix_inputs.append("[meme]")
    if len(mix_inputs) > 1:
        af.append(f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:normalize=0[amixed]")
        a_last = "[amixed]"
    else:
        a_last = mix_inputs[0]
    af.append(f"{a_last}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000,"
              f"afade=t=in:d=0.2,afade=t=out:st={max(0, D - 0.5):.2f}:d=0.5[aout]")

    flash = args.flash and not clip.cold_open
    post = (flash or args.replay) and 1.4 < P < D - 1.0
    graph = (video_filter(args, info, W, H, D, P, dark=tease_window,
                          bar=args.progress_bar and not post, framing=framing)
             + ";" + ";".join(af))
    (cdir / "graph.txt").write_text(graph, encoding="utf-8")  # for debugging only
    # pass the graph inline: -filter_complex_script was removed in ffmpeg 8
    safe = re.sub(r"[^\w]+", "_", name_for_file.strip('"').lower()).strip("_")[:40] or "clip"
    out = outdir / f"clip_{idx:02d}_{safe}.mp4"
    venc = ["-c:v", args.encoder]
    venc += ["-crf", str(args.crf), "-preset", args.preset] if args.encoder == "libx264" else ["-b:v", "8M"]
    main = (cdir / "main.mp4").resolve() if post else out.resolve()
    cmd += ["-filter_complex", graph, "-map", "[vout]", "-map", "[aout]",
            *venc, "-pix_fmt", "yuv420p", "-r", str(args.fps),
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", f"{D:.3f}",
            "-movflags", "+faststart", str(main)]
    run(cmd, cwd=str(cdir))
    # Smart Sharp-Face Thumbnail: scan frames around the peak and pick sharpest face frame (never mid-blink/blur)
    pick_best_thumbnail(main, P, D, out.with_suffix(".jpg"), cdir)
    if post:
        story_edit(args, main, out, cdir, W, H, D, P, font, venc, flash=flash,
                   swears=swears if (args.censor and args.bleep) else [])
    return out, title


def pick_best_thumbnail(video: Path, peak: float, dur: float, dst: Path, cdir: Path) -> None:
    """Scan 7 candidate frames around the peak in RAM (zero temp image writes/deletes -> AV friendly!)
    and save only the single sharpest frame with a clear face."""
    try:
        import cv2
        casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except Exception:
        run([FFMPEG, "-y", "-v", "error", "-ss", f"{max(0.0, peak):.2f}", "-i", str(video),
             "-frames:v", "1", "-q:v", "2", str(dst)])
        return
    a = max(0.3, peak - 2.0)
    b = min(max(a + 0.5, dur - 0.3), peak + 2.0)
    best_score, best_t = -1.0, max(0.0, peak)
    W = 360
    for t in np.linspace(a, b, 7):
        try:
            raw = subprocess.run(**NOWIN, args=[FFMPEG, "-v", "error", "-ss", f"{float(t):.2f}", "-i", str(video),
                                                 "-frames:v", "1", "-vf", f"scale={W}:-2,format=gray",
                                                 "-f", "rawvideo", "-"], capture_output=True).stdout
            if not raw:
                continue
            h = len(raw) // W
            if h < 40:
                continue
            gray = np.frombuffer(raw[:W * h], np.uint8).reshape(h, W)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            faces = casc.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(32, 32))
            sc = sharpness * (1.6 if len(faces) > 0 else 1.0)
            if sc > best_score:
                best_score, best_t = sc, float(t)
        except Exception:
            continue
    run([FFMPEG, "-y", "-v", "error", "-ss", f"{best_t:.2f}", "-i", str(video),
         "-frames:v", "1", "-q:v", "2", str(dst)])


def best_action_window(main: Path, P: float, D: float, win: float = 1.2) -> tuple[float, float]:
    """Centre (in clip time) of the ~1.2 s with the most on-screen action within [P-3, P+2], and its motion.
    Black / near-black frames never win."""
    a0, b0 = max(0.6, P - 3.0), min(D - 0.7, P + 2.0)
    if b0 - a0 < win:
        return P, 0.0
    fr = _signal_frames(str(main), "fps=10,scale=160:-2", a0, b0 - a0)[1:]
    if len(fr) < 4:
        return P, 0.0
    t = np.array([a0 + f["t"] for f in fr])
    if t.max() > b0 + 1.0:  # some builds report absolute timestamps after -ss
        t = t - t.min() + a0
    ydif = np.array([f.get("YDIF", 0.0) for f in fr])
    yavg = np.array([f.get("YAVG", 128.0) for f in fr])
    k = max(1, int(win * 10))
    best, best_c = -1.0, P
    for i in range(0, len(fr) - k + 1):
        if yavg[i:i + k].mean() < 25:      # black / loading frames
            continue
        m = float(ydif[i:i + k].mean())
        if m > best:
            best, best_c = m, float(t[i:i + k].mean())
    return (best_c, max(best, 0.0)) if best >= 0 else (P, 0.0)


def story_edit(args, main: Path, out: Path, cdir: Path, W, H, D, P, font, venc, flash=True, swears=()):
    """Flash-forward hook (+ rewind) at the start and a slow-motion instant replay after the peak."""
    fps = args.fps
    segs = []  # (video filters, audio filters, duration, label)
    hot, hot_motion = best_action_window(main, P, D)
    replay = args.replay and hot_motion >= 4.0   # only replay real on-screen action, never maps/menus/black
    if args.replay and not replay:
        log("  replay skipped: not enough on-screen action around the moment")
    if flash and hot_motion < 4.0:
        flash = False   # no clearly strong frame to open on -> no rewind gimmick
    if flash:
        a, b = hot - 0.6, hot + 0.6   # the most visually active ~1 s near the peak, not just the loudest
        fmute = "".join(f",volume=enable='between(t,{max(0, x - a) - 0.03:.2f},{y - a + 0.03:.2f})':volume=0"
                        for x, y in swears if y > a and x < b)   # the opening second is the first thing heard
        segs.append((f"trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS",
                     f"atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS{fmute}", b - a, "flash"))
        segs.append((f"trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS,reverse,setpts=0.5*PTS,fps={fps},"
                     f"noise=alls=28:allf=t,eq=saturation=0.25:contrast=1.2",
                     f"atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS,areverse,atempo=2.0,volume=0.5",
                     (b - a) / 2, "rewind"))
    rp = min(max(P, hot) + 1.2, D - 0.6) if replay else D
    segs.append((f"trim=0:{rp:.3f},setpts=PTS-STARTPTS", f"atrim=0:{rp:.3f},asetpts=PTS-STARTPTS", rp, "mainA"))
    if replay:
        a, b = max(0.0, hot - 0.6), hot + 0.6   # short: 1.2 s of action -> 2.4 s slow-mo
        zw = int(W * 1.18) // 2 * 2
        segs.append((f"trim={a:.3f}:{b:.3f},setpts=2.0*(PTS-STARTPTS),fps={fps},scale={zw}:-2,crop={W}:{H},"
                     f"vignette=angle=PI/3.5",
                     f"atrim={a:.3f}:{b:.3f},asetpts=PTS-STARTPTS,atempo=0.5", (b - a) * 2, "replay"))
        if D - rp > 0.05:
            segs.append((f"trim={rp:.3f}:{D:.3f},setpts=PTS-STARTPTS",
                         f"atrim={rp:.3f}:{D:.3f},asetpts=PTS-STARTPTS", D - rp, "mainB"))
    n = len(segs)
    total = sum(x[2] for x in segs)
    # overlay text for rewind / replay segments
    ts = int(H * 0.045)
    ev, t = [], 0.0
    for vf, af_, d, label in segs:
        if label == "rewind":
            ev.append(f"Dialogue: 0,{ass_time(t)},{ass_time(t + d)},Tag,,0,0,0,,{{\\fad(0,80)}}<< REWIND")
        if label == "replay":
            ev.append(f"Dialogue: 0,{ass_time(t)},{ass_time(t + d)},Tag,,0,0,0,,"
                      f"{{\\t(0,300,\\alpha&H40&)\\t(300,600,\\alpha&H00&)}}REPLAY")
            ev.append(f"Dialogue: 0,{ass_time(t)},{ass_time(t + d)},Slow,,0,0,0,,SLOW MO")
        t += d
    ass = "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Tag,{font},{ts},&H00FFFFFF,&H000000FF,&H002020E0,&H00000000,-1,0,0,0,100,100,2,0,3,"
        f"{max(8, ts // 4)},0,7,50,50,{int(H * 0.06)},1",
        f"Style: Slow,{font},{int(ts * 0.6)},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,2,0,1,"
        f"3,0,7,55,50,{int(H * 0.06) + ts + 30},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", *ev, ""])
    (cdir / "story.ass").write_text(ass, encoding="utf-8")
    g = [f"[0:v]split={n}" + "".join(f"[v{i}]" for i in range(n)),
         f"[0:a]asplit={n}" + "".join(f"[a{i}]" for i in range(n))]
    for i, (vf, af_, d, label) in enumerate(segs):
        g.append(f"[v{i}]{vf},setsar=1,format=yuv420p[sv{i}]")
        g.append(f"[a{i}]{af_},aresample=48000[sa{i}]")
    g.append("".join(f"[sv{i}][sa{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[cv][ca]")
    vchain = "[cv]ass=story.ass"
    if args.progress_bar:
        bh = max(6, H // 160) // 2 * 2
        g.append(f"{vchain}[cvs]")
        g.append(f"color=c=0xFFD700:s={W}x{bh}:r={fps}[bar]")
        g.append(f"[cvs][bar]overlay=x='-w+w*t/{total:.3f}':y=H-h:shortest=1:eval=frame[vout]")
    else:
        g.append(f"{vchain}[vout]")
    g.append("[ca]alimiter=limit=0.89[aout]")
    run([FFMPEG, "-y", "-v", "error", "-i", str(main), "-filter_complex", ";".join(g),
         "-map", "[vout]", "-map", "[aout]", *venc, "-pix_fmt", "yuv420p", "-r", str(fps),
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(out.resolve())],
        cwd=str(cdir))
    log(f"  story edit: " + " + ".join(x[3] for x in segs) + f" = {total:.1f}s")


# max video length per platform (seconds)
PLATFORMS = {
    "youtube": ("YouTube_Shorts", 180),
    "insta": ("Instagram_Reels", 180),
    "snap": ("Snapchat_Spotlight", 60),
}


def concat(clips: list[Path], out: Path, workdir: Path) -> Path:
    lst = workdir / f"concat_{out.stem}.txt"
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in clips), encoding="utf-8")
    run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-c", "copy", "-movflags", "+faststart", str(out)])
    return out


COUNTRIES = ["China", "Japan", "Korea", "Brazil", "India", "Dubai", "Mexico", "Germany", "London", "Paris",
             "Malaysia", "Singapore", "Taiwan", "Cambodia", "Pakistan", "Bangladesh", "Netherlands", "Poland",
             "Chile", "Peru", "Kenya", "Morocco",
             "France", "Spain", "Italy", "Australia", "Nigeria", "Ghana", "Africa", "Egypt", "Thailand", "Vietnam",
             "Philippines", "Indonesia", "Argentina", "Colombia", "Portugal", "Norway", "Sweden", "Russia", "Canada"]


CONTINENT = {"Asia": {"China", "Japan", "Korea", "India", "Dubai", "Thailand", "Vietnam", "Philippines", "Indonesia",
                      "Malaysia", "Singapore", "Taiwan", "Cambodia", "Pakistan", "Bangladesh"},
             "Europe": {"Germany", "London", "Paris", "France", "Spain", "Italy", "Portugal", "Norway", "Sweden",
                        "Russia", "Netherlands", "Poland"},
             "South America": {"Brazil", "Argentina", "Colombia", "Chile", "Peru"},
             "Africa": {"Nigeria", "Ghana", "Africa", "Egypt", "Kenya", "Morocco"}}


def continent_of(places: list) -> str:
    conts = {next((c for c, members in CONTINENT.items() if p in members), None) for p in places}
    return conts.pop() if len(conts) == 1 and None not in conts else ""


MOODS = {   # mood -> (stings, sticker, sticker colour (ASS BGR), dark vignette?, label ideas)
    "shock": (["skull", "v_ohno", "boom", "dun"], "💀", "&H00FFFFFF&", True, ["No Way", "Total Shock", "Jump Scare", "Jaw Drop"]),
    "funny": (["v_bruh", "trombone", "boing"], "😭", "&H0000E5FF&", False, ["Can't Stop Laughing", "Biggest Fail", "Bro Lost It", "Instant Regret", "Comedy Gold"]),
    "hype": (["horn", "v_ooh", "boom"], "🔥", "&H000080FF&", False, ["Crowd Goes Crazy", "Pure Chaos", "Crowd Swarm", "Insane Hype", "Peak Energy", "Goes Viral"]),
    "awkward": (["crickets", "v_nah", "scratch"], "😐", "&H00FFFFFF&", False, ["Awkward Silence", "Dead Silence", "Long Pause", "Nobody Moved", "Quiet Panic"]),
    "deal": (["cash", "scratch"], "💸", "&H0000E000&", False, ["Haggle King", "Best Deal Ever", "Price Shock"]),
    "wholesome": (["v_aww", "chime"], "❤️", "&H004040FF&", False, ["Wholesome Moment", "Made Their Day", "Pure Love", "Heart Melted"]),
}


CROWD_RE = (r"crowd|fans|swarm|mob\b|chasing|chased|security|stampede|so many people|everyone'?s here|"
            r"they'?re running at|get back|move back")
DEAL_RE = r"how much|price|bargain|haggl|cheap|expensive|discount|dollars?|rupees?|pesos?|i'?ll pay|buy it|bought"
DANGER_RE = r"\bfell\b|\bfall\b|almost (died|fell|got hit)|watch out|careful|crash(ed)?|hit me|bleeding|hurt|slipped"


STICKER_POOL = [("💀", "&H00FFFFFF&"), ("😭", "&H0000E5FF&"), ("🔥", "&H000080FF&"), ("😱", "&H0000E5FF&"),
                ("🤯", "&H000080FF&"), ("👑", "&H0000D7FF&"), ("😐", "&H00FFFFFF&"), ("💸", "&H0000E000&"),
                ("❤️", "&H004040FF&"), ("⚡", "&H0000FFFF&")]


def moment_mood(m: dict) -> str:
    """What kind of moment is this (picks the end sting, sticker and label)."""
    text = ((m.get("text") or "") + " " + " ".join(m.get("hits") or [])).lower()
    if re.search(DEAL_RE, text):
        return "deal"
    if re.search(CROWD_RE, text):
        return "hype"
    if re.search(DANGER_RE, text):
        return "shock"
    if re.search(r"\b(ha){2,}|lmao|lol|bruh|fail|हाहा|oops", text):
        return "funny"
    if re.search(r"aww|love you|thank you|cute|wholesome|so sweet|hug", text):
        return "wholesome"
    if re.search(r"oh my god|what the|no way|wtf|scream|scary|bachao|मर|बचाओ|crashout|f\*\*k|fuck|shit", text):
        return "shock"
    if re.search(r"let'?s go|insane|goat|w\b|yes+|hype|chat|king|crazy", text):
        return "hype"
    return "hype" if m.get("score", 0) > 1.0 else "awkward"


def moment_label(m: dict, used: set) -> str:
    """2-4 word label that matches what happens (danger labels only when there was real danger)."""
    text = (m.get("text") or "").lower()
    if re.search(DEAL_RE, text):
        pool = ["Haggle King", "Best Deal Ever", "Price Shock", "Bargain Master"]
    elif re.search(CROWD_RE, text):
        pool = ["Crowd Swarm", "Fans Go Crazy", "Mobbed By Fans", "Chased By Crowd"]
    elif m["mood"] == "shock" and re.search(DANGER_RE, text):
        pool = ["Close Call", "Almost Died", "Pure Panic"]
    elif m["mood"] == "shock":
        pool = ["No Way", "Total Shock", "Can't Believe It", "Jaw Drop"]
    elif re.search(r"crazy|insane|wild", text):
        pool = ["This Is Crazy", "Pure Chaos", "Insane Scenes", "Peak Energy"]
    else:
        pool = [x for x in MOODS[m["mood"]][4] if x not in ("Close Call", "Almost Died", "Crowd Swarm")]
    ideas = [x for x in pool if x not in used] or [x for x in MOODS[m["mood"]][4] if x not in used] or pool
    return ideas[0]


VOICE_HITS = {   # meme voice hits made with the natural (edge-tts) voices + pitch + reverb - generated, so yours to use
    "v_bruh": ("bruh", ["en-US-GuyNeural"], 0.80),
    "v_ohno": ("oh no.", ["en-US-AndrewNeural"], 0.92),
    "v_nah": ("naaah.", ["en-US-BrianNeural"], 0.88),
    "v_ooh": ("ooooooh!", ["en-US-GuyNeural", "en-US-AndrewNeural", "en-US-AriaNeural", "en-US-JennyNeural"], 1.0),
    "v_aww": ("awwww.", ["en-US-AriaNeural", "en-US-JennyNeural", "en-US-GuyNeural"], 1.0),
}
SFX_KEYWORDS = {   # your own sound folder: filename words that fit each mood (unknown names = any mood)
    "shock": ["gta 5 wasted", "wasted", "no god please no", "inception", "dramatic sound", "explosion",
              "windows error", "distorted", "vine boom", "vine", "boom", "no way", "skull", "metal pipe", "pipe",
              "oh no", "dun", "scary", "omg", "shock"],
    "funny": ["goat scream", "fart", "titanic", "rubber duck", "cartoon running", "taco bell", "crowd laughing",
              "bruh", "spongebob", "sponge", "trombone", "fahh", "fah", "laugh", "boing", "fail", "haha", "lol",
              "clown"],
    "hype": ["ninja", "easy", "shots fired", "fbi open up", "falcon punch", "mario kart", "pretty good",
             "just do it", "drum roll", "air horn", "airhorn", "horn", "technologia", "crowd", "lets go", "let s go",
             "hype", "wow", "fire", "drop", "ooh"],
    "awkward": ["crickets", "moments later", "hours later", "who are you", "what happened", "cricket", "uwu",
                "record scratch", "scratch", "huh", "awkward", "silence"],
    "deal": ["cash", "money", "ching", "coin", "register"],
    "wholesome": ["heavenly", "dolphins", "aww", "love", "chime", "heart", "cute"],
}


def _sound_name(f) -> str:
    """'Metal_Pipe-FINAL (1).mp3' -> 'metal pipe final 1' (for keyword matching)."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", Path(f).stem.lower()).split())


def make_voice_hits(workdir: Path) -> dict:
    """Natural-voice meme hits ('bruh', 'oh no', crowd 'ooooh'...). Empty if the natural voices are offline."""
    out = {}
    for key, (text, voices, pitch) in VOICE_HITS.items():
        parts = []
        for j, v in enumerate(voices):
            f = tts(text, workdir / f"{key}_{j}", v, mood="normal")
            if not f or Path(f).suffix != ".mp3":   # only the natural voices - robotic ones sound bad
                return {}
            parts.append(f)
        dst = workdir / f"{key}.wav"
        ins, flt = [], []
        for j, f in enumerate(parts):
            ins += ["-i", str(f)]
            pj = pitch * (1 + (j - len(parts) / 2) * 0.035)        # crowd: slightly different pitches/timing
            flt.append(f"[{j}:a]aresample=48000,asetrate={int(48000 * pj)},aresample=48000,"
                       f"adelay={j * 45}|{j * 45},aformat=channel_layouts=stereo[p{j}]")
        mix = "".join(f"[p{j}]" for j in range(len(parts)))
        flt.append(f"{mix}amix=inputs={len(parts)}:normalize=0,aecho=0.8:0.6:60|120:0.35|0.2,"
                   f"loudnorm=I=-12:TP=-1,aresample=48000[a]")
        run([FFMPEG, "-y", "-v", "error", *ins, "-filter_complex", ";".join(flt), "-map", "[a]", str(dst)])
        out[key] = dst
    return out


def sound_library(workdir: Path) -> dict:
    """All built-in end-of-moment sounds: name -> wav."""
    import beats
    lib = {k: beats.make_sting(k, workdir / f"sting_{k}") for k in
           ("skull", "boom", "dun", "horn", "scratch", "trombone", "boing", "crickets", "cash", "chime")}
    lib.update(make_voice_hits(workdir))
    return lib


def make_sound_pack(url: str, folder: Path, workdir: Path, tr=None, max_len: float = 3.0) -> list[Path]:
    """Video with chapters (e.g. a meme sound effects pack) -> one levelled mp3 per chapter in `folder`.
    Audio only, silence trimmed, max ~3 s each, spoken chapter-title intro removed when Whisper hears it."""
    meta = fetch_meta(url)
    chapters = meta.get("chapters") or []
    if not chapters:
        sys.exit("That video has no chapters - ClipForge needs chapters to know where each sound starts.")
    log(f"Sound pack: '{meta.get('title', '')}' - {len(chapters)} chapters. Downloading audio only ...")
    log("  Note: check the video's description for the creator's terms (many packs are 'personal use only'), "
        "and meme sounds in posted Shorts can get copyright claims.")
    audio = _download_audio(url, 0.0, float(meta.get("duration") or 0) or 1e9, workdir, "pack_audio")
    if not audio:
        sys.exit("Sound pack: audio download failed.")
    folder.mkdir(parents=True, exist_ok=True)
    made = []
    for i, ch in enumerate(chapters, 1):
        title = str(ch.get("title") or f"sound {i}").strip()
        a, b = float(ch.get("start_time") or 0), float(ch.get("end_time") or 0)
        if b <= a:
            continue
        name = re.sub(r"[^\w' ,.-]+", " ", title)          # Windows: no ? : / \\ * " < > |
        name = re.sub(r"\s+", " ", name).strip(" .")[:60] or f"sound {i}"
        cut_start = a
        if tr is not None:   # a voice saying the chapter title first? skip past it
            try:
                words, _ = tr.transcribe(str(audio), a, min(b, a + 3.5), workdir)
                said, tw = [], set(re.findall(r"[a-z0-9]+", title.lower()))
                for ws, we, w in words:
                    said.append(re.sub(r"[^a-z0-9]", "", w.lower()))
                    if tw and len(tw & set(said)) >= max(1, int(len(tw) * 0.6)):
                        cut_start = we + 0.05
                        break
            except Exception:
                pass
        raw = workdir / f"pack_{i}.wav"
        run([FFMPEG, "-y", "-v", "error", "-ss", f"{cut_start:.3f}", "-to", f"{b:.3f}", "-i", str(audio),
             "-af", "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.02,"
                    "areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,areverse",
             str(raw)])
        if not raw.exists() or probe(str(raw))["duration"] < 0.15:
            continue
        d = min(max_len, probe(str(raw))["duration"])
        dst = folder / f"{name}.mp3"
        run([FFMPEG, "-y", "-v", "error", "-i", str(raw), "-t", f"{d:.2f}", "-af",
             f"loudnorm=I=-11:TP=-1.5:LRA=11,aresample=48000,afade=t=in:d=0.01,"
             f"afade=t=out:st={max(0.0, d - 0.12):.2f}:d=0.12", "-c:a", "libmp3lame", "-q:a", "3", str(dst)])
        made.append(dst)
        log(f"  {i:2d}/{len(chapters)} {name}.mp3 ({d:.1f}s)")
        raw.unlink(missing_ok=True)
    Path(audio).unlink(missing_ok=True)
    log(f"Sound pack ready: {len(made)} sounds in {folder}")
    return made


def build_sfx_preview(outdir: Path, workdir: Path, font: str) -> Path:
    """sfx_preview.mp4: every built-in sound back to back, its name on screen - listen once, then choose."""
    import beats
    lib = sound_library(workdir)
    for k in ("riser", "whoosh", "ding", "pop", "smallboom", "basshit"):
        lib[k] = beats.make_sting(k, workdir / f"fx_{k}")
    names = list(lib)
    ev, t, files = [], 0.0, []
    for k in names:
        d = probe(str(lib[k]))["duration"] + 0.5
        ev.append(f"Dialogue: 0,{ass_time(t)},{ass_time(t + d)},A,,0,0,0,,{k.replace('v_', 'voice: ')}")
        files.append((lib[k], t))
        t += d
    (workdir / "preview.ass").write_text("\n".join([
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        f"Style: A,{font},110,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,6,0,5,40,40,0,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", *ev, ""]),
        encoding="utf-8")
    ins, flt = [], []
    for j, (f, at) in enumerate(files):
        ins += ["-i", str(Path(f).resolve())]
        ms = int(at * 1000)
        flt.append(f"[{j + 1}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms}[s{j}]")
    flt.append("".join(f"[s{j}]" for j in range(len(files))) +
               f"amix=inputs={len(files)}:normalize=0,apad=whole_dur={t:.2f},alimiter=limit=0.95[a]")
    out = outdir / "sfx_preview.mp4"
    run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-t", f"{t:.2f}", "-i", "color=c=0x202838:s=1080x1920:r=30",
         *ins, "-filter_complex", ";".join(flt) + ";[0:v]ass=preview.ass,format=yuv420p[v]",
         "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
         "-c:a", "aac", "-b:a", "192k", "-t", f"{t:.2f}", str(out.resolve())], cwd=str(workdir))
    log(f"Sound preview saved: {out} ({len(names)} sounds - names on screen)")
    return out


def moment_line(k: int, m: dict, total_n: int, fmt: str) -> str:
    """A short narrator line SPECIFIC to this moment (who, where, what happened), said before it plays."""
    who = m.get("who") or "This streamer"
    hits = " ".join(m.get("hits") or []).lower()
    text = (m.get("text") or "").lower()
    if "crashout" in hits or re.search(r"fuck|shit|bitch", text):
        what = "completely crashes out"
    elif re.search(r"\b(ha){2,}|lmao|lol|हाहा", text + " " + hits):
        what = "can't stop laughing"
    elif re.search(r"oh my god|no way|what the|wtf|मर गया|बाप रे", text):
        what = "can't believe what just happened"
    elif re.search(r"\b(run|help|bachao|bhago)\b", text):
        what = "has to run for it"
    elif re.search(r"\b(died|dead|crash|crashed|fell)\b", text):
        what = "has the worst luck"
    else:
        what = "loses it"
    where = f" in {m['place']}" if m.get("place") else ""
    if fmt == "top5":
        if k == 1:
            return "And number one... nobody was ready for this."
        return f"Number {k}. {who} {what}{where}."
    return f"{who} {what}{where}."


def build_compilation(made: list, n: int, outdir: Path, workdir: Path, fmt: str = "best-of",
                      font: str = "Arial Black", max_total: float = 90.0, keep_order: bool = False,
                      narrator: bool = False, voice: str = "en-US-BrianNeural", custom_lines: str = "",
                      stings: str = "builtin", ranking_list: bool = True, header: str = "") -> Path | None:
    """One vertical Short from the top-n moments (hard cuts).
    fmt='top5': big #N..#1 countdown cards, best LAST. fmt='best-of': no numbers, best first.
    narrator: intro card, a short line before each moment (stream audio ducked, never over the reaction),
    and an outro card. Writes a posting kit with a hook title, hashtags and credits."""
    if keep_order:   # your picks / typed timestamps: keep EVERY one, in your order, never re-ranked
        chosen = list(made)
        total = sum(m["dur"] for m in chosen)
        if len(made) < n:
            log(f"  note: asked for {n} moments but only {len(made)} could be made (see the log above)")
    else:
        pick = sorted(made, key=lambda m: m["score"], reverse=True)[:max(2, n)]
        chosen, total = [], 0.0
        for m in pick:
            if total + m["dur"] > max_total and len(chosen) >= 2:
                log(f"  dropped a lower-scoring moment to keep the Short under {max_total:.0f}s")
                break
            chosen.append(m)
            total += m["dur"]
    if len(chosen) < 2:
        return None
    if fmt == "top5" and not keep_order:
        chosen = chosen[::-1]            # countdown: weakest first, #1 last (with keep_order: your order = #N..#1)
    for m in chosen:
        m["place"] = next((c for c in COUNTRIES if c.lower() in (m.get("title") or "").lower()), "")
    whos = list(dict.fromkeys(m["who"] for m in chosen if m["who"]))
    games = list(dict.fromkeys(m["game"] for m in chosen if m["game"]))
    places = list(dict.fromkeys(m["place"] for m in chosen if m["place"]))
    place = places[0] if len(places) == 1 else continent_of(places)
    who1 = whos[0] if len(whos) == 1 else "Streamer"
    for m in chosen:
        m["mood"] = moment_mood(m)
    used_labels = set()
    for m in chosen:   # 2-4 word label + emoji per moment (your own label from the picker wins)
        if not m.get("label"):
            m["label"] = moment_label(m, used_labels)
        used_labels.add(m["label"])
    if fmt == "top5":
        title = f"Ranking {who1}'s Craziest {place + ' ' if place else ''}Moments 😭🔥"
        intro = (f"Top {len(chosen)} craziest {who1 if len(whos) == 1 else 'streamer'} moments"
                 f"{' in ' + place if place else ''}. Number one is insane.")
    else:
        title = ("1 In A BILLION Streamer Moments 🥶" if len(whos) > 1 else
                 f"1 In A BILLION {whos[0]} Moments 🥶" if whos else "1 In A BILLION Moments 🥶")
        intro = "One in a billion streamer moments. Watch till the end."
    outro = "Which one was the best? Comment below."
    lines = [moment_line(len(chosen) - i if fmt == "top5" else i + 1, m, len(chosen), fmt)
             for i, m in enumerate(chosen)]
    if custom_lines.strip():   # your own narration: intro | line 1 | ... | outro (empty parts keep the default)
        cl = [x.strip() for x in custom_lines.split("|")]
        if cl and cl[0]:
            intro = cl[0]
        for i in range(len(lines)):
            if len(cl) > i + 1 and cl[i + 1]:
                lines[i] = cl[i + 1]
        if len(cl) > len(lines) + 1 and cl[len(lines) + 1]:
            outro = cl[len(lines) + 1]

    info = probe(str(chosen[0]["file"]))
    W, H = info.get("width", 1080), info.get("height", 1920)
    enc = ["-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", "30",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    numsize, ts = int(H * 0.11), int(H * 0.045)

    def ass_file(name, events):
        txt = "\n".join([
            "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "ScaledBorderAndShadow: yes",
            "", "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
            "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding",
            f"Style: Num,{font},{numsize},&H0000D7FF,&H000000FF,&H00000000,&H96000000,-1,0,0,0,100,100,2,0,1,"
            f"{max(6, numsize // 10)},4,5,40,40,0,1",
            f"Style: Big,{font},{ts},&H00FFFFFF,&H000000FF,&H00000000,&H96000000,-1,0,0,0,100,100,2,0,1,"
            f"{max(4, ts // 10)},3,5,70,70,0,1",
            f"Style: Sticker,{font},{int(H * 0.12)},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,"
            f"{max(5, H // 220)},0,5,40,40,0,1",
            f"Style: Wait,{font},{int(H * 0.04)},&H0000E5FF,&H000000FF,&H00000000,&H96000000,-1,0,0,0,100,100,2,0,1,"
            f"{max(4, H // 300)},2,8,60,60,{int(H * 0.36)},1",
            "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            *events, ""])
        (workdir / name).write_text(txt, encoding="utf-8")
        return name

    def say(text, name):
        if not narrator:
            return None, 0.0
        f = tts(text, workdir / name, voice, mood="hype")
        if not f:
            raise RuntimeError(f"Narrator voice failed for '{text}'. The natural voices need internet - "
                               f"check the connection, or untick Narrator.")
        d_ = probe(str(f))["duration"]
        log(f"  narrator {name.replace('_vo', '')}: {d_:.1f}s {Path(f).suffix[1:]} OK - \"{text}\"")
        return f, d_

    def pcm(path, a, d_):
        raw = subprocess.run(**NOWIN, args=[FFMPEG, "-v", "error", "-ss", f"{a:.2f}", "-t", f"{d_:.2f}", "-i",
                                            str(path), "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
                             capture_output=True).stdout
        return np.frombuffer(raw, np.int16).astype(np.float32) / 32768

    def card(src_clip: Path, at: float, text_big: str, line: str, name: str) -> Path:
        """Freeze-frame card (blurred, darkened) with big text, narrator speaking over it."""
        voice_f, vd = say(line, name + "_vo")
        d = max(1.6, vd + 0.35)
        frame = workdir / f"{name}.png"
        run([FFMPEG, "-y", "-v", "error", "-ss", f"{at:.2f}", "-i", str(src_clip), "-frames:v", "1", str(frame)])
        ass_file(f"{name}.ass", [f"Dialogue: 0,{ass_time(0)},{ass_time(d)},Big,,0,0,0,,"
                                 f"{{\\fscx85\\fscy85\\t(0,200,\\fscx100\\fscy100)}}"
                                 + "\\N".join(ass_clean(x) for x in text_big.split("\n"))])
        out_c = workdir / f"{name}.mp4"
        cmd = [FFMPEG, "-y", "-v", "error", "-loop", "1", "-t", f"{d:.2f}", "-i", str(frame.resolve())]
        cmd += (["-i", str(Path(voice_f).resolve())] if voice_f else
                ["-f", "lavfi", "-t", f"{d:.2f}", "-i", "anullsrc=r=48000:cl=stereo"])
        cmd += ["-filter_complex", f"[0:v]scale={W}:{H},boxblur=14:2,eq=brightness=-0.25,ass={name}.ass,"
                                   f"format=yuv420p[v];[1:a]aresample=48000,apad=whole_dur={d:.2f},"
                                   f"volume=2.4,alimiter=limit=0.95[a]", "-map", "[v]", "-map", "[a]", "-t", f"{d:.2f}", *enc,
                str(out_c.resolve())]
        run(cmd, cwd=str(workdir))
        return out_c

    pieces = []
    if narrator:
        pieces.append(card(chosen[0]["file"], 0.5, (f"TOP {len(chosen)}" if fmt == "top5" else "1 IN A BILLION")
                           + f"\n{who1.upper() if len(whos) == 1 else 'STREAMER'} MOMENTS", intro, "intro"))
    # sound stings at the end of each moment (built-in meme-style, or your own folder - one per moment)
    sting_files, custom_stings, transitions = [], False, True
    used_stings, used_stickers = set(), set()
    import beats as _bt
    fx = {k: _bt.make_sting(k, workdir / f"fx_{k}").resolve()
          for k in ("whoosh", "ding", "pop", "smallboom", "basshit", "riser")}
    whoosh_f = fx["whoosh"]
    lib = {}
    if stings and stings != "off":
        sd = Path(stings)
        if sd.is_dir():
            sting_files = sorted(p_ for p_ in sd.iterdir()
                                 if p_.suffix.lower() in (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"))
            custom_stings = bool(sting_files)
            if not sting_files:
                log(f"  no sound files in {sd} - using the built-in sounds")
        if not sting_files:
            lib = sound_library(workdir)
            if not any(k.startswith("v_") for k in lib):
                log("  (voice hits like 'bruh' / crowd 'ooooh' need the natural voices = internet; using the rest)")
            sting_files = list(lib.values())

    def pick_sting(mood):
        """Best match for the mood that hasn't been used in this Short yet, else any unused sound."""
        if custom_stings:
            def score(f_):
                n_ = _sound_name(f_)
                hit = sum(2 for w in SFX_KEYWORDS.get(mood, []) if w in n_)
                other = any(w in n_ for k_, ws in SFX_KEYWORDS.items() if k_ != mood for w in ws)
                return hit if hit else (0 if not other else -1)   # fits > unknown name (any) > other mood
            pool = sorted((f_ for f_ in sting_files if f_ not in used_stings), key=score, reverse=True) or sting_files
            used_stings.add(pool[0])
            return pool[0]
        keys = [k_ for k_ in MOODS[mood][0] if k_ in lib and k_ not in used_stings] or \
            [k_ for k_ in lib if k_ not in used_stings] or [k_ for k_ in MOODS[mood][0] if k_ in lib]
        if not keys:
            return None
        used_stings.add(keys[0])
        return lib[keys[0]]

    for i, m in enumerate(chosen):
        num = len(chosen) - i
        ev = []
        if fmt == "top5":
            ev.append(f"Dialogue: 0,{ass_time(0.05)},{ass_time(1.6)},Num,,0,0,0,,"
                      f"{{\\fscx160\\fscy160\\t(0,180,\\fscx100\\fscy100)\\fad(0,250)}}#{num}")
        voice_f, vd = say(lines[i], f"seg{i}_vo")
        mood = m["mood"]
        st_f = pick_sting(mood) if sting_files else None
        st_d = probe(str(st_f))["duration"] if st_f else 0.0
        at_sting = max(0.0, m["dur"] - min(st_d, 1.6) - 0.1)
        if m.get("payoff_rel"):                       # the sting comes AFTER the payoff, never on top of it
            at_sting = min(max(0.0, m["payoff_rel"]), max(0.0, m["dur"] - 0.4))
        sticker, scol = MOODS[mood][1], MOODS[mood][2]
        if sticker in used_stickers:   # never the same sticker twice in one Short
            sticker, scol = next(((e, c_) for e, c_ in STICKER_POOL if e not in used_stickers), (sticker, scol))
        used_stickers.add(sticker)
        m["sticker"] = sticker
        if st_f:
            ev.append(f"Dialogue: 2,{ass_time(at_sting)},{ass_time(m['dur'])},Sticker,,0,0,0,,"
                      f"{{\\c{scol}\\fscx40\\fscy40\\t(0,150,\\fscx120\\fscy120)\\t(150,260,"
                      f"\\fscx100\\fscy100)}}{sticker}")
        if m.get("peak_rel", 0) > 6.0:   # payoff comes later: tell them to stay
            ev.append(f"Dialogue: 2,{ass_time(0.2)},{ass_time(1.6)},Wait,,0,0,0,,{{\\fad(100,200)}}WAIT FOR IT...")
        ass_file(f"seg{i}.ass", ev)
        seg = workdir / f"seg{i}.mp4"
        cmd = [FFMPEG, "-y", "-v", "error", "-i", str(Path(m["file"]).resolve())]
        duck, mix, n_in = [], [], 1
        af = []
        if voice_f:
            # narrator in the setup part; stream HARD-ducked (-20 dB) while it talks, full volume for the moment
            duck.append((0.08, 0.12 + vd + 0.15, 0.1))
            cmd += ["-i", str(Path(voice_f).resolve())]
            af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,adelay=120|120,volume=2.4,"
                      f"apad=whole_dur={m['dur']:.2f}[vo]")
            mix.append("[vo]")
            n_in += 1
        if st_f:
            at = at_sting                                  # the sting ends the moment, right before the next #N
            ms = int(at * 1000)
            duck.append((at, m["dur"], 0.5))          # stream ~6 dB down under the sting
            cmd += ["-i", str(Path(st_f).resolve())]
            norm_ = ("loudnorm=I=-11:TP=-1.5:LRA=11,aresample=48000,afade=t=in:d=0.01,"
                     if custom_stings else "")      # your files: ~-10 dB loudness, 10 ms fade-in
            af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,{norm_}volume=1.0,"
                      f"afade=t=out:st={max(0.0, m['dur'] - at - 0.15):.2f}:d=0.15,"
                      f"adelay={ms}|{ms},apad=whole_dur={m['dur']:.2f}[st]")
            mix.append("[st]")
            n_in += 1
        def add_fx(path, at, gain, duck_to=0.6, dur_=0.6, label=""):
            nonlocal n_in
            ms_ = int(max(0.0, at) * 1000)
            cmd.extend(["-i", str(path)])
            af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,volume={gain},"
                      f"adelay={ms_}|{ms_},apad=whole_dur={m['dur']:.2f}[fx{n_in}]")
            mix.append(f"[fx{n_in}]")
            duck.append((max(0.0, at), min(m["dur"], at + dur_), duck_to))
            n_in += 1
        if fmt == "top5":
            add_fx(fx["smallboom"], 0.05, 0.9, 0.7, 0.5)          # boom as the #N appears
            if ranking_list:
                add_fx(fx["ding"], 0.45, 0.6, 0.8, 0.4)           # ding as the list slot fills
        pr = m.get("peak_rel", 0.0)
        if pr > 1.0:
            add_fx(fx["basshit"], max(0.0, pr - 0.05), 0.9, 0.7, 0.4)   # bass hit on the zoom punch / peak
        if pr > 6.0:                                                    # riser under WAIT FOR IT, drops on the peak
            add_fx(fx["riser"], max(0.2, pr - 2.4), 0.55, 0.75, 2.4)
        if i > 0 and transitions:   # white flash + whoosh between moments
            cmd += ["-i", str(whoosh_f)]
            af.append(f"[{n_in}:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.8,"
                      f"apad=whole_dur={m['dur']:.2f}[wh]")
            mix.append("[wh]")
            n_in += 1
        vfx = ""
        if i > 0 and transitions:
            vfx += ",fade=t=in:st=0:d=0.22:color=white"
        if st_f and MOODS[mood][3]:
            vfx += f",vignette=angle=PI/3:enable='between(t,{at_sting:.2f},{m['dur']:.2f})'"
        if mix:
            vol = "".join(f",volume=enable='between(t,{x:.2f},{y:.2f})':volume={g}" for x, y, g in duck)
            graph = (f"[0:v]ass=seg{i}.ass{vfx},format=yuv420p[v];"
                     f"[0:a]aresample=48000,aformat=channel_layouts=stereo{vol}[duck];" + ";".join(af) + ";"
                     f"[duck]{''.join(mix)}amix=inputs={1 + len(mix)}:duration=first:normalize=0,"
                     f"alimiter=limit=0.95[a]")
            cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]"]
        else:
            cmd += ["-vf", f"ass=seg{i}.ass{vfx},format=yuv420p"]
        cmd += [*enc, str(seg.resolve())]
        run(cmd, cwd=str(workdir))
        if voice_f:   # self-check: the narrated segment must actually differ from the original while it talks
            x, y = pcm(m["file"], 0.2, max(0.5, vd - 0.1)), pcm(seg, 0.2, max(0.5, vd - 0.1))
            k = min(len(x), len(y))
            vo = pcm(voice_f, 0.0, max(0.5, vd - 0.1))
            ok = k > 100 and float(np.sqrt(np.mean((y[:k] - x[:k] * 0.1) ** 2))) > 0.3 * float(np.sqrt(np.mean(vo ** 2)) + 1e-6)
            if not ok:
                log(f"  WARNING: narrator line {i + 1} does not seem to be audible in the output - please report this")
        m["sound"] = (Path(st_f).name if custom_stings else
                      Path(st_f).stem.replace("sting_", "").replace("v_", "voice: ")) if st_f else ""
        if st_f:
            log(f"  moment {i + 1} ({mood}, \"{m['label']}\"): sound '{m['sound']}' "
                f"+ {sticker} at the end")
        pieces.append(seg)
    if narrator:
        last = chosen[-1]["file"]
        pieces.append(card(last, max(0.0, chosen[-1]["dur"] - 0.6),
                           ("WHICH ONE WAS #1?" if fmt == "top5" else "WHICH ONE WAS THE BEST?"), outro, "outro"))
    safe = re.sub(r"[^\w]+", "_", title.lower()).strip("_")[:50]
    out = outdir / f"COMPILATION_{safe}.mp4"
    # one clean re-encode so timestamps are continuous (stream-copy joins glitch on some phones)
    cmd = [FFMPEG, "-y", "-v", "error"]
    for pc in pieces:
        cmd += ["-i", str(Path(pc).resolve())]
    n_p = len(pieces)
    # one overlay for the whole Short: fixed 2-line title header, the #5..#1 ranking list that fills in,
    # and FOLLOW FOR MORE only in the last 2 seconds
    durs_p = [probe(str(pc))["duration"] for pc in pieces]
    starts = [sum(durs_p[:j]) for j in range(len(durs_p))]
    total_d = sum(durs_p)
    first_seg = 1 if narrator else 0
    n_m = len(chosen)
    if header.strip():
        h1, _, h2 = header.partition("|")
        h1 = re.sub(r"(?i)\bTOP\s*\d+\b", f"TOP {n_m}", h1)   # the number always matches the moments shown
    elif fmt == "top5":
        h1 = f"TOP {n_m} CRAZIEST {(who1 if len(whos) == 1 else 'STREAMER').upper()}"
        h2 = f"MOMENTS IN {place.upper()}" if place else "MOMENTS"
    else:
        h1, h2 = "1 IN A BILLION", f"{(who1 if len(whos) == 1 else 'STREAMER').upper()} MOMENTS"
    hsz, lsz = int(H * 0.042), int(H * 0.03)
    num_col = {5: "&H002020FF&", 4: "&H0000A5FF&", 3: "&H0000FFFF&", 2: "&H0000E000&", 1: "&H0000D7FF&"}
    evs = [f"Dialogue: 3,{ass_time(0)},{ass_time(total_d)},Head,,0,0,0,,"
           f"{ass_clean(h1.strip())}\\N{{\\c&H0000E5FF&}}{ass_clean(h2.strip())}"]
    if fmt == "top5" and ranking_list:
        def lab(m):
            return ass_clean(m["label"][:22]) + " " + m.get("sticker", MOODS[m["mood"]][1])
        for j in range(n_m):   # while moment j plays: revealed slots show their label, the rest stay empty
            a_, b_ = starts[first_seg + j], starts[first_seg + j] + durs_p[first_seg + j]
            rows = []
            for slot in range(n_m, 0, -1):          # 5. at the top ... 1. at the bottom
                idx = n_m - slot
                col = num_col.get(slot, "&H00FFFFFF&")
                txt = lab(chosen[idx]) if idx <= j else ""
                rows.append(f"{{\\c{col}}}{slot}.{{\\c&H00FFFFFF&}} {txt}")
            evs.append(f"Dialogue: 1,{ass_time(a_)},{ass_time(b_)},List,,0,0,0,,{{\\pos(28,{int(H * 0.17)})}}"
                       + "\\N".join(rows))
    evs.append(f"Dialogue: 4,{ass_time(max(0.0, total_d - 2.0))},{ass_time(total_d)},Follow,,0,0,0,,"
               f"{{\\fad(150,0)\\fscx80\\fscy80\\t(0,180,\\fscx100\\fscy100)}}FOLLOW FOR MORE")
    (workdir / "overlay.ass").write_text("\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "ScaledBorderAndShadow: yes",
        "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        f"Style: Head,{font},{hsz},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,92,100,1,0,1,"
        f"{max(5, hsz // 8)},2,8,40,40,{int(H * 0.035)},1",
        f"Style: List,{font},{lsz},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,"
        f"{max(3, lsz // 8)},1,7,20,20,0,1",
        f"Style: Follow,{font},{int(H * 0.05)},&H00FFFFFF,&H000000FF,&H00000000,&H96000000,-1,0,0,0,100,100,2,0,1,"
        f"{max(5, H // 260)},3,2,60,60,{int(H * 0.2)},1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        *evs, ""]), encoding="utf-8")
    vfinal = "[vcat]ass=overlay.ass[vr];[vr]"
    norm = "".join(f"[{i}:v]scale={W}:{H},setsar=1,fps=30,format=yuv420p[v{i}];"
                   f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{i}];"
                   for i in range(n_p))
    cmd += ["-filter_complex", norm + "".join(f"[v{i}][a{i}]" for i in range(n_p))
            + f"concat=n={n_p}:v=1:a=1[vcat][a];{vfinal}null[v]",
            "-map", "[v]", "-map", "[a]", *enc, "-movflags", "+faststart", str(out.resolve())]
    run(cmd, cwd=str(workdir))
    total = probe(str(out))["duration"]
    tags = ["#shorts"] + ["#" + re.sub(r"\W", "", w).lower() for w in whos][:6] + \
        ["#" + re.sub(r"\W", "", g).lower() for g in games][:2] + \
        (["#" + place.lower()] if place else []) + ["#streamer", "#clips"]
    body = [f"TITLE: {title}", "", "HASHTAGS:", " ".join(tags), ""]
    if narrator:
        body += ["NARRATION:", f"intro: {intro}"] + [f"#{len(chosen) - i if fmt == 'top5' else i + 1}: {l}"
                                                    for i, l in enumerate(lines)] + [f"outro: {outro}", ""]
    if any(m.get("sound") for m in chosen):
        body += ["CUTS:"] + [f"#{len(chosen) - i if fmt == 'top5' else i + 1}: {m.get('cut_why') or '-'}"
                             for i, m in enumerate(chosen)] + [""]
        body += ["SOUNDS (end of each moment):"] + [
            f"#{len(chosen) - i if fmt == 'top5' else i + 1} {m.get('label', '')}: {m.get('sound') or '-'}"
            for i, m in enumerate(chosen)] + [""]
    body += ["CREDITS:"] + [f"🎥 {m['who'] or 'source'}: {m.get('link') or ''}".rstrip(": ") for m in chosen]
    out.with_suffix(".txt").write_text("\n".join(body) + "\n", encoding="utf-8-sig")
    log(f"  compilation ({fmt}{', narrated' if narrator else ''}): {len(chosen)} moments, {total:.0f}s "
        f"({', '.join(whos) or 'one source'})")
    return out


def hook_title(who: str, seed: float) -> str:
    who = who or "Streamer"
    options = [f"1 In A BILLION {who} Moment 🥶", f"{who} Can't Believe This Happened 😭",
               f"{who} Was NOT Ready For This 💀", f"{who} Lost It 😭"]
    return options[int(abs(seed) * 10) % len(options)]


def hook_title_options(who: str, quote: str, seed: float) -> list[str]:
    who = who or "Creator"
    base = [
        f"1 In A BILLION {who} Moment 🥶",
        f"{who} Can't Believe This Happened 😭",
        f"{who} Was NOT Ready For This 💀",
        f"Wait Until The End... ({who}) 😱",
    ]
    if quote and 3 <= len(quote.split()) <= 9:
        base.insert(0, f'"{quote}" — {who} 😭')
    i = int(abs(seed) * 10) % len(base)
    rotated = base[i:] + base[:i]
    return rotated[:3]


def write_post_kit(out: Path, title: str, c, offset: float, src: str, meta: dict | None):
    """clip_XX.txt next to each clip: viral score, 3 title options, pinned comment, caption, hashtags & credit."""
    meta = meta or {}
    who = meta.get("uploader") or meta.get("channel") or ""
    site = {"Youtube": "YouTube", "TwitchVod": "Twitch", "Kick": "Kick"}.get(meta.get("extractor_key", ""),
                                                                          meta.get("extractor_key", ""))
    orig_s = c.orig_start if getattr(c, "orig_start", None) is not None else c.start
    orig_p = c.orig_peak if getattr(c, "orig_peak", None) is not None else c.peak
    t = int(offset + orig_s)
    link = ""
    if re.match(r"^https?://", src):
        if "twitch.tv" in src:
            link = f"{src}?t={t // 3600}h{t % 3600 // 60}m{t % 60}s"
        else:
            link = f"{src}{'&' if '?' in src else '?'}t={t}s"
    quote = title.strip('"') if title else ""
    if not quote:
        lines = [x for _, _, x in c.segments if 2 <= len(x.split()) <= 12]
        quote = lines[len(lines) // 2].strip() if lines else ""
    src_title = (meta.get("title") or "").lower()
    tags = ["#shorts"]
    if who:
        tags.append("#" + re.sub(r"\W", "", who).lower())
    for key, tag in (("gta", "#gta6"), ("minecraft", "#minecraft"), ("fortnite", "#fortnite"),
                     ("valorant", "#valorant"), ("cs2", "#cs2"), ("warzone", "#warzone"),
                     ("podcast", "#podcast"), ("interview", "#interview")):
        if key in src_title:
            tags.append(tag)
            break
    tags += ["#viral", "#clips"]
    vs, vwhy = compute_viral_score(c)
    titles = (getattr(c, "ai_titles", None) or [])[:3] or hook_title_options(who, quote, offset + orig_p)
    pinned = getattr(c, "ai_pinned_comment", "") or (
        f"Did you expect that from {who}? Comment below 👇" if who else "Wait for the ending — what would you do? 👇"
    )
    body = [f"TITLE: {titles[0]}",
            f"VIRAL SCORE: {vs}/100 ({vwhy})",
            "", "TITLE OPTIONS:",
            *[f"  {k}. {opt}" for k, opt in enumerate(titles, 1)],
            "", "PINNED COMMENT:", pinned,
            "", "CAPTION:", (f'"{quote}" 💀' if quote else "Watch till the end 👀"),
            "", "HASHTAGS:", " ".join(tags[:5])]
    if who:
        body += ["", "CREDIT:", f"🎥 {who} on {site}" if site else f"🎥 {who}"]
    if link:
        body += [f"Full stream/video: {link}"]
    if getattr(c, "peak_why", ""):
        body += ["", f"PEAK: {c.peak_why}"]
    if getattr(c, "cut_why", ""):
        body += ([] if getattr(c, "peak_why", "") else [""]) + [f"CUT: {c.cut_why}"]
    out.with_suffix(".txt").write_text("\n".join(body) + "\n", encoding="utf-8-sig")


def make_review_sheet(out: Path):
    """clip_XX_sheet.jpg: 10 frames in a 5x2 grid, to judge a clip without opening it."""
    d = probe(str(out))["duration"]
    run([FFMPEG, "-y", "-v", "error", "-i", str(out), "-vf", f"fps=10/{max(d, 1):.3f},scale=216:-2,tile=5x2",
         "-frames:v", "1", "-q:v", "3", str(out.with_name(out.stem + "_sheet.jpg"))])


def finals_from_compilation(comp: Path, platforms: list, outdir: Path, workdir: Path) -> list[Path]:
    """Compilation mode: every FINAL_* is the finished compilation (header, list, stings...), split into
    parts only where a platform is shorter (Snapchat 60 s)."""
    d = probe(str(comp))["duration"]
    finals = []
    for key in platforms:
        name, limit = PLATFORMS[key]
        if d <= limit:
            dst = outdir / f"FINAL_{name}.mp4"
            tmp = dst.with_name(dst.stem + ".writing.mp4")
            shutil.copyfile(comp, tmp)
            os.replace(tmp, dst)          # appears only when fully written
            finals.append(dst)
            continue
        parts = int(-(-d // limit))
        step = d / parts
        for k in range(parts):
            dst = outdir / f"FINAL_{name}_part{k + 1}.mp4"
            tmp = dst.with_name(dst.stem + ".writing.mp4")
            run([FFMPEG, "-y", "-v", "error", "-ss", f"{k * step:.3f}", "-t", f"{step:.3f}", "-i", str(comp),
                 "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(tmp)])
            os.replace(tmp, dst)
            finals.append(dst)
    return finals


def build_finals(clips_out: list[Path], durs: list[float], platforms: list[str],
                 outdir: Path, workdir: Path) -> list[Path]:
    """One FINAL video per platform, split into parts if it is longer than the platform allows."""
    finals = []
    for key in platforms:
        name, limit = PLATFORMS[key]
        groups, cur, t = [], [], 0.0
        for c, d in zip(clips_out, durs):
            if d > limit:
                log(f"  {c.name} is {d:.0f}s - too long for {name} ({limit}s), left out of that final")
                continue
            if cur and t + d > limit:
                groups.append(cur)
                cur, t = [], 0.0
            cur.append(c)
            t += d
        if cur:
            groups.append(cur)
        for gi, g in enumerate(groups, 1):
            suffix = f"_part{gi}" if len(groups) > 1 else ""
            finals.append(concat(g, outdir / f"FINAL_{name}{suffix}.mp4", workdir))
    return finals


def story_cut(c, sl, calm, end_t, dur, min_len=15.0, max_len=35.0, sting_room=1.6):
    """Cut a moment with its context: start at the start of the sentence that sets it up (never mid-word),
    end after the reaction at a natural pause (>= 0.3 s gap or quiet audio), then leave room for the meme sting
    AFTER the payoff. 15-35 s; the reasons are kept in c.cut_why."""
    segs = sorted(getattr(c, "all_segs", []) or [], key=lambda x: x[0])
    words = sorted(getattr(c, "all_words", []) or [], key=lambda x: x[0])
    # --- start: sentence that leads into the peak (+ the line before it if the lead-in is short)
    lead = [g for g in segs if g[0] <= c.peak - 1.0 and g[0] >= c.peak - 20.0]
    if lead:
        st = lead[-1][0]
        why_s = f"sentence start {fmt_time(st)}"
        if c.peak - st < 4.0 and len(lead) >= 2:          # too little setup -> include the line before
            st = lead[-2][0]
            why_s = f"setup line start {fmt_time(st)}"
        start = max(0.0, st - 0.15)
    else:
        start = c.peak - 4.0
        for j in range(int((c.peak - 3.0) / HOP), max(0, int((c.peak - 12.0) / HOP)), -1):
            if 0 <= j < len(sl) and sl[j] < calm:         # no transcript: start at the last pause before it
                start = j * HOP
                break
        start = max(0.0, start)
        why_s = f"pause before the moment {fmt_time(start)}"
    # --- payoff end: after the reaction, at a word gap >= 0.3 s (or quiet audio), never mid-word
    payoff, why_e = None, ""
    after = [w for w in words if w[0] >= c.peak + 1.5]
    for a_, b_ in zip(after, after[1:]):
        if b_[0] - a_[1] >= 0.3:
            i_ = int((a_[1] + 0.2) / HOP)
            if i_ >= len(sl) or sl[min(len(sl) - 1, i_)] < calm + 6:
                payoff, why_e = a_[1] + 0.1, f"pause after the reaction {fmt_time(a_[1])}"
                break
    if payoff is None:
        payoff = max(end_t - 1.5, c.peak + 3.0)
        why_e = f"audio calmed down {fmt_time(payoff)}"
    payoff = min(payoff, start + max_len - sting_room, dur)
    end = min(dur, payoff + sting_room)
    if end - start < min_len:                             # more setup rather than cutting the payoff short
        earlier = [g[0] for g in segs if g[0] < start - 0.2 and g[0] >= end - max_len]
        start = max(0.0, max([x for x in earlier if end - x >= min_len] or [end - min_len]) - 0.15)
        why_s += " (extended back for context)"
        if end - start < min_len:
            end = min(dur, start + min_len)
    c.start, c.end, c.payoff = start, end, payoff
    c.cut_why = f"start = {why_s}; end = {why_e} + {sting_room:.1f}s for the sting"


def process_job(args, tr, font, src_in, workdir, outdir, start_s, end_s, n, center, first_idx, shift=8.0,
                bias_w=3.0, bias_sig=20.0):
    src, offset = fetch_input(src_in, workdir, start_s, end_s, args.quality)
    info = probe(src)
    if not info["has_video"]:
        sys.exit("No video stream found.")
    dur = info["duration"]
    log(f"Input section: {fmt_time(offset)} -> {fmt_time(offset + dur)}  ({info['width']}x{info['height']})")
    length = min(args.length, dur)
    min_len, max_len = min(args.min_len, length), max(args.max_len, length)

    cam_box = args.facecam if (args.facecam and re.fullmatch(r"[\d.]+:[\d.]+:[\d.]+:[\d.]+", args.facecam)
                               and all(float(v) <= 1 for v in args.facecam.split(":"))) else None
    if cam_box is None and args.layout in ("auto", "stack") and not SOURCE_INFO.get("irl"):
        cam_box = detect_facecam(src)
    if SOURCE_INFO.get("irl") and args.layout == "auto":
        log("  IRL stream (no game): clean full-screen 9:16 crop, no facecam split")
    log("Step 1/4  analysing audio + scenes ...")
    if info["has_audio"]:
        loud, bright, boom = analyze_audio(src, dur)
        bands_here = LAST_BANDS
    else:
        k = int(dur / HOP)
        loud, bright = np.full(k, -60, np.float32), np.zeros(k, np.float32)
        boom = np.full(k, -90, np.float32)
        bands_here = None
    scenes = analyze_scenes(src, len(loud), args.fast)
    score, silent = excitement_curve(loud, bright, scenes, boom)
    chat = None
    CHAT_NOTE["text"] = "chat: off (tick 'Use chat for exact peaks' to use it)"
    if center is not None and re.match(r"^https?://", src_in) and getattr(args, "chat_peaks", False):
        # inside a hot section (Most replayed bar / rough time): chat spikes say WHICH second viewers reacted to.
        # Only this section's chat is fetched (+4 s: chat reacts after the moment)
        try:
            chat = chat_curve(chat_times(src_in, fetch_meta(src_in), workdir, offset, offset + dur + 4.0),
                              offset, len(score))
        except Exception:
            chat = None
        if chat is not None:
            score = score + 0.6 * chat_boost(chat)
            log(f"  chat in this section: {int(chat.sum())} messages, busiest at "
                f"{fmt_time(offset + float(np.argmax(smooth(chat, 2.0))) * HOP).split('.')[0]}")
    if center is not None:
        # trust the timestamp: strongly prefer the action right around it
        t = np.arange(len(score)) * HOP
        score = score + bias_w * np.exp(-0.5 * ((t - (center - offset + shift)) / bias_sig) ** 2)

    n_cand = n * 3 if dur < 90 else n * 6   # long window (e.g. a whole 'Most replayed' segment): look wider
    log(f"Step 2/4  finding the best moment(s) ...")
    cands = pick_moments(score, dur, n_cand, length)
    for c in cands:
        snap_to_silence(c, silent, dur, min_len, max_len)
    if tr:
        log("Step 3/4  transcribing + hype-word ranking ...")
        for i, c in enumerate(cands, 1):
            print(f"\r[clipforge]   {i}/{len(cands)}", end="", flush=True)
            enrich_with_transcript(c, tr, src, dur, min_len, max_len, workdir)
        print()
    else:
        log("Step 3/4  (skipped transcription)")
    alert_duplicates(cands, bands_here, offset)
    if args.motion_check:
        for c in cands:
            apply_gameplay(c, gameplay_stats(src, c.peak - MOTION_BEFORE, MOTION_BEFORE + MOTION_AFTER,
                                             cam=cam_box), offset)
    cands.sort(key=lambda c: c.score, reverse=True)
    final: list[Clip] = []
    for c in cands:
        if not any(c.start < f.end and c.end > f.start for f in final):
            final.append(c)
        if len(final) >= n:
            break
    for c in final:
        vs, vwhy = compute_viral_score(c)
        gkey = getattr(args, "gemini_key", None) or os.environ.get("GEMINI_API_KEY", "")
        if gkey and not args.find_only and c.text.strip():
            gemini_enhance_clip(c, fetch_meta(src_in) if re.match(r"^https?://", src_in) else None, gkey)
            vs, vwhy = compute_viral_score(c)
        c.peak_why = peak_signals(c, loud, scenes, chat, offset)
        c.peak_why += "; signals used: " + ", ".join(
            (["chat"] if chat is not None else []) + ["loudness/screams", "scene changes"] +
            (["motion"] if args.motion_check else []) + (["hype/story hooks"] if c.hype_hits else []))
        if chat is None:
            c.peak_why += f" ({CHAT_NOTE['text']})"
        log(f"  {c.peak_why} | viral {vs}/100 ({vwhy})")
    if not args.fixed_length:
        sl = smooth(loud, 0.7)
        calm = float(np.percentile(sl, 40)) + 3.0
        for c in final:
            # end 1.5 s after the reaction dies down (not padded to a fixed length), keep 8-35 s
            i = int((c.peak + 1.5) / HOP)
            end_t = None
            while i + 2 < len(sl):
                if sl[i] < calm and sl[i + 1] < calm and sl[i + 2] < calm:
                    end_t = i * HOP + 1.5
                    break
                i += 1
            if end_t is None:
                end_t = c.end
            if args.compile:   # compilation moment: SETUP -> PEAK -> PAYOFF, cut on sentence / pause boundaries
                story_cut(c, sl, calm, end_t, dur)
                if c.all_words:   # captions cover the whole (wider) cut
                    c.words = [w for w in c.all_words if w[0] >= c.start - 0.05 and w[1] <= c.end + 0.05]
                    c.segments = [g for g in c.all_segs if g[1] > c.start and g[0] < c.end]
            elif (getattr(args, "content_preset", "none") in ("youtube", "podcast")
                  or args.layout == "smart_face" or getattr(args, "hook_banner", False)):
                # Standalone YT / Podcast Shorts: clean Setup -> Climax -> Payoff story cut + tight loop ending
                story_cut(c, sl, calm, end_t, dur, min_len=max(15.0, min_len), max_len=max(45.0, max_len), sting_room=0.35)
                if c.all_words:
                    c.words = [w for w in c.all_words if w[0] >= c.start - 0.05 and w[1] <= c.end + 0.05]
                    c.segments = [g for g in c.all_segs if g[1] > c.start and g[0] < c.end]
                    if c.words and c.end - c.words[-1][1] > 0.35:
                        c.end = min(dur, c.words[-1][1] + 0.25)   # tight seamless loop ending
            else:
                c.start = max(c.start, c.peak - 10.0)          # short build-up, get to the point
                c.end = min(max(end_t, c.peak + 3.0), c.start + 35.0, dur)
            for a, b, _ in c.words:                         # don't cut a word in half
                if a < c.end < b:
                    c.end = min(b + 0.15, dur)
            if c.end - c.start < 8.0:
                c.start = max(0.0, c.end - 8.0)
            c.words = [w for w in c.words if w[0] >= c.start - 0.05 and w[1] <= c.end + 0.05]
    for c in final:
        # cold open: if the moment itself isn't visually strong, skip the flash-forward gimmick and
        # start 4 s before it so the first seconds are already the action
        if args.flash and not args.compile and c.motion is not None and c.motion < 6.0:
            c.cold_open = True
            c.start = max(c.start, c.peak - 4.0)
    ranked = list(final)
    for c in final:   # never open on a black / loading / map / menu screen: nudge the start forward (max 6 s)
        for _ in range(6):
            if c.peak - c.start < 4:
                break
            st = gameplay_stats(src, c.start, 1.0)
            # compilations keep the setup sentence: only skip a truly black / loading opening there
            if not st or (st["black"] < 0.5 and (args.compile or st["still"] < 0.6)):
                break
            c.start += 1.0
        c.words = [w for w in c.words if w[0] >= c.start - 0.05]
    if args.compile:   # every compilation moment is 15-25 s: if it got short, extend backwards before the peak
        for c in final:
            want = 15.0
            if c.end - c.start < want:
                c.start = max(0.0, c.end - want)
                if c.end - c.start < want:
                    c.end = min(dur, c.start + want)
                log(f"  moment at {fmt_time(offset + c.peak).split('.')[0]} extended to {c.end - c.start:.0f}s")
    if args.order == "time":
        final.sort(key=lambda c: c.start)

    if args.find_only:
        who = SOURCE_INFO["who"] or "video"
        tag = re.sub(r"[^\w]+", "_", who.lower()).strip("_")[:20] or "video"
        for c in final:
            abs_t = offset + c.peak          # the moment itself (not the clip start) - re-runs lock onto it
            hms = fmt_time(abs_t).split(".")[0]
            sheet = outdir / f"moment_{tag}_{hms.replace(':', '-')}.jpg"
            try:
                section_strip(src, dur, offset, c, score, chat, sheet, workdir)
            except Exception as e:
                log(f"  (section strip failed: {type(e).__name__}) - using a simple grid")
                run([FFMPEG, "-y", "-v", "error", "-ss", f"{c.start:.2f}", "-t",
                     f"{max(1.0, c.end - c.start):.2f}", "-i", src, "-vf",
                     f"fps=10/{max(1.0, c.end - c.start):.2f},scale=256:-2,tile=5x2",
                     "-frames:v", "1", "-q:v", "3", str(sheet)])
            quote = next((x for _, _, x in c.segments if 2 <= len(x.split()) <= 12), "")
            with open(outdir / "moments.txt", "a", encoding="utf-8-sig") as fh:
                fh.write(f"{src_in} | {hms}     # {who}, score {c.score:.2f}, "
                         f"{', '.join(c.hype_hits) or '-'} {quote[:60]}\n"
                         f"      # section {fmt_time(offset).split('.')[0]}-{fmt_time(offset + dur).split('.')[0]}"
                         f", {c.peak_why}\n")
            pj = outdir / "picks.json"
            picks = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else []
            vs, vwhy = compute_viral_score(c)
            picks.append({"link": src_in, "time": hms, "who": who, "score": round(c.score, 3),
                          "viral_score": vs, "viral_why": vwhy, "why": c.peak_why,
                          "sheet": sheet.name, "quote": quote[:80]})
            pj.write_text(json.dumps(picks, indent=1, ensure_ascii=False), encoding="utf-8")
            log(f"  moment {who} {hms} (viral {vs}/100): {sheet.name}")
        return []
    clip_args = args
    if args.layout == "auto" or (args.layout == "stack" and not args.facecam):
        import copy
        clip_args = copy.copy(args)
        box = cam_box or args.facecam
        clip_args.layout, clip_args.facecam = ("stack", box) if box else ("crop", None)
        log(f"  facecam {'found at ' + box + ' -> stack layout' if box else 'not found -> crop layout'}")
    log(f"Step 4/4  rendering {len(final)} clip(s) (layout={clip_args.layout}) ...")
    results = []
    for i, c in enumerate(final):
        idx = first_idx + i
        log(f"  clip {idx}: {fmt_time(c.start + offset)} -> {fmt_time(c.end + offset)} "
            f"({c.dur:.0f}s, viral {c.viral_score or compute_viral_score(c)[0]}/100"
            f"{', hooks: ' + ', '.join(c.hype_hits[:4]) if c.hype_hits else ''})")
        out, title = render_clip(clip_args, src, info, c, idx, outdir, workdir, font, loud=loud)
        results.append((out, title, c, offset, ranked.index(c) + 1))
    return results


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="clipforge", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Turn long streams / gameplay into short, polished viral clips.",
        epilog="examples:\n"
               "  python clipforge.py stream.mp4\n"
               "  python clipforge.py vod.mp4 -n 8 --length 45 --music ./music --outro 'Follow for more!'\n"
               "  python clipforge.py vod.mp4 --layout stack --facecam 0.75:0:0.25:0.3\n"
               "  python clipforge.py vod.mp4 --layout landscape --voiceover off")
    ap.add_argument("input", nargs="?", default="", help="video file or URL (URL needs yt-dlp)")
    ap.add_argument("-o", "--out", default="clips_out", help="output folder (default: clips_out)")
    ap.add_argument("-n", "--num", type=int, default=5, help="number of clips (default 5)")
    ap.add_argument("--length", type=float, default=30, help="target clip length seconds (default 30)")
    ap.add_argument("--find-only", action="store_true",
                    help="only FIND the best moments: saves a preview grid per moment + moments.txt (fast, no clips). "
                         "Then put the timestamps you like into --moments to make just those clips")
    ap.add_argument("--fixed-length", action="store_true",
                    help="always use --length; by default clips end ~1.5 s after the reaction dies down (8-35 s)")
    ap.add_argument("--min-len", type=float, default=15)
    ap.add_argument("--max-len", type=float, default=60)
    ap.add_argument("--layout", choices=["auto", "smart_face", "blur", "crop", "stack", "landscape"], default="auto",
                    help="auto = stack if facecam found else crop; smart_face = speaker face tracking / 2-person "
                         "split-screen (best for YouTube videos & podcasts); blur/crop/stack/landscape")
    ap.add_argument("--facecam", help="facecam box x:y:w:h in px or 0-1 fractions (for --layout stack)")
    ap.add_argument("--content-preset", choices=["none", "youtube", "podcast", "gaming", "livestream", "top5"],
                    default="none",
                    help="1-click tuning preset: youtube (Smart YT video), podcast (2-speaker split + jump-cuts), "
                         "gaming, livestream, top5")
    ap.add_argument("--caption-style", choices=["classic", "submagic", "hormozi", "clean", "podcast"], default="classic",
                    help="caption visual style: submagic (bold pop + auto emojis), hormozi, clean, podcast, classic")
    ap.add_argument("--auto-emojis", action="store_true",
                    help="automatically pop matching emojis above/next to viral keywords in captions")
    ap.add_argument("--voice-polish", action="store_true",
                    help="studio podcast/YT audio chain (highpass + denoise + presence EQ + vocal compressor)")
    ap.add_argument("--video-polish", action="store_true",
                    help="cinema Shorts visual polish (subtle contrast + saturation + sharpness boost)")
    ap.add_argument("--hook-banner", action="store_true",
                    help="show a punchy 2.8s scroll-stopper hook banner at the top of each clip")
    ap.add_argument("--dynamic-zoom", action="store_true",
                    help="subtle retention push-in motion on talking-head videos so frames never feel dead")
    ap.add_argument("--hinglish", action="store_true",
                    help="transcribe Hindi speech cleanly and render Romanized Hinglish captions (no English gibberish)")
    ap.add_argument("--jump-cuts", action="store_true",
                    help="automatically trim dead-air silences (>0.65s) inside clips for snappy Shorts pacing")
    ap.add_argument("--gemini-key", default=None,
                    help="optional free Gemini API key (or GEMINI_API_KEY env) for AI viral scoring, hooks & titles")
    ap.add_argument("--no-captions", action="store_true", help="skip Whisper transcription/captions")
    ap.add_argument("--whisper-model", default="base", help="tiny|base|small|medium|large-v3 (default base)")
    ap.add_argument("--language", default=None, help="force spoken language, e.g. en, hi, es")
    ap.add_argument("--caption-color", default="yellow", choices=["yellow", "green", "red", "cyan", "pink"])
    ap.add_argument("--font", default=None, help="caption font family (auto-detected)")
    ap.add_argument("--title", default=None, help="fixed hook title for every clip")
    ap.add_argument("--no-title", dest="auto_title", action="store_false", help=argparse.SUPPRESS)
    ap.add_argument("--voiceover", default="off",
                    help="'auto' = AI hook line, 'off', or your own text to speak at the start")
    ap.add_argument("--voice", default="en-US-GuyNeural",
                    help="edge-tts voice (e.g. en-US-AriaNeural, en-GB-RyanNeural, hi-IN-MadhurNeural)")
    ap.add_argument("--commentary", default="off",
                    help="'auto' = mysterious narrator: hook at the start, 'Wait for it...' + whoosh before the big "
                         "moment, boom on it, reaction line after. Or your own: 'opener | tease | after'. Default off")
    ap.add_argument("--sfx-volume", type=float, default=0.55)
    ap.add_argument("--no-motion-check", dest="motion_check", action="store_false",
                    help="don't rank down moments where the picture is mostly still (maps, menus, pause screens)")
    ap.add_argument("--flash", dest="flash", action="store_true",
                    help="open with a 1 s flash-forward of the moment + REWIND (off by default: frame 1 is the action)")
    ap.add_argument("--title-box", dest="auto_title", action="store_true",
                    help="show a title box at the start (off by default; the posting kit always has a hook title)")
    ap.add_argument("--compile", type=int, default=0, metavar="N",
                    help="also join the top N moments (from one or several links) into one Short (max ~90 s)")
    ap.add_argument("--chunk-min", type=float, default=90,
                    help="Smart scan chunk size in minutes (audio of one chunk on disk at a time; resumable)")
    ap.add_argument("--per-stream", type=int, default=0, metavar="N",
                    help="with several links: moments to find per link (default: spread --compile/-n over the links)")
    ap.add_argument("--narrator", action="store_true",
                    help="compilation voiceover: intro, a short line before each moment (never over the reaction), outro")
    ap.add_argument("--narrator-voice", default="en-US-BrianNeural",
                    help="narrator voice (energetic, not deep): en-US-BrianNeural, en-US-AndrewNeural, ...")
    ap.add_argument("--narration", default=None,
                    help="your own narrator lines: 'intro | line for 1st moment | ... | outro' (empty = automatic)")
    ap.add_argument("--stings", default="builtin",
                    help="compilations: sound sting at the END of each moment - 'builtin' (vine boom, record scratch, "
                         "boing, air horn, dun-dun-DUNN, sad trombone), 'off', or a folder of your own sounds")
    ap.add_argument("--header", default=None,
                    help="compilation title header, two lines: 'TOP 5 CRAZIEST SPEED | MOMENTS IN ASIA' (default: automatic)")
    ap.add_argument("--no-ranking-list", dest="ranking_list", action="store_false",
                    help="top5: don't show the #5..#1 ranking list that fills in on screen")
    ap.add_argument("--chat-peaks", action="store_true",
                    help="use the chat replay to find the exact second inside each hot section (YouTube: only that "
                         "window's chat is fetched; other sites only for streams up to 2 h)")
    ap.add_argument("--sound-pack", default=None, metavar="URL",
                    help="make a sound folder from a YouTube video with chapters (one mp3 per chapter) and exit")
    ap.add_argument("--sound-dir", default=None,
                    help="where --sound-pack saves the sounds (default: a 'sounds' folder next to the output folder)")
    ap.add_argument("--sfx-preview", action="store_true",
                    help="save sfx_preview.mp4 (every built-in sound with its name on screen) in the output folder and exit")
    ap.add_argument("--voice-sample", action="store_true",
                    help="just save voice_sample.mp3 of the narrator voice in the output folder and exit")
    ap.add_argument("--keep-order", action="store_true",
                    help="compilation: use the moments in the order given (e.g. your picks) instead of by score")
    ap.add_argument("--format", choices=["best-of", "top5"], default="best-of",
                    help="compilation style: best-of (no numbers, best first) or top5 (#N..#1 countdown, best last)")
    ap.add_argument("--no-flash", dest="flash", action="store_false",
                    help="turn off the flash-forward hook (1s of the big moment + rewind at the start)")
    ap.add_argument("--replay", dest="replay", action="store_true",
                    help="add a short slow-motion REPLAY after the big moment (only used when there is real "
                         "on-screen action there). Off by default")
    ap.add_argument("--no-replay", dest="replay", action="store_false", help=argparse.SUPPRESS)
    ap.add_argument("--memes", dest="memes", action="store_true",
                    help="add meme sounds + text stickers (vine boom, sad trombone, air horn, LMAOOO). Off by default")
    ap.add_argument("--no-memes", dest="memes", action="store_false",
                    help="turn off meme sounds + text stickers (vine boom, sad trombone, air horn, LMAOOO)")
    ap.add_argument("--outro", default=None, help="outro text spoken + shown at the end, e.g. 'Follow for more!'")
    ap.add_argument("--music", default=None,
                    help="background music: hype | chill | suspense | auto (built-in, copyright-free beats) "
                         "OR a music file / folder of your own (random track per clip)")
    ap.add_argument("--game-fill", action="store_true",
                    help="stack: zoom the game to fill the lower part (cuts the sides) instead of showing the whole "
                         "stream frame incl. chat")
    ap.add_argument("--keep-game-subs", dest="hide_game_subs", action="store_false",
                    help="crop/stack: keep the bottom of the game picture (by default it is trimmed so the game's "
                         "own subtitles don't show twice next to ours)")
    ap.add_argument("--no-bleep", dest="bleep", action="store_false",
                    help="don't bleep swear words in the first 5 s (YouTube limits reach for early swearing)")
    ap.add_argument("--no-censor", dest="censor", action="store_false",
                    help="show swear words in captions uncensored (default: F**K style)")
    ap.add_argument("--music-volume", type=float, default=0.18)
    ap.add_argument("--voice-volume", type=float, default=1.6)
    ap.add_argument("--game-volume", type=float, default=1.0)
    ap.add_argument("--zoom", type=float, default=0.10, help="punch-in zoom amount at peak (0 = off)")
    ap.add_argument("--progress-bar", dest="progress_bar", action="store_true",
                    help="add a burned-in bottom yellow progress bar (off by default: YouTube Shorts already has a red bar)")
    ap.add_argument("--no-progress-bar", dest="progress_bar", action="store_false", help=argparse.SUPPRESS)
    ap.add_argument("--no-reel", dest="reel", action="store_false", help="don't build the FINAL videos")
    ap.add_argument("--platform", choices=["all", "youtube", "insta", "snap"], default="all",
                    help="which FINAL videos to make (default all: YouTube Shorts, Instagram Reels, Snapchat)")
    ap.add_argument("--order", choices=["time", "score"], default="time", help="clip order in final reel")
    ap.add_argument("--fast", action="store_true", help="faster scene analysis for very long VODs")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--preset", default="veryfast")
    ap.add_argument("--encoder", default="libx264", help="libx264 | h264_nvenc | h264_qsv | h264_amf")
    ap.add_argument("--keep-temp", action="store_true")
    ap.add_argument("-m", "--moments", default=None,
                    help="timestamps of great moments, e.g. '3:00:35, 1:22:10' -> one clip each, "
                         "downloads only ~2 min around each (a link with ?t=3h0m35s works too)")
    ap.add_argument("--no-comments", dest="comments", action="store_false",
                    help="don't read YouTube comments for timestamps like '3:45 LMAO'")
    ap.add_argument("--no-heatmap", dest="heatmap", action="store_false",
                    help="don't use YouTube's 'Most replayed' graph to pick moments (used automatically when present)")
    ap.add_argument("--mode", choices=["auto", "youtube", "twitch", "full", "smart"], default="auto",
                    help="for links without timestamps: youtube/full = download the whole (short) video and scan it; "
                         "twitch/smart = Smart scan for long streams (audio first, then video only around the best "
                         "moments); auto = Smart scan if more than 45 min to scan (default)")
    ap.add_argument("--before", type=float, default=60, help="seconds to grab before each moment (default 60)")
    ap.add_argument("--after", type=float, default=60, help="seconds to grab after each moment (default 60)")
    ap.add_argument("--start", default=None, help="only use the video from this time, e.g. 1:30:00")
    ap.add_argument("--end", default=None, help="only use the video up to this time, e.g. 2:30:00")
    ap.add_argument("--quality", choices=["360", "480", "720", "1080", "best"], default="720",
                    help="download quality for URLs (default 720 - smaller and faster)")
    ap.set_defaults(flash=False, auto_title=False, progress_bar=False)
    args = ap.parse_args(argv)
    # Apply 1-click content preset defaults (only where user did not pass an explicit overriding flag)
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if args.content_preset == "youtube":
        if "--layout" not in raw_argv:
            args.layout = "smart_face"
        if "--caption-style" not in raw_argv:
            args.caption_style = "submagic"
        if "--length" not in raw_argv:
            args.length = 35.0
        if "--no-motion-check" not in raw_argv:
            args.motion_check = False   # YT talking-head/story videos aren't gameplay
        args.jump_cuts = True
        args.auto_emojis = True
        args.voice_polish = True
        args.video_polish = True
        args.dynamic_zoom = True
        args.hook_banner = True
    elif args.content_preset == "podcast":
        if "--layout" not in raw_argv:
            args.layout = "smart_face"
        if "--caption-style" not in raw_argv:
            args.caption_style = "podcast"
        if "--length" not in raw_argv:
            args.length = 45.0
        args.motion_check = False
        args.jump_cuts = True
        args.voice_polish = True
        args.video_polish = True
        args.hook_banner = True
    elif args.content_preset == "gaming":
        if "--layout" not in raw_argv:
            args.layout = "auto"
        if "--caption-style" not in raw_argv:
            args.caption_style = "hormozi"
        if "--length" not in raw_argv:
            args.length = 25.0
        args.video_polish = True
    elif args.content_preset == "top5":
        if "--compile" not in raw_argv:
            args.compile = args.num or 5
        if "--format" not in raw_argv:
            args.format = "top5"
        if "--caption-style" not in raw_argv:
            args.caption_style = "hormozi"
        args.video_polish = True
    for name in ("start", "end"):   # "...or scan from / to" must be a time - a link there must not crash the run
        val = getattr(args, name)
        if val is not None and str(val).strip():
            try:
                parse_time(val)
            except (ValueError, TypeError):
                log(f"'{val}' in 'scan {'from' if name == 'start' else 'to'}' is not a time like 1:00:00 - ignored"
                    + (" (put links in the Streams / videos box)" if re.match(r"^https?://", str(val).strip()) else ""))
                setattr(args, name, None)
    COMPILE_STYLE["on"] = bool(args.compile)
    if args.compile:   # compilation moments: your Clip length, kept between 15 and 25 s
        args.length = min(max(args.length, 15.0), 25.0)
        args.max_len, args.min_len = args.length + 5.0, 10.0

    for exe in (FFMPEG, FFPROBE):
        if not shutil.which(exe):
            sys.exit(f"'{exe}' not found. Install ffmpeg and make sure it is on PATH.")


    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if args.sound_pack:
        (outdir / ".clipforge_temp").mkdir(parents=True, exist_ok=True)
        wd = Path(tempfile.mkdtemp(prefix="clipforge_pack_", dir=outdir / ".clipforge_temp"))
        try:
            tr_ = None
            try:
                tr_ = Transcriber(args.whisper_model, args.language)
            except Exception:
                log("  (no Whisper - chapter-title voices can't be detected; sounds are still trimmed)")
            dst_dir = Path(args.sound_dir) if args.sound_dir else outdir.parent / "sounds"
            make_sound_pack(args.sound_pack, dst_dir.resolve(), wd, tr_)
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        return
    if args.sfx_preview:
        (outdir / ".clipforge_temp").mkdir(parents=True, exist_ok=True)
        wd = Path(tempfile.mkdtemp(prefix="clipforge_sfx_", dir=outdir / ".clipforge_temp"))
        try:
            build_sfx_preview(outdir, wd, pick_font(args.font))
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        return
    if args.voice_sample:
        f = tts("Top 5 craziest streamer moments. Number one is insane. Number 5... watch this.",
                outdir / "voice_sample", args.narrator_voice, mood="hype")
        if f:
            dst = outdir / ("voice_sample" + Path(f).suffix)
            shutil.move(str(f), dst)
            log(f"Voice sample saved: {dst}")
        else:
            log("Could not make a voice sample (no TTS engine / no internet for the natural voices)")
        return
    if args.find_only:
        (outdir / "moments.txt").unlink(missing_ok=True)   # fresh list each run (our own generated files)
        (outdir / "picks.json").unlink(missing_ok=True)
    temp_base = outdir / ".clipforge_temp"
    temp_base.mkdir(exist_ok=True)
    clean_leftovers(temp_base)
    workdir = Path(tempfile.mkdtemp(prefix="clipforge_", dir=temp_base))
    try:
        tr = None
        if args.find_only:
            # finding is about speed: no transcription (that's what made it take ~15 min per moment on a laptop CPU)
            # and low-res analysis. Captions are made later, only for the moments you pick.
            args.no_captions = True
            if args.quality in ("720", "1080", "best"):
                args.quality = "360"
            log("Find mode: fast scan (no captions, 360p) - captions are made later for the moments you pick")
        if not args.no_captions:
            try:
                tr = Transcriber(args.whisper_model, args.language, hinglish=args.hinglish)
            except ImportError:
                log("faster-whisper not installed -> no captions (pip install faster-whisper)")
            except Exception as e:
                log(f"Whisper failed to load ({e}) -> no captions")
        font = pick_font(args.font)

        # several links (e.g. different streamers for a compilation) can be given, separated by spaces/commas
        sources = parse_sources(args.input)   # [(link_or_file, [timestamps])]
        if args.compile and any(len(x) > 1 and x[1] for x in sources):
            args.keep_order = True   # typed timestamps: line 1 = first moment (#N), last line = #1
        want = args.compile or args.num
        per_src = args.per_stream or max(1, -(-want // len(sources)))
        if len(sources) > 1:
            log(f"{len(sources)} links -> up to {per_src} moment(s) from each")

        outputs, durs, report, made = [], [], [], []
        for si, src_item in enumerate(sources, 1):
            src_raw, line_moments = src_item[0], src_item[1]
            line_labels = [src_item[2]] if len(src_item) > 2 else []
            if len(sources) > 1:
                log(f"##### Link {si}/{len(sources)}: {src_raw}")
            sargs = args
            if len(sources) > 1:
                import copy
                sargs = copy.copy(args)
                sargs.num = per_src
            src_in, url_t = split_url_time(src_raw)
            moments = line_moments or (parse_moments(args.moments) if len(sources) == 1 else [])
            if not moments and url_t is not None and args.start is None and args.end is None:
                moments = [url_t]
                log(f"Timestamp found in link: {fmt_time(url_t)}")
            is_url = bool(re.match(r"^https?://", src_in))
            SOURCE_INFO["who"], SOURCE_INFO["game"], SOURCE_INFO["irl"] = "", "", False
            if is_url:
                try:
                    _m = fetch_meta(src_in)
                    SOURCE_INFO["who"] = (_m.get("uploader") or _m.get("channel") or "")[:24]
                    SOURCE_INFO["game"] = detect_game(_m.get("title") or "")
                    _t = (_m.get("title") or "").lower()
                    SOURCE_INFO["irl"] = not SOURCE_INFO["game"] and (
                        bool(re.search(r"\birl\b|tour|walking|street|vlog|live in", _t))
                        or any(c_.lower() in _t for c_ in COUNTRIES))
                except Exception:
                    pass
            if moments:
                log(f"Moment mode: {len(moments)} timestamp(s) -> 1 clip each, downloading only "
                    f"{args.before:.0f}s before / {args.after:.0f}s after each one")
                if args.keep_order:   # picked in the app: the time IS the peak -> stay on it
                    jobs = [(max(0.0, m - 40), m + 40, 1, m, 0.0, 8.0, 5.0) for m in moments]
                else:                 # typed / Twitch-clip times usually point a bit BEFORE the action
                    jobs = [(max(0.0, m - args.before), m + args.after, 1, m, 8.0, 3.0, 20.0) for m in moments]
            elif is_url and is_edited_upload(fetch_meta(src_in)) and args.heatmap:
                # GOD MODE for regular YouTube videos: scan instant YT transcript (<2s, 50 KB) + heatmap + comments
                # + chapters (skipping sponsors!) BEFORE downloading any video, then grab ONLY the winning windows!
                _ymeta = fetch_meta(src_in)
                _ytotal = float(_ymeta.get("duration") or 0)
                _ymentions = comment_mentions(src_in, _ymeta) if args.comments else []
                _ysegs = fetch_yt_transcript(src_in, _ymeta, workdir, prefer_lang=args.language)
                _gkey = getattr(args, "gemini_key", None) or os.environ.get("GEMINI_API_KEY", "")
                _ai_picked = (gemini_pick_moments(_ysegs, _ytotal, _ymeta, sargs.num, _gkey,
                                                  args.min_len, args.max_len)
                              if (_gkey and _ysegs and not args.find_only) else [])
                if _ai_picked:
                    log("AI Viral Brain selected full-video YouTube stories: " +
                        ", ".join(f"{fmt_time(c_.peak).split('.')[0]} ({c_.viral_score}/100)" for c_ in _ai_picked))
                    jobs = [(max(0.0, c_.start - 12.0), min(_ytotal or (c_.end + 12.0), c_.end + 12.0),
                             1, c_.peak, 0.0, 4.0, 12.0) for c_ in _ai_picked]
                elif _ysegs and (stories := mine_transcript_stories(_ysegs, _ymeta, sargs.num, args.length,
                                                                     parse_time(args.start), parse_time(args.end),
                                                                     mentions=_ymentions)):
                    b = a = min(90.0, max(args.length * 0.9 + 12.0, 45.0))
                    log("YouTube Story Brain (transcript + heatmap + comments, sponsors skipped): " +
                        ", ".join(f"{fmt_time(t).split('.')[0]} [{why}]" for t, _, why in stories))
                    log(f"Downloading only ~{b + a:.0f}s around each of {len(stories)} winning story moments")
                    jobs = [(max(0.0, t - b), t + a, 1, t, 0.0, 1.2, max(18.0, args.length * 0.6))
                            for t, _, _ in stories]
                elif (hm := viewer_moments(_ymeta, _ymentions, sargs.num, args.length,
                                           parse_time(args.start), parse_time(args.end))):
                    w = max(_ytotal / 100.0, 10.0)
                    b = a = min(150.0, max(args.length * 0.8 + 10, w / 2 + 25))
                    log("Viewers' best moments (Most replayed + comments + chapters): " +
                        ", ".join(f"{fmt_time(t).split('.')[0]} ({v:.0%})" for t, v in hm))
                    jobs = [(max(0.0, t - b), t + a, 1, t, 0.0, 0.6, max(20.0, w / 2)) for t, _ in hm]
                else:
                    jobs = [(parse_time(args.start), parse_time(args.end), sargs.num, None, 8.0, 3.0, 20.0)]
            elif is_url and args.heatmap and float(fetch_meta(src_in).get("duration") or 0) < 6 * 3600 and \
                    (hm := viewer_moments(
                    fetch_meta(src_in), comment_mentions(src_in, fetch_meta(src_in)) if args.comments else [],
                    sargs.num, args.length, parse_time(args.start), parse_time(args.end))):
                total = float(fetch_meta(src_in).get("duration") or 0)
                w = max(total / 100.0, 10.0)   # YouTube splits the graph into ~100 parts
                # the highlight can be anywhere inside a graph segment (~3 min on a 5 h stream):
                # take the whole segment + margin and let hype x gameplay pick the best part inside it
                # whole bar + 30 s each side (capped at ~7 min) so the exact peak inside it can be found
                b = a = min(210.0, max(args.length * 0.8 + 8, w / 2 + 30))
                log("Viewers' best moments (Most replayed + comment timestamps): " +
                    ", ".join(f"{fmt_time(t).split('.')[0]} ({v:.0%})" for t, v in hm))
                log(f"Downloading only ~{b + a:.0f}s of video around each of {len(hm)} moments")
                pull = 0.5 if is_edited_upload(fetch_meta(src_in)) else 1.0
                jobs = [(max(0.0, t - b), t + a, 1, t, 0.0, pull, max(20.0, w / 2)) for t, _ in hm]
            elif is_url and (float(fetch_meta(src_in).get("duration") or 0) >= 6 * 3600
                             or pick_mode(args, src_in) == "smart"):
                found = smart_scan(sargs, tr, src_in, workdir, parse_time(args.start), parse_time(args.end),
                                   windows=marathon_windows(fetch_meta(src_in), args, src_in),
                                   cache_root=outdir)
                if not found:
                    log("Smart scan found no moments in this link")
                    continue
                # we know exactly where each peak is -> grab just enough video around it
                b, a = args.length * 0.8 + 8, args.length * 0.5 + 8
                log(f"Smart scan: downloading only ~{b + a:.0f}s of video around each of {len(found)} moments")
                jobs = [(max(0.0, m - b), m + a, 1, m, 0.0, 3.0, 20.0) for m in found]
            else:
                jobs = [(parse_time(args.start), parse_time(args.end), sargs.num, None, 8.0, 3.0, 20.0)]

            for ji, (js, je, n, center, shift, bias_w, bias_sig) in enumerate(jobs, 1):
                if center is not None:
                    log(f"=== Moment {ji}/{len(jobs)} at {fmt_time(center)} ===")
                jdir = Path(tempfile.mkdtemp(prefix="job_", dir=workdir))
                try:
                    for out, title, c, offset, rank in process_job(sargs, tr, font, src_in, jdir, outdir,
                                                                   js, je, n, center, len(outputs) + 1,
                                                                   shift=shift, bias_w=bias_w,
                                                                   bias_sig=bias_sig):
                        outputs.append(out)
                        d_out = probe(str(out))["duration"]
                        durs.append(d_out)
                        _cs = c.orig_start if getattr(c, "orig_start", None) is not None else c.start
                        _ce = c.orig_end if getattr(c, "orig_end", None) is not None else c.end
                        _cp = c.orig_peak if getattr(c, "orig_peak", None) is not None else c.peak
                        tt = int(offset + _cs)
                        link = (f"{src_in}?t={tt // 3600}h{tt % 3600 // 60}m{tt % 60}s" if "twitch.tv" in src_in
                                else f"{src_in}{'&' if '?' in src_in else '?'}t={tt}s") if is_url else src_in
                        made.append({"file": out, "score": c.score, "who": SOURCE_INFO["who"], "dur": d_out,
                                     "game": SOURCE_INFO["game"], "link": link,
                                     "hits": list(c.hype_hits), "text": c.text,
                                     "peak_rel": c.peak - c.start, "label": line_labels.pop(0) if line_labels else "",
                                     "payoff_rel": (c.payoff - c.start) if c.payoff else None, "cut_why": c.cut_why,
                                     "title": (fetch_meta(src_in).get("title") if is_url else "") or ""})
                        try:
                            write_post_kit(out, title, c, offset, src_in,
                                           fetch_meta(src_in) if is_url else None)
                            make_review_sheet(out)
                        except Exception as e:
                            log(f"  (posting kit / review sheet skipped: {type(e).__name__})")
                        report.append({"file": out.name, "thumbnail": out.with_suffix(".jpg").name,
                                       "title": title, "rank": rank, "source": src_in,
                                       "moment": fmt_time(center) if center else None,
                                       "start": round(_cs + offset, 2), "end": round(_ce + offset, 2),
                                       "start_hms": fmt_time(_cs + offset),
                                       "peak_hms": fmt_time(_cp + offset),
                                       "score": round(c.score, 3),
                                       "viral_score": c.viral_score or compute_viral_score(c)[0],
                                       "viral_why": c.viral_why or compute_viral_score(c)[1],
                                       "framing": (c.framing or {}).get("mode", sargs.layout),
                                       "hype_words": c.hype_hits, "transcript": c.text})
                finally:
                    remove_dir(jdir)  # free the space right away
        comp = None
        if args.compile and len(made) >= 2:
            comp = build_compilation(made, args.compile, outdir, workdir, fmt=args.format, font=font,
                                     keep_order=args.keep_order, narrator=args.narrator,
                                     voice=args.narrator_voice, custom_lines=args.narration or "",
                                     stings=args.stings, ranking_list=args.ranking_list, header=args.header or "")
            if comp:
                log(f"Compilation: {comp}")
        if args.reel and comp:
            plats = list(PLATFORMS) if args.platform == "all" else [args.platform]
            for f in finals_from_compilation(comp, plats, outdir, workdir):
                log(f"Final video: {f}")
        elif args.reel and len(outputs) > 1 and not args.compile:
            plats = list(PLATFORMS) if args.platform == "all" else [args.platform]
            for f in build_finals(outputs, durs, plats, outdir, workdir):
                log(f"Final video: {f}")
        if args.find_only:
            log(f"Done! Moments saved as preview grids in {outdir.resolve()} (see moments.txt). "
                f"Pick the ones you like (copy their lines into the links box) to make the clips / Short.")
            return
        (outdir / "clips.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        if report:
            ranked_rep = sorted(report, key=lambda r: -(r.get("viral_score") or 0))
            order_lines = ["CLIPFORGE STUDIO — RECOMMENDED UPLOAD ORDER (BEST VIRAL SCORE FIRST)", "=" * 68, ""]
            for rk, r in enumerate(ranked_rep, 1):
                dur_r = max(0.0, float(r.get("end", 0)) - float(r.get("start", 0)))
                order_lines.append(
                    f"#{rk}  {r['file']}   | Viral {r.get('viral_score', 0)}/100 ({r.get('viral_why', '')})"
                )
                order_lines.append(f"     From: {r.get('start_hms', '')} (~{dur_r:.0f}s) | Framing: {r.get('framing', '')}")
                if r.get("title"):
                    order_lines.append(f"     Hook: {r['title']}")
                order_lines.append(f"     Kit:  {Path(r['file']).with_suffix('.txt').name}")
                order_lines.append("")
            (outdir / "UPLOAD_ORDER.txt").write_text("\n".join(order_lines), encoding="utf-8-sig")
        log(f"Done! {len(outputs)} clip(s) in {outdir.resolve()}")
    finally:
        if args.keep_temp:
            log(f"temp files kept in {workdir}")
        else:
            if not remove_dir(workdir):
                log(f"Could not delete temp folder {workdir} - it will be cleaned next run")
            try:
                temp_base.rmdir()
            except OSError:
                pass


if __name__ == "__main__":
    main()
