# ⚡ ClipForge Studio v3.0 — Free Local AI Clipper for YouTube Videos, Podcasts & Streams

Turn any YouTube video, podcast, interview, or long Twitch/Kick/YouTube stream into viral, ready-to-upload vertical Shorts, Reels, and Spotlight clips — **100% free and local** on your PC (with an optional free Gemini API key boost).

## What's New in ClipForge Studio v3.0
- **Instant YouTube Story Brain + Sponsor Blocker:** Scans YouTube's built-in transcript in **<2 seconds** before downloading video, skips sponsor ad-reads (chapters + in-speech ads), fuses with Most Replayed & top viewer comments, and downloads only the winning clip windows.
- **1-Click Presets + Modern Dark Studio UI:** `YouTube Video Pro`, `Podcast / Interview`, `Gaming Video`, `Livestream / IRL`, and `Top 5 Countdown` — plus headless CLI mode (`ClipForge.exe <url> --content-preset youtube --log-file run.log`).
- **Shot-Aware Face Tracking & 2-Speaker Split-Screen (`--layout smart_face`):** Smoothly locks onto speakers across camera cuts and builds clean top/bottom split-screens on genuine 2-person podcasts (never splits crowds).
- **Submagic Captions + Auto Emojis + Hindi/Hinglish Fix:** Bold active-word pop captions (`submagic`, `hormozi`, `clean`, `podcast`), safe-zone margins, auto keyword emojis, and built-in Devanagari → Hinglish transliteration.
- **Broadcast Studio Polish & Retention Engine:** Auto jump-cuts (with suspense guard), 3-second scroll-stopper hook banner, studio voice mastering (highpass + denoise + presence EQ + compressor + `-14 LUFS`), cinema color/sharpening, dynamic retention zoom, RAM sharp-face thumbnails, and `UPLOAD_ORDER.txt` ranked by Viral Score (0–100).
- **Realistic Meme SFX & Top 5 Compilations:** Layered SFX with reverb, natural-voice meme hits, custom sound-pack builder from YouTube chapters, fixed 2-line headers, and live 5→1 ranking lists.

## What it does automatically
| Step | What happens |
|---|---|
| Find best moments | Scores every half-second by loudness, sudden volume spikes (screams, explosions, hype), "excited" voice tone and scene cuts. The climax lands ~65% into each clip so you get build-up **and** reaction. |
| Smart ranking | Whisper transcribes the top candidates and boosts clips with hype words ("no way", "let's go", "clip that", laughing…). |
| Clean cuts | Start/end snap to sentence edges / quiet moments — nobody gets cut off mid-word. |
| Vertical 9:16 | `blur` (game + blurred fill), `crop`, `stack` (facecam on top, gameplay below) or `landscape` 16:9. |
| Captions | Big bold word-by-word captions, current word highlighted, pop animation. |
| Hook title | Box title at the top for the first 3 s — uses the best line the streamer actually said. |
| Voice | AI voiceover hook ("Wait for it…") and optional outro ("Follow for more!"); game audio ducks automatically while it talks. |
| Music | Background music that auto-ducks under gameplay/voice, fades in/out. |
| Polish | Punch-in zoom on the peak moment, progress bar, fades, loudness normalised to -14 LUFS (platform standard). |
| Output | `clip_01_….mp4` … + thumbnail `.jpg` for each, `clips.json` (timestamps, titles, transcripts), and FINAL videos ready per platform (below). |

## Instagram / YouTube / Snapchat
Every clip is 1080×1920 vertical, H.264 + AAC, 30 fps, -14 LUFS, so you can upload it straight to all three.
Titles and captions sit inside the safe zone, so the app's buttons don't cover them.

| File | Platform | Max length |
|---|---|---|
| `FINAL_YouTube_Shorts.mp4` | YouTube Shorts | 3 min |
| `FINAL_Instagram_Reels.mp4` | Instagram Reels | 3 min |
| `FINAL_Snapchat_Spotlight_part1.mp4`, `_part2` … | Snapchat Spotlight | 60 s |

If the clips together are longer than a platform allows, the final is split into `_part1`, `_part2` … automatically.
Each single `clip_XX` (default 35 s) also works on its own on every platform.
Only want one platform? Use `--platform insta`, `youtube` or `snap`.

## Moment mode (best + smallest)
Found a great moment? Paste the link with its timestamp (e.g. a Twitch "Share at current time" link
`...videos/123?t=3h0m35s`) or type timestamps like `3:00:35, 1:22:10`.
ClipForge downloads only ~2 minutes around each one (~30-60 MB at 720p) and makes one finished clip per timestamp.
```bash
python clipforge.py "https://www.twitch.tv/videos/2939504732?t=3h0m35s"
```
```bash
python clipforge.py "https://www.twitch.tv/videos/2939504732" -m "3:00:35, 1:22:10"
```

## Compilations (Top 5 / 1 in a billion)
Put several streams/videos in the box, one per line (optionally with timestamps: `link | 3:00:35, 1:22:10`),
choose **What to make** = Best-of or Top 5 countdown, tick **Narrator**, and go. You get one vertical Short:
a fixed two-line title header, a ranking list on the left that fills in (`5.` ... `1.`, coloured numbers + label),
`#N` cards, white flash + whoosh between moments, and a meme sting + sticker at the END of each moment matched to its
mood (shock = deep boom + 💀 + dark edges, funny = trombone/boing + 😭, hype = air horn + 🔥, awkward = crickets + 😐,
wholesome = chime + ❤️; or your own sounds folder with `--stings DIR`). `FOLLOW FOR MORE` only in the last 2 s.
Optional narrator (`--narrator`, off by default), plus a posting kit with title, hashtags for every streamer and credit links.
Use **Only FIND moments first** to pick and order the moments yourself in the picker window.
**Save voice sample** writes `voice_sample.mp3` so you can hear the narrator first (default `en-US-BrianNeural`).

Long marathon streams (6 h+) are scanned in resumable chunks (`--chunk-min`, default 90): only one chunk of
audio is on disk at a time, and a rerun continues where it stopped.

## Sound pack from a YouTube video
**Make sound pack from a YouTube video with chapters** (or `--sound-pack URL --sound-dir DIR`) downloads only the audio,
makes one short (max 3 s), trimmed, loudness-levelled `<chapter title>.mp3` per chapter and selects that folder for
"Sound at the end of each moment". Check the video's terms first (many packs are "personal use only"); meme sounds
in posted Shorts can get copyright claims.

## Find first, then clip (recommended)
1. Tick **Only FIND moments first** (or `--find-only`): ClipForge saves one preview picture per moment
   (`moment_HH-MM-SS.jpg`: 12 frames spread over the whole hot section with timestamps, the peak frame outlined
   in red, and an excitement + chat chart underneath) plus `moments.txt` with the peak's signals. Nothing is rendered.
2. Look at the pictures, put the timestamps you like into **Timestamps** (e.g. `0:34:46, 1:12:05`) and run again:
   only those clips are made. Automatic picking is good at finding candidates; your eye decides what is postable.

## How moments are picked
1. **Your timestamps** (or a link with `?t=`), if you give any.
2. **YouTube "Most replayed" + comment timestamps** ("12:10 bro crashed out"): where real viewers point (used automatically).
3. Otherwise **Smart scan** (long videos) or a **full scan** (short videos), plus chat-replay spikes when the site has a chat replay.

Inside a "Most replayed" bar (2-6 min wide on long streams) or around a rough typed time, ClipForge downloads the whole
bar + 30 s each side and scores every half second by loudness jumps / screams, scene changes, motion and hype words,
plus **chat messages per second** when **Use chat for exact peaks** (`--chat-peaks`, off by default) is ticked: on
YouTube only that section's chat is fetched (max ~20 MB / 60 s per section); other sites only for streams up to 2 h. The chosen peak and its signal values go into `clip_XX.txt` (`PEAK:`).

Each candidate is scored as **streamer hype x gameplay action**: crashouts (sustained yelling/laughing, dense swearing) and game events (explosions, crashes) count most; still maps/menus, black/loading screens and letterboxed cutscenes are ranked down.

## YouTube videos vs Twitch streams
| Video type | What ClipForge does | Download |
|---|---|---|
| **YouTube video** (5-45 min) | downloads the whole video and scans sound + picture | ~1.8 GB/hour at 720p |
| **Twitch / Kick stream** (hours) | **Smart scan**: downloads only the audio of the whole stream, finds the best moments, then downloads ~40 s of video around each | ~70 MB/hour + ~15 MB per clip |

`--mode auto` (default) picks Smart scan when there is more than 45 minutes to scan. Force with `--mode youtube` or `--mode twitch`.

## Install (Windows / Mac / Linux)
1. Install **Python 3.9+** and **ffmpeg** (Windows: `winget install ffmpeg`, Mac: `brew install ffmpeg`, Linux: `sudo apt install ffmpeg`).
2. In this folder:
   ```bash
   pip install -r requirements.txt
   ```
The first run downloads the Whisper model (~150 MB for `base`).

## Use it
**Easy mode (window):**
```bash
python clipforge_gui.py
```

**Command line:**
```bash
python clipforge.py my_stream.mp4
```
```bash
python clipforge.py my_stream.mp4 -n 10 --length 45 --music ./music --outro "Follow for more!"
```
Facecam on top, gameplay below (facecam box as fractions of the frame: x:y:width:height — this one is the top-right corner):
```bash
python clipforge.py my_stream.mp4 --layout stack --facecam 0.75:0:0.25:0.3
```
Your own voiceover line and a different voice:
```bash
python clipforge.py my_stream.mp4 --voiceover "This is the craziest play of the year" --voice en-GB-RyanNeural
```
Twitch / YouTube VOD link (with `yt-dlp` installed):
```bash
python clipforge.py "https://www.twitch.tv/videos/123456789" -n 8
```

### Useful options
| Option | Meaning |
|---|---|
| `-m "3:00:35, 1:22:10"` | moment mode: one clip per timestamp (`--before` / `--after` seconds to grab, default 60) |
| `--start 1:00:00 --end 2:00:00` | only clip this part of the stream (downloads just that part - much faster and smaller) |
| `--quality 720` | download quality for links: 480 / 720 (default) / 1080 / best |
| `-n 8` | number of clips |
| `--length 35` / `--min-len` / `--max-len` | clip length in seconds |
| `--layout blur\|crop\|stack\|landscape` | output format |
| `--music hype\|chill\|suspense\|auto` | built-in copyright-free beats (made by ClipForge itself), auto-ducked under the streamer |
| `--music file_or_folder` | or your own music (random track per clip from a folder) |
| `--commentary auto` | mysterious narrator: hook, "Wait for it..." + whoosh + darkened edges before the moment, boom on it, reaction line after. Or your own: `"opener \| tease \| after"` |
| `--no-flash` / `--no-memes` | turn off the flash-forward hook (opens on the most action-packed second near the moment) or meme sounds + stickers |
| `--replay` | add a short slow-mo REPLAY after the moment - off by default, and only used when there is real on-screen action |
| `--no-motion-check` | turn off the gameplay check. By default a moment's score is streamer hype x gameplay action: still maps/menus, black/loading screens and letterboxed cutscenes are ranked down, explosions/crashes (deep-bass hits) count extra. Smart scan checks the picture with tiny 160p previews |
| `--memes` | add meme sounds + stickers (off by default) |
| `--fixed-length` | always use `--length`; by default clips end ~1.5 s after the reaction dies down (8-35 s) |
| `--layout auto` | default: stack if a facecam is found (auto-detected), else crop |
| `--no-comments` | don't read YouTube comments for timestamps like "3:45 LMAO" |
| `--no-bleep` | don't bleep swears in the first 5 s |
| `--compile N --format top5\|best-of` | one compilation Short of the top N moments across all links |
| `--narrator` / `--narrator-voice` / `--narration` | compilation voiceover (default voice en-US-BrianNeural; your own lines: `intro \| line1 \| ... \| outro`) |
| `--voice-sample` | save voice_sample.mp3 of the narrator voice and exit |
| `--per-stream N` | moments per link when several links are given |
| `--chunk-min` | Smart scan chunk size (resumable, one chunk on disk at a time) |
| `--find-only` | only find moments: preview picture per moment + moments.txt, no clips |
| `--no-heatmap` | don't use YouTube's Most replayed graph |
| `--keep-game-subs` | crop/stack: keep the bottom of the game picture (by default it's trimmed so the game's own subtitles don't show twice) |
| `--no-censor` | show swear words in captions (default hides them: `F**K`) |
| `--voiceover auto\|off\|"your text"` | voiceover hook |
| `--voice` | any edge-tts voice, e.g. `en-US-AriaNeural`, `hi-IN-MadhurNeural` |
| `--outro "Follow for more!"` | spoken + on-screen outro |
| `--whisper-model small` | better captions (slower). `tiny` = fastest |
| `--language en` | force caption language |
| `--caption-color green` | yellow / green / red / cyan / pink |
| `--title "TEXT"` / `--no-title` | fixed title or none |
| `--zoom 0` / `--no-progress-bar` | turn off effects |
| `--encoder h264_nvenc` | NVIDIA GPU encoding (much faster); `h264_qsv` Intel, `h264_amf` AMD |
| `--fast` | faster analysis for very long (5h+) VODs |
| `--platform all\|youtube\|insta\|snap` | which FINAL videos to make |
| `--order score` | final reel ordered best-first instead of chronological |

## Disk space
Temporary files go inside your **output folder**, so pick an output folder on a drive with free space
(a pendrive formatted NTFS/exFAT works too). ClipForge checks free space before downloading and always
deletes its temporary files afterwards. Rough download sizes at 720p: **~1.8 GB per hour** of stream.

## What you get per clip
- `clip_XX_<title>.mp4`: the clip
- `clip_XX_<title>.txt`: posting kit - title, caption, hashtags, credit line, link to the moment
- `clip_XX_<title>_sheet.jpg`: 10 frames in a grid to judge the clip without opening it
- `clip_XX_<title>.jpg`: thumbnail

## Tips
- Put a few royalty-free tracks in a `music` folder and pass `--music music`.
- For multi-hour streams: `--fast --whisper-model tiny --encoder h264_nvenc`.
- Only clip content you own or have permission to use.
