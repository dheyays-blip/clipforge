#!/usr/bin/env python3
"""Simple desktop window for ClipForge (uses only the Python standard library)."""
import contextlib
import io
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import clipforge


class _QueueWriter(io.TextIOBase):
    def __init__(self, q):
        self.q = q

    def write(self, s):
        self.q.put(s)
        return len(s)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ClipForge 2.0 - YouTube & Stream Auto Clipper")
        sh = self.winfo_screenheight()
        self.geometry(f"880x{min(980, sh - 120)}+40+10")
        self.q = queue.Queue()
        self.keep_order_next = False
        self.last_find = False
        self.after(100, self.poll)
        # bottom bar (always visible): Make clips button + progress log
        bottom = ttk.Frame(self, padding=(12, 4, 12, 12))
        bottom.pack(side="bottom", fill="x")
        self.btn = ttk.Button(bottom, text="Make clips", command=self.start)
        self.btn.pack(fill="x", pady=(0, 6), ipady=4)
        self.log = tk.Text(bottom, height=9, bg="#111", fg="#ddd")
        self.log.pack(fill="x")
        # scrollable settings area (mouse wheel works anywhere on it)
        outer = ttk.Frame(self)
        outer.pack(side="top", fill="both", expand=True)
        canvas = tk.Canvas(outer, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        f = ttk.Frame(canvas, padding=12)
        win = canvas.create_window((0, 0), window=f, anchor="nw")
        f.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        self.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        self.bind_all("<Button-4>", lambda e: canvas.yview_scroll(-1, "units"))
        self.bind_all("<Button-5>", lambda e: canvas.yview_scroll(1, "units"))
        f.columnconfigure(1, weight=1)
        self.vars = {}
        row = 0

        def add(label, key, default="", browse=None, widget="entry", values=None, on_change=None, show=None):
            nonlocal row
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w", pady=3)
            v = tk.StringVar(value=default)
            self.vars[key] = v
            if widget in ("combo", "editcombo"):
                cb = ttk.Combobox(f, textvariable=v, values=values,
                                  state="readonly" if widget == "combo" else "normal")
                cb.grid(row=row, column=1, sticky="ew")
                if on_change:
                    cb.bind("<<ComboboxSelected>>", lambda _e: on_change(v.get()))
            else:
                kw = {"show": show} if show else {}
                ttk.Entry(f, textvariable=v, **kw).grid(row=row, column=1, sticky="ew")
            if browse:
                ttk.Button(f, text="Browse", command=lambda: self.browse(v, browse)).grid(
                    row=row, column=2, padx=4)
            row += 1

        def header(text):
            nonlocal row
            ttk.Label(f, text=text, font=("Segoe UI", 10, "bold")).grid(
                row=row, column=0, columnspan=3, sticky="w", pady=(10, 2))
            row += 1

        header("1. What to clip")
        add("Quick Preset (1-click)", "preset", "YouTube Video (Smart)", widget="combo",
            values=["YouTube Video (Smart)", "Podcast / Interview", "Gaming Video",
                    "Livestream / IRL", "Top 5 Countdown", "Custom"],
            on_change=self.apply_preset)
        ttk.Label(f, foreground="#666", text="Pick a preset to auto-fill the best layout, captions, length & jump-cuts "
                  "(you can still tweak anything below).", wraplength=560).grid(
            row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("Video type", "mode", "Auto (picks for you)", widget="combo",
            values=["Auto (picks for you)", "Short video (5-45 min, e.g. YouTube)",
                    "Long video / stream (hours - Twitch, Kick or long YouTube)"])
        ttk.Label(f, foreground="#666", text="YouTube links use the 'Most replayed' graph automatically (the parts "
                  "viewers rewatched most). Otherwise: short = downloads the whole video and scans it. "
                  "Twitch = Smart scan: listens to the audio of the whole stream first (~70 MB/hour), then downloads "
                  "video only around the best moments. With timestamps, only those moments are downloaded.",
                  wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        ttk.Label(f, text="Streams / videos\n(one per line)").grid(row=row, column=0, sticky="nw", pady=3)
        self.links = tk.Text(f, height=4, wrap="none")
        self.links.grid(row=row, column=1, sticky="ew")
        ttk.Button(f, text="Add file", command=self.add_file).grid(row=row, column=2, padx=4, sticky="n")
        row += 1
        ttk.Label(f, foreground="#666", text="YouTube / Twitch / Kick links or video files, one per line. Optional "
                  "timestamps per line: https://www.twitch.tv/videos/123 | 3:00:35, 1:22:10",
                  wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("Timestamps (e.g. 3:00:35, 1:22:10)", "moments", "")
        ttk.Label(f, foreground="#666", text="Tip: a Twitch link with ?t=3h0m35s works alone. One clip per "
                  "timestamp, only ~2 min downloaded each. Leave empty to scan the whole video / range below.",
                  wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("…or scan from (optional)", "start", "")
        add("…to (optional)", "end", "")
        add("What to make", "make", "Separate clips", widget="combo",
            values=["Separate clips", "Compilation - Best-of (1 in a billion style)",
                    "Compilation - Top 5 countdown (#5 to #1)"])
        add("How many clips / moments in the Short", "num", "5")
        add("Moments per stream (several links)", "per_stream", "3")
        self.find_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Only FIND moments first (fast): saves a preview picture per moment + moments.txt. "
                        "Then put the timestamps you like in 'Timestamps' and run again to make just those clips",
                        variable=self.find_only).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        self.chat_peaks = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Use chat for exact peaks (slower; YouTube fetches only each hot section's chat)",
                        variable=self.chat_peaks).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1

        header("2. Output")
        add("Save clips to (needs free space)", "out", str(Path.home() / "ClipForge_output"), browse="dir")
        add("Final videos for", "platform", "all", widget="combo", values=["all", "youtube", "insta", "snap"])
        add("Download quality", "quality", "720", widget="combo", values=["480", "720", "1080", "best"])

        header("3. Style")
        add("Clip length (sec)", "length", "35")
        add("Layout", "layout", "smart_face (track speaker / 2-person split)", widget="combo",
            values=["smart_face (track speaker / 2-person split)",
                    "auto (stack if a facecam is found, else crop)", "crop", "stack", "blur",
                    "landscape (wide - NOT for Shorts/Reels/Snap)"])
        add("Facecam box (empty = auto-detect)", "facecam", "")
        add("Caption style", "caption_style", "hormozi (bold active-word pop)", widget="combo",
            values=["hormozi (bold active-word pop)", "clean", "podcast", "classic"])
        add("Caption language", "caption_lang", "Auto-detect", widget="combo",
            values=["Auto-detect", "English (en)", "Hindi (hi)", "Hinglish (Hindi -> Roman)", "Spanish (es)"])
        add("Caption colour", "caption_color", "yellow", widget="combo",
            values=["yellow", "green", "red", "cyan", "pink"])
        add("Commentary (story narrator)", "commentary", "off", widget="editcombo", values=["off", "auto"])
        ttk.Label(f, foreground="#666", text="auto = mysterious narrator: hook at the start, 'Wait for it...' + "
                  "whoosh before the big moment, boom on it, reaction after. Or type your own 3 lines like: "
                  "This was a normal drive... | Wait for it... | He did NOT see that coming",
                  wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("Voiceover ('off', 'auto' or your text)", "voiceover", "off")
        add("Voice", "voice", "en-US-ChristopherNeural", widget="combo",
            values=["en-US-ChristopherNeural", "en-US-GuyNeural", "en-US-AriaNeural", "en-US-ChristopherNeural",
                    "en-GB-RyanNeural", "en-IN-PrabhatNeural", "hi-IN-MadhurNeural", "es-ES-AlvaroNeural"])
        add("Outro text (optional)", "outro", "Follow for more!")
        add("Background music (pick or Browse)", "music", "none", browse="dir", widget="editcombo",
            values=["none", "hype", "chill", "suspense", "auto"])
        ttk.Label(f, foreground="#666", text="hype / chill / suspense = built-in copyright-free beats that "
                  "get quieter when the streamer talks. Or Browse to a folder of your own music.",
                  wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("Caption accuracy (Whisper)", "whisper_model", "base", widget="combo",
            values=["tiny", "base", "small", "medium"])
        self.captions = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Captions (Whisper)", variable=self.captions).grid(row=row, column=1, sticky="w")
        row += 1
        self.jump_cuts = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Auto jump-cuts: trim dead-air silences (>0.65s) for snappy YouTube Shorts pacing",
                        variable=self.jump_cuts).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("AI Viral Brain key (optional Gemini)", "gemini_key", "", show="*")
        ttk.Label(f, foreground="#666", text="Optional free key from aistudio.google.com — upgrades Viral Scores, "
                  "hook titles & pinned comments. Leave empty for 100% offline mode.", wraplength=560).grid(
            row=row, column=1, columnspan=2, sticky="w")
        row += 1
        header("4. Compilation style")
        add("Title header (2 lines, optional)", "header", "")
        ttk.Label(f, foreground="#666", text="e.g. TOP 5 CRAZIEST SPEED | MOMENTS IN ASIA  (empty = automatic from "
                  "the streamer + countries)", wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("Sound at the end of each moment", "stings", "built-in (matched to the moment)", browse="dir",
            widget="editcombo", values=["built-in (matched to the moment)", "off"])
        ttk.Label(f, foreground="#666", text="Built-in: shock = deep boom + 💀, funny = trombone/boing + 😭, hype = "
                  "air horn + 🔥, awkward = crickets + 😐, wholesome = chime + ❤️. Or Browse to a folder of your own "
                  "sounds (one per moment).", wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        ttk.Button(f, text="Save sound preview (all built-in sounds, names on screen)",
                   command=self.sfx_preview).grid(row=row, column=1, sticky="w", pady=3)
        row += 1
        ttk.Button(f, text="Make sound pack from a YouTube video with chapters", command=self.sound_pack).grid(
            row=row, column=1, sticky="w", pady=3)
        row += 1
        ttk.Label(f, foreground="#a05000", text="Sound packs: check the video's terms (many say 'personal use only'); "
                  "meme sounds in posted Shorts can get copyright claims or muted audio.", wraplength=560).grid(
            row=row, column=1, columnspan=2, sticky="w")
        row += 1
        self.ranking = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Ranking list on screen (5. ... 1. fills in as each moment plays)",
                        variable=self.ranking).grid(row=row, column=1, sticky="w")
        row += 1
        self.narrator = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Narrator voiceover (off by default): intro, a short line before each moment, outro",
                        variable=self.narrator).grid(row=row, column=1, sticky="w")
        row += 1
        add("Narrator voice", "narrator_voice", "en-US-BrianNeural", widget="combo",
            values=["en-US-BrianNeural", "en-US-AndrewNeural", "en-US-EricNeural", "en-US-RogerNeural",
                    "en-GB-RyanNeural", "en-IN-PrabhatNeural", "hi-IN-MadhurNeural", "en-US-ChristopherNeural"])
        add("Your narrator lines (optional)", "narration", "")
        ttk.Label(f, foreground="#666", text="Format: intro | line for 1st moment | 2nd | ... | outro. "
                  "Leave a part empty to keep the automatic line.", wraplength=560).grid(
            row=row, column=1, columnspan=2, sticky="w")
        row += 1
        ttk.Button(f, text="Save voice sample (listen before using)", command=self.voice_sample).grid(
            row=row, column=1, sticky="w", pady=3)
        row += 1

        header("5. Viral edits")
        self.flash = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Flash-forward hook: start with 1s of the big moment, then << REWIND",
                        variable=self.flash).grid(row=row, column=1, sticky="w")
        row += 1
        self.replay = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Instant replay (off by default): short slow-mo REPLAY, only when there is real action",
                        variable=self.replay).grid(row=row, column=1, sticky="w")
        row += 1
        self.memes = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Meme sounds + stickers (off by default): vine boom on WHAT, sad trombone on BRUH, "
                        "air horn on LET'S GO, LMAOOO on laughs", variable=self.memes).grid(
            row=row, column=1, sticky="w")
        row += 1
        self.motion = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Skip still screens: rank down moments over maps, menus or pause screens",
                        variable=self.motion).grid(row=row, column=1, sticky="w")
        row += 1
        self.bleep = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Bleep swear words in the first 5 seconds (YouTube limits reach for early swearing)",
                        variable=self.bleep).grid(row=row, column=1, sticky="w")
        row += 1
        self.censor = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Hide swear words in captions (F**K) - safer for YouTube",
                        variable=self.censor).grid(row=row, column=1, sticky="w")
        row += 1
        self.load_settings()

    SETTINGS = Path.home() / ".clipforge_settings_v6.json"

    def apply_preset(self, name: str):
        """1-click tuning for YouTube Videos, Podcasts, Gaming, Livestreams, or Top 5 Countdowns."""
        if name.startswith("YouTube Video"):
            self.vars["mode"].set("Auto (picks for you)")
            self.vars["make"].set("Separate clips")
            self.vars["length"].set("35")
            self.vars["layout"].set("smart_face (track speaker / 2-person split)")
            self.vars["caption_style"].set("hormozi (bold active-word pop)")
            self.jump_cuts.set(True)
            self.motion.set(False)
            self.memes.set(False)
        elif name.startswith("Podcast"):
            self.vars["mode"].set("Auto (picks for you)")
            self.vars["make"].set("Separate clips")
            self.vars["length"].set("45")
            self.vars["layout"].set("smart_face (track speaker / 2-person split)")
            self.vars["caption_style"].set("podcast")
            self.jump_cuts.set(True)
            self.motion.set(False)
            self.memes.set(False)
        elif name.startswith("Gaming"):
            self.vars["mode"].set("Auto (picks for you)")
            self.vars["make"].set("Separate clips")
            self.vars["length"].set("25")
            self.vars["layout"].set("auto (stack if a facecam is found, else crop)")
            self.vars["caption_style"].set("hormozi (bold active-word pop)")
            self.jump_cuts.set(False)
            self.motion.set(True)
        elif name.startswith("Livestream"):
            self.vars["mode"].set("Long video / stream (hours - Twitch, Kick or long YouTube)")
            self.vars["make"].set("Separate clips")
            self.vars["length"].set("25")
            self.vars["layout"].set("auto (stack if a facecam is found, else crop)")
            self.vars["caption_style"].set("hormozi (bold active-word pop)")
            self.jump_cuts.set(False)
            self.motion.set(True)
        elif name.startswith("Top 5"):
            self.vars["make"].set("Compilation - Top 5 countdown (#5 to #1)")
            self.vars["num"].set("5")
            self.vars["length"].set("25")
            self.vars["layout"].set("auto (stack if a facecam is found, else crop)")
            self.vars["caption_style"].set("hormozi (bold active-word pop)")
            self.jump_cuts.set(False)
            self.motion.set(True)
            self.narrator.set(False)

    def load_settings(self):
        try:
            import json
            if self.SETTINGS.exists():
                data = json.loads(self.SETTINGS.read_text(encoding="utf-8"))
            else:   # carry over older settings (output folder, stings etc.) while adopting ClipForge 2.0 defaults
                data = {}
                for oldname in (".clipforge_settings_v5.json", ".clipforge_settings_v4.json",
                                ".clipforge_settings_v3.json", ".clipforge_settings_v2.json"):
                    old = self.SETTINGS.with_name(oldname)
                    if old.exists():
                        data = json.loads(old.read_text(encoding="utf-8"))
                        break
                for k in ("commentary", "layout", "music", "facecam", "length", "make"):
                    data.pop(k, None)
            for k, v in data.items():
                if k in self.vars and k not in ("input", "moments"):
                    self.vars[k].set(v)
            if "jump_cuts" in data:
                self.jump_cuts.set(bool(data["jump_cuts"]))
            if "motion" in data:
                self.motion.set(bool(data["motion"]))
        except Exception:
            pass

    def save_settings(self):
        try:
            import json
            payload = {k: v.get() for k, v in self.vars.items()}
            payload["jump_cuts"] = self.jump_cuts.get()
            payload["motion"] = self.motion.get()
            self.SETTINGS.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass

    def browse(self, var, kind):
        p = filedialog.askopenfilename() if kind == "file" else filedialog.askdirectory()
        if p:
            var.set(p)

    def start(self):
        v = {k: x.get().strip() for k, x in self.vars.items()}
        v["input"] = self.links.get("1.0", "end").strip()
        if not v["input"]:
            messagebox.showerror("ClipForge", "Paste a stream link or pick a video first")
            return
        self.save_settings()
        cmd = [v["input"], "-o", v["out"],
               "-n", v["num"], "--length", v["length"], "--layout", v["layout"].split()[0],
               "--voiceover", v["voiceover"] or "off", "--voice", v["voice"],
               "--caption-color", v["caption_color"], "--whisper-model", v["whisper_model"],
               "--caption-style", (v.get("caption_style") or "hormozi").split()[0],
               "--platform", v["platform"]]
        cl = v.get("caption_lang", "")
        if cl.startswith("Hinglish"):
            cmd += ["--hinglish"]
        elif "(en)" in cl:
            cmd += ["--language", "en"]
        elif "(hi)" in cl:
            cmd += ["--language", "hi"]
        elif "(es)" in cl:
            cmd += ["--language", "es"]
        if self.jump_cuts.get():
            cmd += ["--jump-cuts"]
        if v.get("gemini_key"):
            cmd += ["--gemini-key", v["gemini_key"]]
        cmd += ["--commentary", v["commentary"] or "off"]
        mode = v.get("mode", "")
        cmd += ["--mode", "youtube" if mode.startswith(("Short", "YouTube")) else
                "twitch" if mode.startswith(("Long", "Twitch")) else "auto"]
        if v["moments"]:
            cmd += ["--moments", v["moments"]]
        if v["start"]:
            cmd += ["--start", v["start"]]
        if v["end"]:
            cmd += ["--end", v["end"]]
        cmd += ["--quality", v["quality"]]
        if v["layout"].startswith("stack") and v["facecam"].strip():
            cmd += ["--facecam", v["facecam"]]
        if v["outro"]:
            cmd += ["--outro", v["outro"]]
        if v["music"] and v["music"].lower() != "none":
            cmd += ["--music", v["music"]]
        if not self.censor.get():
            cmd += ["--no-censor"]
        if self.flash.get():
            cmd += ["--flash"]
        if self.replay.get():
            cmd += ["--replay"]
        if self.memes.get():
            cmd += ["--memes"]
        if self.find_only.get():
            cmd += ["--find-only"]
        if self.chat_peaks.get():
            cmd += ["--chat-peaks"]
        make = v.get("make", "")
        if make.startswith("Compilation"):
            cmd += ["--compile", v["num"] or "5", "--format", "top5" if "Top 5" in make else "best-of"]
            st = v.get("stings", "")
            cmd += ["--stings", "off" if st == "off" else "builtin" if st.startswith("built-in") or not st else st]
            if v.get("header"):
                cmd += ["--header", v["header"]]
            if not self.ranking.get():
                cmd += ["--no-ranking-list"]
            if self.narrator.get():
                cmd += ["--narrator", "--narrator-voice", v["narrator_voice"]]
                if v["narration"]:
                    cmd += ["--narration", v["narration"]]
        if v.get("per_stream", "").isdigit() and len(v["input"].splitlines()) > 1:
            cmd += ["--per-stream", v["per_stream"]]
        if self.keep_order_next:
            cmd += ["--keep-order"]
            self.keep_order_next = False
        self.last_find = self.find_only.get()
        if not self.bleep.get():
            cmd += ["--no-bleep"]
        if not self.motion.get():
            cmd += ["--no-motion-check"]
        if not self.captions.get():
            cmd += ["--no-captions"]
        self.btn.config(state="disabled")
        self.log.delete("1.0", "end")
        threading.Thread(target=self.worker, args=(cmd, v["out"]), daemon=True).start()

    def add_file(self):
        p = filedialog.askopenfilename()
        if p:
            cur = self.links.get("1.0", "end").strip()
            self.links.insert("end", ("\n" if cur else "") + p)

    def voice_sample(self):
        out = self.vars["out"].get().strip()
        self.btn.config(state="disabled")
        self.log.delete("1.0", "end")
        self.last_find = False
        argv = ["--voice-sample", "-o", out, "--narrator-voice", self.vars["narrator_voice"].get()]
        threading.Thread(target=self.worker, args=(argv, out), daemon=True).start()

    def sound_pack(self):
        from tkinter import simpledialog
        url = simpledialog.askstring("Sound pack", "YouTube link of a sound effects video WITH chapters:", parent=self)
        if not url:
            return
        out = self.vars["out"].get().strip()
        cands = [Path(out) / "sounds", Path(out).parent / "sounds"]   # reuse an existing sounds folder
        folder = str(next((c for c in cands if c.is_dir()), cands[1]))
        self.pack_folder = folder
        self.btn.config(state="disabled")
        self.log.delete("1.0", "end")
        self.last_find = False
        argv = ["--sound-pack", url.strip(), "--sound-dir", folder, "-o", out,
                "--whisper-model", self.vars["whisper_model"].get()]
        threading.Thread(target=self.worker, args=(argv, folder), daemon=True).start()

    def sfx_preview(self):
        out = self.vars["out"].get().strip()
        self.btn.config(state="disabled")
        self.log.delete("1.0", "end")
        self.last_find = False
        threading.Thread(target=self.worker, args=(["--sfx-preview", "-o", out], out), daemon=True).start()

    def open_picker(self, out):
        """After 'find': tick the moments to keep, set their order, then make the clips / Short from them."""
        import json
        import os
        pj = Path(out) / "picks.json"
        if not pj.exists():
            return
        picks = sorted(json.loads(pj.read_text(encoding="utf-8")), key=lambda p: -p.get("score", 0))
        win = tk.Toplevel(self)
        win.title("Pick your moments")
        win.geometry("900x560+40+30")
        win.transient(self)
        win.lift()
        win.focus_force()
        ttk.Label(win, text="Tick the moments to keep. 'Order' = position in the Short (1 = first; for Top 5, "
                  "first = #5 ... last = #1). 'View' opens the preview picture.", wraplength=780).pack(
            anchor="w", padx=10, pady=6)
        box = ttk.Frame(win)
        box.pack(fill="both", expand=True, padx=10)
        rows = []
        ttk.Label(box, text="Keep").grid(row=0, column=0)
        ttk.Label(box, text="Order").grid(row=0, column=1)
        ttk.Label(box, text="Nudge(s)").grid(row=0, column=2)
        ttk.Label(box, text="Label on the list (2-4 words, optional)").grid(row=0, column=3, sticky="w")
        ttk.Label(box, text="Viral Score & Moment").grid(row=0, column=4, sticky="w")
        for i, p in enumerate(picks, 1):
            keep = tk.BooleanVar(value=i <= 5)
            order = tk.StringVar(value=str(i) if i <= 5 else "")
            nudge = tk.StringVar(value="0")
            label = tk.StringVar(value="")
            ttk.Checkbutton(box, variable=keep).grid(row=i, column=0)
            ttk.Entry(box, textvariable=order, width=4).grid(row=i, column=1, padx=3)
            ttk.Entry(box, textvariable=nudge, width=5).grid(row=i, column=2, padx=3)
            ttk.Entry(box, textvariable=label, width=20).grid(row=i, column=3, padx=4, sticky="w")
            vs_txt = f"{p['viral_score']}/100  " if p.get("viral_score") else ""
            ttk.Label(box, text=f"{vs_txt}{p['who']}  {p['time']}   {p.get('quote', '')[:42]}").grid(
                row=i, column=4, sticky="w")
            ttk.Button(box, text="View", command=lambda f=p["sheet"]: os.startfile(str(Path(out) / f))
                       if hasattr(os, "startfile") else None).grid(row=i, column=5, padx=4)
            rows.append((keep, order, nudge, p, label))

        def make():
            chosen = [(int(o.get()) if o.get().strip().isdigit() else 999, i, nd.get().strip(), p, lb.get().strip())
                      for i, (k, o, nd, p, lb) in enumerate(rows) if k.get()]
            if not chosen:
                messagebox.showerror("ClipForge", "Tick at least one moment", parent=win)
                return
            chosen.sort()
            out_lines = []
            for _, _, nd_s, p, lb in chosen:
                t_str = p["time"]
                try:
                    shift_s = float(nd_s) if nd_s else 0.0
                    if abs(shift_s) >= 0.5:
                        base_s = clipforge.parse_time(t_str) or 0.0
                        t_str = clipforge.fmt_time(max(0.0, base_s + shift_s)).split(".")[0]
                except ValueError:
                    pass
                out_lines.append(f"{p['link']} | {t_str}" + (f" | {lb}" if lb else ""))
            self.links.delete("1.0", "end")
            self.links.insert("1.0", "\n".join(out_lines))
            self.vars["moments"].set("")
            self.find_only.set(False)
            self.keep_order_next = True
            if len(chosen) > 1 and not self.vars["make"].get().startswith("Compilation"):
                pass   # separate clips of the picked moments
            self.vars["num"].set(str(len(chosen)))
            win.destroy()
            self.start()
        ttk.Button(win, text="Make clips / Short from the ticked moments", command=make).pack(fill="x", padx=10, pady=8)

    def worker(self, argv, out):
        code = 0
        w = _QueueWriter(self.q)
        with contextlib.redirect_stdout(w), contextlib.redirect_stderr(w):
            try:
                clipforge.main(argv)
            except SystemExit as e:
                code = 0 if e.code in (None, 0) else 1
                if isinstance(e.code, str):
                    print(e.code)
            except Exception as e:
                code = 1
                print(f"ERROR: {e}")
        self.after(0, self.done, code, out)

    def poll(self):
        buf = ""
        while not self.q.empty():
            buf += self.q.get_nowait()
        if buf:
            for part in buf.replace("\r", "\n").splitlines():
                if part.strip():
                    self.append(part + "\n")
        self.after(150, self.poll)

    def append(self, s):
        self.log.insert("end", s)
        self.log.see("end")

    def done(self, code, out):
        self.btn.config(state="normal")
        if code == 0 and getattr(self, "pack_folder", None):
            self.vars["stings"].set(self.pack_folder)
            messagebox.showinfo("ClipForge", f"Sound pack saved in:\n{self.pack_folder}\n\nIt is now selected for "
                                "'Sound at the end of each moment'.")
            self.pack_folder = None
            return
        if code == 0 and getattr(self, "last_find", False):
            self.open_picker(out)
            return
        if code == 0:
            if messagebox.askyesno("ClipForge", f"Done! Saved in:\n{out}\n\nOpen the folder?"):
                try:
                    import os
                    os.startfile(out)  # Windows
                except Exception:
                    pass
        else:
            messagebox.showerror("ClipForge", "Something went wrong - see the log.")


if __name__ == "__main__":
    App().mainloop()
