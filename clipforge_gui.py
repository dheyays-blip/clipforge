#!/usr/bin/env python3
"""ClipForge Studio — Modern Dark Desktop UI (uses only Python stdlib Tkinter)."""
import contextlib
import io
import json
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import clipforge

BG = "#0f1117"
CARD = "#171b26"
FIELD = "#202636"
FG = "#f1f5f9"
MUTED = "#94a3b8"
ACCENT = "#7c3aed"
ACCENT_HOV = "#8b5cf6"
CYAN = "#06b6d4"
WARN = "#f59e0b"
BORDER = "#2a3245"


class _QueueWriter(io.TextIOBase):
    def __init__(self, q):
        self.q = q

    def write(self, s):
        self.q.put(s)
        return len(s)


class App(tk.Tk):
    SETTINGS = Path.home() / ".clipforge_settings_v6.json"

    def __init__(self):
        super().__init__()
        self.title("ClipForge Studio v3.0 — AI YouTube & Stream Clipper")
        sh = self.winfo_screenheight()
        self.geometry(f"940x{min(960, sh - 90)}+40+10")
        self.configure(bg=BG)
        self.q = queue.Queue()
        self.keep_order_next = False
        self.last_find = False
        self.pack_folder = None
        self.vars = {}
        self._setup_theme()
        self._build_ui()
        self.load_settings()
        self.after(100, self.poll)

    def _setup_theme(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure(".", background=BG, foreground=FG, font=("Segoe UI", 9))
        st.configure("TFrame", background=BG)
        st.configure("Card.TFrame", background=CARD)
        st.configure("TLabel", background=BG, foreground=FG)
        st.configure("Card.TLabel", background=CARD, foreground=FG)
        st.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=("Segoe UI", 8))
        st.configure("Warn.TLabel", background=CARD, foreground=WARN, font=("Segoe UI", 8))
        st.configure("Head.TLabel", background=CARD, foreground=CYAN, font=("Segoe UI", 10, "bold"))
        st.configure("Title.TLabel", background=BG, foreground=FG, font=("Segoe UI", 15, "bold"))
        st.configure("Sub.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 9))
        st.configure("TEntry", fieldbackground=FIELD, foreground=FG, insertcolor=FG, bordercolor=BORDER)
        st.configure("TCombobox", fieldbackground=FIELD, background=FIELD, foreground=FG,
                     arrowcolor=FG, bordercolor=BORDER, selectbackground=ACCENT, selectforeground=FG)
        st.map("TCombobox", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", FG)])
        st.configure("TCheckbutton", background=CARD, foreground=FG)
        st.map("TCheckbutton", background=[("active", CARD)], foreground=[("active", FG)])
        st.configure("TButton", background=FIELD, foreground=FG, bordercolor=BORDER, padding=(10, 5))
        st.map("TButton", background=[("active", BORDER)], foreground=[("active", FG)])
        st.configure("Accent.TButton", background=ACCENT, foreground="#ffffff",
                     font=("Segoe UI", 10, "bold"), padding=(14, 9))
        st.map("Accent.TButton", background=[("active", ACCENT_HOV), ("disabled", BORDER)])
        st.configure("TNotebook", background=BG, borderwidth=0)
        st.configure("TNotebook.Tab", background=CARD, foreground=MUTED, padding=(16, 7),
                     font=("Segoe UI", 9, "bold"))
        st.map("TNotebook.Tab", background=[("selected", ACCENT)], foreground=[("selected", "#ffffff")])
        st.configure("Horizontal.TProgressbar", troughcolor=FIELD, background=CYAN, bordercolor=BORDER)
        self.option_add("*TCombobox*Listbox.background", FIELD)
        self.option_add("*TCombobox*Listbox.foreground", FG)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)

    def _make_scrollable(self, parent):
        canvas = tk.Canvas(parent, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = ttk.Frame(canvas, style="Card.TFrame", padding=14)
        win = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win, width=e.width))
        canvas.bind("<Enter>", lambda _e: self._bind_wheel(canvas))
        inner.columnconfigure(1, weight=1)
        return inner

    def _bind_wheel(self, canvas):
        self.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        self.bind_all("<Button-4>", lambda _e: canvas.yview_scroll(-1, "units"))
        self.bind_all("<Button-5>", lambda _e: canvas.yview_scroll(1, "units"))

    def _build_ui(self):
        # Top banner
        top = ttk.Frame(self, padding=(14, 10, 14, 4))
        top.pack(side="top", fill="x")
        ttk.Label(top, text="⚡ ClipForge Studio", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="   YouTube Video & Stream Viral Clipper — 100% Free & Local",
                  style="Sub.TLabel").pack(side="left", pady=(4, 0))
        ttk.Button(top, text="Open Output", command=self.open_output).pack(side="right")

        # Bottom action bar (always visible)
        bottom = ttk.Frame(self, padding=(14, 6, 14, 12))
        bottom.pack(side="bottom", fill="x")
        btn_row = ttk.Frame(bottom)
        btn_row.pack(fill="x", pady=(0, 6))
        self.btn = ttk.Button(btn_row, text="🚀  MAKE VIRAL CLIPS", style="Accent.TButton", command=self.start)
        self.btn.pack(side="left", fill="x", expand=True)
        self.status_lbl = ttk.Label(bottom, text="Ready — paste a YouTube link or video file above.",
                                    foreground=CYAN)
        self.status_lbl.pack(anchor="w", pady=(0, 3))
        self.prog = ttk.Progressbar(bottom, mode="indeterminate")
        self.prog.pack(fill="x", pady=(0, 6))
        self.log = tk.Text(bottom, height=8, bg="#090b10", fg="#cbd5e1", insertbackground=FG,
                           relief="flat", font=("Consolas", 9), padx=8, pady=6)
        self.log.pack(fill="x")

        # Tabs
        nb = ttk.Notebook(self)
        nb.pack(side="top", fill="both", expand=True, padx=14, pady=4)
        tab_studio = ttk.Frame(nb)
        tab_pro = ttk.Frame(nb)
        nb.add(tab_studio, text="🎬  Studio (Quick Mode)")
        nb.add(tab_pro, text="⚙️  Pro Controls & Compilations")

        f1 = self._make_scrollable(tab_studio)
        f2 = self._make_scrollable(tab_pro)

        def make_helpers(frame):
            r = [0]

            def add(label, key, default="", browse=None, widget="entry", values=None, on_change=None, show=None):
                ttk.Label(frame, text=label, style="Card.TLabel").grid(row=r[0], column=0, sticky="w", pady=4, padx=(0, 10))
                v = tk.StringVar(value=default)
                self.vars[key] = v
                if widget in ("combo", "editcombo"):
                    cb = ttk.Combobox(frame, textvariable=v, values=values,
                                      state="readonly" if widget == "combo" else "normal")
                    cb.grid(row=r[0], column=1, sticky="ew", pady=3)
                    if on_change:
                        cb.bind("<<ComboboxSelected>>", lambda _e: on_change(v.get()))
                else:
                    kw = {"show": show} if show else {}
                    ttk.Entry(frame, textvariable=v, **kw).grid(row=r[0], column=1, sticky="ew", pady=3)
                if browse:
                    ttk.Button(frame, text="Browse", command=lambda: self.browse(v, browse)).grid(
                        row=r[0], column=2, padx=(6, 0))
                r[0] += 1

            def head(text):
                ttk.Label(frame, text=text, style="Head.TLabel").grid(
                    row=r[0], column=0, columnspan=3, sticky="w", pady=(10, 4))
                r[0] += 1

            def note(text, warn=False):
                ttk.Label(frame, text=text, style="Warn.TLabel" if warn else "Muted.TLabel",
                          wraplength=600).grid(row=r[0], column=1, columnspan=2, sticky="w", pady=(0, 4))
                r[0] += 1

            def check(text, var):
                ttk.Checkbutton(frame, text=text, variable=var).grid(
                    row=r[0], column=1, columnspan=2, sticky="w", pady=2)
                r[0] += 1

            return r, add, head, note, check

        # --- TAB 1: STUDIO (1-CLICK YOUTUBE VIDEO FLOW) ---
        r1, add1, head1, note1, check1 = make_helpers(f1)
        head1("1. Quick Preset & Source")
        add1("1-Click Preset", "preset", "YouTube Video Pro", widget="combo",
             values=["YouTube Video Pro", "Podcast / Interview", "Gaming Video",
                     "Livestream / IRL", "Top 5 Countdown", "Custom"],
             on_change=self.apply_preset)
        note1("YouTube Video Pro auto-enables: instant transcript story mining, sponsor skipping, "
              "smart face tracking / 2-speaker split, Submagic captions + auto emojis, jump-cuts & studio polish.")

        ttk.Label(f1, text="YouTube links / videos\n(one per line)", style="Card.TLabel").grid(
            row=r1[0], column=0, sticky="nw", pady=4, padx=(0, 10))
        self.links = tk.Text(f1, height=4, wrap="none", bg=FIELD, fg=FG, insertbackground=FG,
                             relief="flat", font=("Segoe UI", 9), padx=6, pady=6)
        self.links.grid(row=r1[0], column=1, sticky="ew", pady=3)
        ttk.Button(f1, text="Add file", command=self.add_file).grid(row=r1[0], column=2, padx=(6, 0), sticky="n")
        r1[0] += 1
        note1("Paste any YouTube / Twitch / Kick link or local video. Optional timestamps: link | 3:05, 12:40")

        add1("What to make", "make", "Separate clips", widget="combo",
             values=["Separate clips", "Compilation - Best-of (1 in a billion style)",
                     "Compilation - Top 5 countdown (#5 to #1)"])
        add1("How many clips", "num", "5")
        add1("Clip length (sec)", "length", "35")
        add1("Save clips to", "out", str(Path.home() / "ClipForge_output"), browse="dir")

        head1("2. Viral Look & Captions")
        add1("Layout / Framing", "layout", "smart_face (track speaker / 2-person split)", widget="combo",
             values=["smart_face (track speaker / 2-person split)",
                     "auto (stack if a facecam is found, else crop)", "crop", "stack", "blur",
                     "landscape (wide - NOT for Shorts/Reels/Snap)"])
        add1("Caption style", "caption_style", "submagic (bold pop + auto emojis)", widget="combo",
             values=["submagic (bold pop + auto emojis)", "hormozi (bold active-word pop)",
                     "clean", "podcast", "classic"])
        add1("Caption language", "caption_lang", "Auto-detect", widget="combo",
             values=["Auto-detect", "English (en)", "Hindi (hi)", "Hinglish (Hindi -> Roman)", "Spanish (es)"])
        add1("Caption colour", "caption_color", "yellow", widget="combo",
             values=["yellow", "green", "red", "cyan", "pink"])

        self.captions = tk.BooleanVar(value=True)
        check1("Burn-in Captions (Whisper)", self.captions)
        self.jump_cuts = tk.BooleanVar(value=True)
        check1("Auto jump-cuts: cut dead-air pauses (>0.65s) for snappy retention", self.jump_cuts)
        self.auto_emojis = tk.BooleanVar(value=False)
        check1("Auto keyword emojis (off by default — Windows fonts render hollow B&W outlines)", self.auto_emojis)
        self.voice_polish = tk.BooleanVar(value=True)
        check1("Studio Voice Polish (denoise + presence EQ + vocal compressor)", self.voice_polish)
        self.video_polish = tk.BooleanVar(value=True)
        check1("Cinema Video Polish (crisp color + sharpening for mobile feeds)", self.video_polish)
        self.dynamic_zoom = tk.BooleanVar(value=True)
        check1("Dynamic Retention Zoom (subtle slow push-ins so frames never feel dead)", self.dynamic_zoom)
        self.hook_banner = tk.BooleanVar(value=True)
        check1("3-Second Scroll-Stopper Hook Banner (auto viral title at top of frame 1)", self.hook_banner)
        self.find_only = tk.BooleanVar(value=False)
        check1("Find moments FIRST (fast preview strips + Viral Score picker before rendering)", self.find_only)

        head1("3. Optional AI Viral Brain (Free Gemini Boost)")
        add1("Gemini API Key (optional)", "gemini_key", "", show="*")
        note1("Optional free key from aistudio.google.com — reads the instant YT transcript to pick "
              "OpusClip-grade self-contained stories, Viral Scores, 3 titles & pinned comments. Blank = 100% offline.")

        # --- TAB 2: PRO CONTROLS & COMPILATIONS ---
        r2, add2, head2, note2, check2 = make_helpers(f2)
        head2("Scan & Timing Controls")
        add2("Video type", "mode", "Auto (picks for you)", widget="combo",
             values=["Auto (picks for you)", "Short video (5-45 min, e.g. YouTube)",
                     "Long video / stream (hours - Twitch, Kick or long YouTube)"])
        add2("Timestamps (optional)", "moments", "")
        add2("Scan from (optional)", "start", "")
        add2("Scan to (optional)", "end", "")
        add2("Moments per link (multi-link)", "per_stream", "3")
        add2("Final videos for", "platform", "all", widget="combo", values=["all", "youtube", "insta", "snap"])
        add2("Download quality", "quality", "720", widget="combo", values=["480", "720", "1080", "best"])
        add2("Caption accuracy (Whisper)", "whisper_model", "base", widget="combo",
             values=["tiny", "base", "small", "medium"])
        add2("Facecam box (empty = auto)", "facecam", "")
        self.chat_peaks = tk.BooleanVar(value=False)
        check2("Use live chat spikes for exact peaks (slower; streams only)", self.chat_peaks)

        head2("Audio, Music & Voiceover")
        add2("Background music", "music", "none", browse="dir", widget="editcombo",
             values=["none", "hype", "chill", "suspense", "auto"])
        add2("Outro text (optional)", "outro", "Follow for more!")
        add2("Commentary (story narrator)", "commentary", "off", widget="editcombo", values=["off", "auto"])
        add2("Voiceover ('off', 'auto', text)", "voiceover", "off")
        add2("Voice", "voice", "en-US-ChristopherNeural", widget="combo",
             values=["en-US-ChristopherNeural", "en-US-GuyNeural", "en-US-AriaNeural",
                     "en-GB-RyanNeural", "en-IN-PrabhatNeural", "hi-IN-MadhurNeural", "es-ES-AlvaroNeural"])

        head2("Compilation & Top 5 Style")
        add2("Title header (2 lines, optional)", "header", "")
        add2("End-of-moment sound stings", "stings", "built-in (matched to the moment)", browse="dir",
             widget="editcombo", values=["built-in (matched to the moment)", "off"])
        ttk.Button(f2, text="Save sound preview (all built-in sounds)",
                   command=self.sfx_preview).grid(row=r2[0], column=1, sticky="w", pady=3)
        r2[0] += 1
        ttk.Button(f2, text="Make sound pack from a YouTube video with chapters",
                   command=self.sound_pack).grid(row=r2[0], column=1, sticky="w", pady=3)
        r2[0] += 1
        note2("Note: meme sound packs can trigger copyright claims on posted Shorts.", warn=True)
        self.ranking = tk.BooleanVar(value=True)
        check2("Ranking list on screen (5. ... 1. fills in as each moment plays)", self.ranking)
        self.narrator = tk.BooleanVar(value=False)
        check2("Compilation narrator voiceover (off by default)", self.narrator)
        add2("Narrator voice", "narrator_voice", "en-US-BrianNeural", widget="combo",
             values=["en-US-BrianNeural", "en-US-AndrewNeural", "en-US-EricNeural", "en-US-RogerNeural",
                     "en-GB-RyanNeural", "en-IN-PrabhatNeural", "hi-IN-MadhurNeural", "en-US-ChristopherNeural"])
        add2("Your narrator lines (optional)", "narration", "")
        ttk.Button(f2, text="Save voice sample", command=self.voice_sample).grid(
            row=r2[0], column=1, sticky="w", pady=3)
        r2[0] += 1

        head2("Extra Viral Edits & Safety")
        self.flash = tk.BooleanVar(value=False)
        check2("Flash-forward hook (1s teaser + << REWIND)", self.flash)
        self.replay = tk.BooleanVar(value=False)
        check2("Instant slow-mo REPLAY after peak", self.replay)
        self.memes = tk.BooleanVar(value=False)
        check2("Mid-clip meme sounds + text stickers", self.memes)
        self.motion = tk.BooleanVar(value=False)
        check2("Skip still screens (ON for gaming/streams, OFF for podcasts/talking-head YT)", self.motion)
        self.bleep = tk.BooleanVar(value=True)
        check2("Bleep swears in first 5s (protects YouTube reach)", self.bleep)
        self.censor = tk.BooleanVar(value=True)
        check2("Hide swear words in captions (F**K)", self.censor)
        self.progress_bar = tk.BooleanVar(value=False)
        check2("Burned-in bottom yellow progress bar (off by default — YouTube Shorts has its own red bar)", self.progress_bar)

    def apply_preset(self, name: str):
        if name.startswith("YouTube Video"):
            self.vars["mode"].set("Auto (picks for you)")
            self.vars["make"].set("Separate clips")
            self.vars["length"].set("35")
            self.vars["layout"].set("smart_face (track speaker / 2-person split)")
            self.vars["caption_style"].set("submagic (bold pop + auto emojis)")
            self.jump_cuts.set(True)
            self.auto_emojis.set(False)
            self.voice_polish.set(True)
            self.video_polish.set(True)
            self.dynamic_zoom.set(True)
            self.hook_banner.set(True)
            self.motion.set(False)
            self.memes.set(False)
        elif name.startswith("Podcast"):
            self.vars["mode"].set("Auto (picks for you)")
            self.vars["make"].set("Separate clips")
            self.vars["length"].set("45")
            self.vars["layout"].set("smart_face (track speaker / 2-person split)")
            self.vars["caption_style"].set("podcast")
            self.jump_cuts.set(True)
            self.auto_emojis.set(False)
            self.voice_polish.set(True)
            self.video_polish.set(True)
            self.dynamic_zoom.set(False)
            self.hook_banner.set(True)
            self.motion.set(False)
            self.memes.set(False)
        elif name.startswith("Gaming"):
            self.vars["mode"].set("Auto (picks for you)")
            self.vars["make"].set("Separate clips")
            self.vars["length"].set("25")
            self.vars["layout"].set("auto (stack if a facecam is found, else crop)")
            self.vars["caption_style"].set("hormozi (bold active-word pop)")
            self.jump_cuts.set(False)
            self.auto_emojis.set(True)
            self.voice_polish.set(False)
            self.video_polish.set(True)
            self.dynamic_zoom.set(False)
            self.hook_banner.set(False)
            self.motion.set(True)
        elif name.startswith("Livestream"):
            self.vars["mode"].set("Long video / stream (hours - Twitch, Kick or long YouTube)")
            self.vars["make"].set("Separate clips")
            self.vars["length"].set("25")
            self.vars["layout"].set("auto (stack if a facecam is found, else crop)")
            self.vars["caption_style"].set("hormozi (bold active-word pop)")
            self.jump_cuts.set(False)
            self.auto_emojis.set(False)
            self.voice_polish.set(False)
            self.video_polish.set(True)
            self.dynamic_zoom.set(False)
            self.hook_banner.set(False)
            self.motion.set(True)
        elif name.startswith("Top 5"):
            self.vars["make"].set("Compilation - Top 5 countdown (#5 to #1)")
            self.vars["num"].set("5")
            self.vars["length"].set("25")
            self.vars["layout"].set("auto (stack if a facecam is found, else crop)")
            self.vars["caption_style"].set("hormozi (bold active-word pop)")
            self.jump_cuts.set(False)
            self.auto_emojis.set(False)
            self.voice_polish.set(False)
            self.video_polish.set(True)
            self.dynamic_zoom.set(False)
            self.hook_banner.set(False)
            self.motion.set(True)
            self.narrator.set(False)

    def load_settings(self):
        try:
            if self.SETTINGS.exists():
                data = json.loads(self.SETTINGS.read_text(encoding="utf-8"))
            else:
                data = {}
                for oldname in (".clipforge_settings_v5.json", ".clipforge_settings_v4.json",
                                ".clipforge_settings_v3.json", ".clipforge_settings_v2.json"):
                    old = self.SETTINGS.with_name(oldname)
                    if old.exists():
                        data = json.loads(old.read_text(encoding="utf-8"))
                        break
                for k in ("commentary", "layout", "music", "facecam", "length", "make", "caption_style"):
                    data.pop(k, None)
            for k, v in data.items():
                if k in self.vars and k not in ("input", "moments"):
                    self.vars[k].set(v)
            for bname in ("jump_cuts", "auto_emojis", "voice_polish", "video_polish", "dynamic_zoom",
                          "hook_banner", "progress_bar", "motion"):
                if bname in data:
                    getattr(self, bname).set(bool(data[bname]))
        except Exception:
            pass

    def save_settings(self):
        try:
            payload = {k: v.get() for k, v in self.vars.items()}
            for bname in ("jump_cuts", "auto_emojis", "voice_polish", "video_polish", "dynamic_zoom",
                          "hook_banner", "progress_bar", "motion"):
                payload[bname] = getattr(self, bname).get()
            self.SETTINGS.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass

    def browse(self, var, kind):
        p = filedialog.askopenfilename() if kind == "file" else filedialog.askdirectory()
        if p:
            var.set(p)

    def open_output(self):
        out = self.vars["out"].get().strip()
        if out and Path(out).exists() and hasattr(os, "startfile"):
            os.startfile(out)
        else:
            messagebox.showinfo("ClipForge", f"Output folder doesn't exist yet:\n{out}")

    def start(self):
        v = {k: x.get().strip() for k, x in self.vars.items()}
        v["input"] = self.links.get("1.0", "end").strip()
        if not v["input"]:
            messagebox.showerror("ClipForge", "Paste a YouTube link or pick a video first")
            return
        self.save_settings()
        cmd = [v["input"], "-o", v["out"],
               "-n", v["num"], "--length", v["length"], "--layout", v["layout"].split()[0],
               "--voiceover", v["voiceover"] or "off", "--voice", v["voice"],
               "--caption-color", v["caption_color"], "--whisper-model", v["whisper_model"],
               "--caption-style", (v.get("caption_style") or "submagic").split()[0],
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
        if self.auto_emojis.get():
            cmd += ["--auto-emojis"]
        if self.voice_polish.get():
            cmd += ["--voice-polish"]
        if self.video_polish.get():
            cmd += ["--video-polish"]
        if self.dynamic_zoom.get():
            cmd += ["--dynamic-zoom"]
        if self.hook_banner.get():
            cmd += ["--hook-banner"]
        if self.progress_bar.get():
            cmd += ["--progress-bar"]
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
        self._begin_job(cmd, v["out"], "Working — scanning & creating viral clips...")

    def _begin_job(self, argv, out, status_text):
        self.btn.config(state="disabled")
        self.status_lbl.config(text=status_text)
        self.prog.start(12)
        self.log.delete("1.0", "end")
        threading.Thread(target=self.worker, args=(argv, out), daemon=True).start()

    def add_file(self):
        p = filedialog.askopenfilename()
        if p:
            cur = self.links.get("1.0", "end").strip()
            self.links.insert("end", ("\n" if cur else "") + p)

    def voice_sample(self):
        out = self.vars["out"].get().strip()
        self.last_find = False
        argv = ["--voice-sample", "-o", out, "--narrator-voice", self.vars["narrator_voice"].get()]
        self._begin_job(argv, out, "Generating voice sample...")

    def sound_pack(self):
        url = simpledialog.askstring("Sound pack", "YouTube link of a sound effects video WITH chapters:", parent=self)
        if not url:
            return
        out = self.vars["out"].get().strip()
        cands = [Path(out) / "sounds", Path(out).parent / "sounds"]
        folder = str(next((c for c in cands if c.is_dir()), cands[1]))
        self.pack_folder = folder
        self.last_find = False
        argv = ["--sound-pack", url.strip(), "--sound-dir", folder, "-o", out,
                "--whisper-model", self.vars["whisper_model"].get()]
        self._begin_job(argv, folder, "Building sound pack from YouTube chapters...")

    def sfx_preview(self):
        out = self.vars["out"].get().strip()
        self.last_find = False
        self._begin_job(["--sfx-preview", "-o", out], out, "Building SFX preview...")

    def open_picker(self, out):
        pj = Path(out) / "picks.json"
        if not pj.exists():
            return
        picks = sorted(json.loads(pj.read_text(encoding="utf-8")),
                       key=lambda p: -(p.get("viral_score") or p.get("score", 0)))
        win = tk.Toplevel(self)
        win.title("ClipForge Studio — Pick Viral Moments")
        win.geometry("960x580+40+30")
        win.configure(bg=BG)
        win.transient(self)
        win.lift()
        win.focus_force()
        ttk.Label(win, text="Tick the moments to render. Use Nudge(s) (e.g. -5 or +5) to shift timing. "
                  "Click View to inspect the frame strip.", wraplength=880).pack(anchor="w", padx=12, pady=8)
        box = ttk.Frame(win, style="Card.TFrame", padding=10)
        box.pack(fill="both", expand=True, padx=12)
        rows = []
        for col, txt in enumerate(("Keep", "Order", "Nudge(s)", "Label (2-4 words)", "Viral Score & Moment")):
            ttk.Label(box, text=txt, style="Head.TLabel").grid(row=0, column=col, sticky="w", padx=4, pady=(0, 6))
        for i, p in enumerate(picks, 1):
            keep = tk.BooleanVar(value=i <= 5)
            order = tk.StringVar(value=str(i) if i <= 5 else "")
            nudge = tk.StringVar(value="0")
            label = tk.StringVar(value="")
            ttk.Checkbutton(box, variable=keep).grid(row=i, column=0, padx=4)
            ttk.Entry(box, textvariable=order, width=4).grid(row=i, column=1, padx=4)
            ttk.Entry(box, textvariable=nudge, width=5).grid(row=i, column=2, padx=4)
            ttk.Entry(box, textvariable=label, width=20).grid(row=i, column=3, padx=4, sticky="w")
            vs_txt = f"🔥 {p['viral_score']}/100  " if p.get("viral_score") else ""
            ttk.Label(box, text=f"{vs_txt}{p['who']}  {p['time']}   {p.get('quote', '')[:45]}",
                      style="Card.TLabel").grid(row=i, column=4, sticky="w", padx=4)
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
            self.vars["num"].set(str(len(chosen)))
            win.destroy()
            self.start()

        ttk.Button(win, text="🚀  Render Selected Viral Clips", style="Accent.TButton",
                   command=make).pack(fill="x", padx=12, pady=10)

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
                    if "[clipforge]" in part:
                        self.status_lbl.config(text=part.replace("[clipforge]", "").strip()[:95])
        self.after(150, self.poll)

    def append(self, s):
        self.log.insert("end", s)
        self.log.see("end")

    def done(self, code, out):
        self.prog.stop()
        self.btn.config(state="normal")
        if code == 0 and getattr(self, "pack_folder", None):
            self.vars["stings"].set(self.pack_folder)
            self.status_lbl.config(text=f"Sound pack saved to {self.pack_folder}")
            messagebox.showinfo("ClipForge", f"Sound pack saved in:\n{self.pack_folder}\n\nIt is now selected for "
                                "'End-of-moment sound stings'.")
            self.pack_folder = None
            return
        if code == 0 and getattr(self, "last_find", False):
            self.status_lbl.config(text="Moments found — choose your favorites in the picker!")
            self.open_picker(out)
            return
        if code == 0:
            self.status_lbl.config(text=f"Done! Clips saved in {out}")
            if messagebox.askyesno("ClipForge Studio", f"Done! Viral clips saved in:\n{out}\n\nOpen the folder?"):
                try:
                    os.startfile(out)
                except Exception:
                    pass
        else:
            self.status_lbl.config(text="Finished with an error — check the log below.")
            messagebox.showerror("ClipForge", "Something went wrong - see the log.")


def _run_cli(argv: list[str]) -> None:
    """Headless CLI mode for ClipForge.exe (supports --log-file since --windowed exe has no console)."""
    args = list(argv)
    log_path = None
    if "--log-file" in args:
        idx = args.index("--log-file")
        if idx + 1 < len(args):
            log_path = args[idx + 1]
            del args[idx:idx + 2]
    if log_path:
        lp = Path(log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, "w", encoding="utf-8", buffering=1) as fh:
            with contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
                clipforge.main(args)
    else:
        clipforge.main(args)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _run_cli(sys.argv[1:])
    else:
        App().mainloop()
