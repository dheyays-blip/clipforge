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
        self.title("ClipForge - auto clipper")
        sh = self.winfo_screenheight()
        self.geometry(f"880x{min(980, sh - 120)}+40+10")
        self.q = queue.Queue()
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

        def add(label, key, default="", browse=None, widget="entry", values=None):
            nonlocal row
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w", pady=3)
            v = tk.StringVar(value=default)
            self.vars[key] = v
            if widget in ("combo", "editcombo"):
                ttk.Combobox(f, textvariable=v, values=values,
                             state="readonly" if widget == "combo" else "normal").grid(
                    row=row, column=1, sticky="ew")
            else:
                ttk.Entry(f, textvariable=v).grid(row=row, column=1, sticky="ew")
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
        add("Video type", "mode", "Auto (picks for you)", widget="combo",
            values=["Auto (picks for you)", "Short video (5-45 min, e.g. YouTube)",
                    "Long video / stream (hours - Twitch, Kick or long YouTube)"])
        ttk.Label(f, foreground="#666", text="YouTube links use the 'Most replayed' graph automatically (the parts "
                  "viewers rewatched most). Otherwise: short = downloads the whole video and scans it. "
                  "Twitch = Smart scan: listens to the audio of the whole stream first (~70 MB/hour), then downloads "
                  "video only around the best moments. With timestamps, only those moments are downloaded.",
                  wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("Stream link or video file", "input", browse="file")
        add("Timestamps (e.g. 3:00:35, 1:22:10)", "moments", "")
        ttk.Label(f, foreground="#666", text="Tip: a Twitch link with ?t=3h0m35s works alone. One clip per "
                  "timestamp, only ~2 min downloaded each. Leave empty to scan the whole video / range below.",
                  wraplength=560).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        add("…or scan from (optional)", "start", "")
        add("…to (optional)", "end", "")
        add("How many clips (if no timestamps)", "num", "5")
        self.find_only = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Only FIND moments first (fast): saves a preview picture per moment + moments.txt. "
                        "Then put the timestamps you like in 'Timestamps' and run again to make just those clips",
                        variable=self.find_only).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1

        header("2. Output")
        add("Save clips to (needs free space)", "out", str(Path.home() / "ClipForge_output"), browse="dir")
        add("Final videos for", "platform", "all", widget="combo", values=["all", "youtube", "insta", "snap"])
        add("Download quality", "quality", "720", widget="combo", values=["480", "720", "1080", "best"])

        header("3. Style")
        add("Clip length (sec)", "length", "20")
        add("Layout", "layout", "auto (stack if a facecam is found, else crop)", widget="combo",
            values=["auto (stack if a facecam is found, else crop)", "crop", "stack", "blur",
                    "landscape (wide - NOT for Shorts/Reels/Snap)"])
        add("Facecam box (empty = auto-detect)", "facecam", "")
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
        header("4. Viral edits")
        self.flash = tk.BooleanVar(value=True)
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

    SETTINGS = Path.home() / ".clipforge_settings_v4.json"

    def load_settings(self):
        try:
            import json
            if self.SETTINGS.exists():
                data = json.loads(self.SETTINGS.read_text(encoding="utf-8"))
            else:   # carry over older settings (output folder etc.) but use the new cleaner defaults
                data = {}
                for oldname in (".clipforge_settings_v3.json", ".clipforge_settings_v2.json"):
                    old = self.SETTINGS.with_name(oldname)
                    if old.exists():
                        data = json.loads(old.read_text(encoding="utf-8"))
                        break
                for k in ("commentary", "layout", "music", "facecam"):
                    data.pop(k, None)
            for k, v in data.items():
                if k in self.vars and k not in ("input", "moments"):
                    self.vars[k].set(v)
        except Exception:
            pass

    def save_settings(self):
        try:
            import json
            self.SETTINGS.write_text(json.dumps({k: v.get() for k, v in self.vars.items()}), encoding="utf-8")
        except Exception:
            pass

    def browse(self, var, kind):
        p = filedialog.askopenfilename() if kind == "file" else filedialog.askdirectory()
        if p:
            var.set(p)

    def start(self):
        v = {k: x.get().strip() for k, x in self.vars.items()}
        if not v["input"]:
            messagebox.showerror("ClipForge", "Paste a stream link or pick a video first")
            return
        self.save_settings()
        cmd = [v["input"], "-o", v["out"],
               "-n", v["num"], "--length", v["length"], "--layout", v["layout"].split()[0],
               "--voiceover", v["voiceover"] or "off", "--voice", v["voice"],
               "--caption-color", v["caption_color"], "--whisper-model", v["whisper_model"],
               "--platform", v["platform"]]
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
        if not self.flash.get():
            cmd += ["--no-flash"]
        if self.replay.get():
            cmd += ["--replay"]
        if self.memes.get():
            cmd += ["--memes"]
        if self.find_only.get():
            cmd += ["--find-only"]
        if not self.bleep.get():
            cmd += ["--no-bleep"]
        if not self.motion.get():
            cmd += ["--no-motion-check"]
        if not self.captions.get():
            cmd += ["--no-captions"]
        self.btn.config(state="disabled")
        self.log.delete("1.0", "end")
        threading.Thread(target=self.worker, args=(cmd, v["out"]), daemon=True).start()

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
        if code == 0:
            if messagebox.askyesno("ClipForge", f"Done! Clips saved in:\n{out}\n\nOpen the folder?"):
                try:
                    import os
                    os.startfile(out)  # Windows
                except Exception:
                    pass
        else:
            messagebox.showerror("ClipForge", "Something went wrong - see the log.")


if __name__ == "__main__":
    App().mainloop()
