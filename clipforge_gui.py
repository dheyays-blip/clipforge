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
        self.geometry("780x720")
        self.q = queue.Queue()
        self.after(100, self.poll)
        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)
        self.vars = {}
        row = 0

        def add(label, key, default="", browse=None, widget="entry", values=None):
            nonlocal row
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w", pady=3)
            v = tk.StringVar(value=default)
            self.vars[key] = v
            if widget == "combo":
                ttk.Combobox(f, textvariable=v, values=values, state="readonly").grid(
                    row=row, column=1, sticky="ew")
            else:
                ttk.Entry(f, textvariable=v).grid(row=row, column=1, sticky="ew")
            if browse:
                ttk.Button(f, text="Browse", command=lambda: self.browse(v, browse)).grid(
                    row=row, column=2, padx=4)
            row += 1

        add("Video file or URL", "input", browse="file")
        add("Output folder (needs free space!)", "out", str(Path.home() / "ClipForge_output"), browse="dir")
        add("Start time (optional, e.g. 1:00:00)", "start", "")
        add("End time (optional, e.g. 2:00:00)", "end", "")
        add("Download quality", "quality", "720", widget="combo", values=["480", "720", "1080", "best"])
        add("Number of clips", "num", "5")
        add("Clip length (sec)", "length", "35")
        add("Layout", "layout", "blur", widget="combo", values=["blur", "crop", "stack", "landscape"])
        add("Facecam box (stack only) x:y:w:h", "facecam", "0.75:0:0.25:0.3")
        add("Voiceover ('auto', 'off' or text)", "voiceover", "auto")
        add("Voice", "voice", "en-US-GuyNeural", widget="combo",
            values=["en-US-GuyNeural", "en-US-AriaNeural", "en-US-ChristopherNeural",
                    "en-GB-RyanNeural", "en-IN-PrabhatNeural", "hi-IN-MadhurNeural", "es-ES-AlvaroNeural"])
        add("Outro text (optional)", "outro", "Follow for more!")
        add("Background music (file/folder)", "music", "", browse="dir")
        add("Caption colour", "caption_color", "yellow", widget="combo",
            values=["yellow", "green", "red", "cyan", "pink"])
        add("Whisper model", "whisper_model", "base", widget="combo",
            values=["tiny", "base", "small", "medium", "large-v3"])
        add("Final videos for", "platform", "all", widget="combo", values=["all", "youtube", "insta", "snap"])
        self.captions = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Captions (Whisper)", variable=self.captions).grid(row=row, column=1, sticky="w")
        row += 1
        self.btn = ttk.Button(f, text="Make clips", command=self.start)
        self.btn.grid(row=row, column=0, columnspan=3, pady=8, sticky="ew")
        row += 1
        self.log = tk.Text(f, height=14, bg="#111", fg="#ddd")
        self.log.grid(row=row, column=0, columnspan=3, sticky="nsew")
        f.rowconfigure(row, weight=1)

    def browse(self, var, kind):
        p = filedialog.askopenfilename() if kind == "file" else filedialog.askdirectory()
        if p:
            var.set(p)

    def start(self):
        v = {k: x.get().strip() for k, x in self.vars.items()}
        if not v["input"]:
            messagebox.showerror("ClipForge", "Pick a video first")
            return
        cmd = [v["input"], "-o", v["out"],
               "-n", v["num"], "--length", v["length"], "--layout", v["layout"],
               "--voiceover", v["voiceover"] or "off", "--voice", v["voice"],
               "--caption-color", v["caption_color"], "--whisper-model", v["whisper_model"],
               "--platform", v["platform"]]
        if v["start"]:
            cmd += ["--start", v["start"]]
        if v["end"]:
            cmd += ["--end", v["end"]]
        cmd += ["--quality", v["quality"]]
        if v["layout"] == "stack":
            cmd += ["--facecam", v["facecam"]]
        if v["outro"]:
            cmd += ["--outro", v["outro"]]
        if v["music"]:
            cmd += ["--music", v["music"]]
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
            messagebox.showinfo("ClipForge", f"Done! Clips saved in:\n{out}")
        else:
            messagebox.showerror("ClipForge", "Something went wrong - see the log.")


if __name__ == "__main__":
    App().mainloop()
