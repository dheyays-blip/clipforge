"""Built-in royalty-free background beats, synthesised from scratch (no samples, no copyright).

Styles: hype (trap, 140 bpm), chill (lo-fi, 85 bpm), suspense (dark pulse, 100 bpm).
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SR = 44100
STYLES = ("hype", "chill", "suspense")

# A-minor loop: Am - F - C - G  (root in bass octave + chord tones)
PROGRESSIONS = [
    [(55.00, [220.00, 261.63, 329.63]), (43.65, [174.61, 220.00, 261.63]),
     (65.41, [261.63, 329.63, 392.00]), (49.00, [196.00, 246.94, 293.66])],
    # Am - Dm - F - E  (more tension)
    [(55.00, [220.00, 261.63, 329.63]), (73.42, [293.66, 349.23, 440.00]),
     (43.65, [174.61, 220.00, 261.63]), (41.20, [164.81, 207.65, 246.94])],
    # Am - G - F - G
    [(55.00, [220.00, 261.63, 329.63]), (49.00, [196.00, 246.94, 293.66]),
     (43.65, [174.61, 220.00, 261.63]), (49.00, [196.00, 246.94, 293.66])],
]


def _t(sec: float) -> np.ndarray:
    return np.arange(int(sec * SR)) / SR


def _decay(sec: float, tau: float) -> np.ndarray:
    return np.exp(-_t(sec) / tau)


def kick(gain=1.0):
    t = _t(0.45)
    f = 45 + 110 * np.exp(-t / 0.035)
    return gain * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.16)


def snare(rng, gain=0.6):
    n = rng.standard_normal(int(0.22 * SR))
    n = np.diff(n, prepend=0) * 0.5
    tone = np.sin(2 * np.pi * 190 * _t(0.22)) * 0.5
    return gain * (n + tone) * _decay(0.22, 0.06)


def clap(rng, gain=0.5):
    out = np.zeros(int(0.25 * SR))
    for off in (0.0, 0.011, 0.022):
        b = np.diff(rng.standard_normal(int(0.2 * SR)), prepend=0) * _decay(0.2, 0.05)
        i = int(off * SR)
        out[i:i + len(b)] += b[:len(out) - i]
    return gain * out * 0.5


def hat(rng, gain=0.18, length=0.05):
    n = np.diff(np.diff(rng.standard_normal(int(length * SR)), prepend=0), prepend=0)
    return gain * n * 0.3 * _decay(length, length / 4)


def bass808(freq, dur, gain=0.8):
    t = _t(dur)
    f = freq * (1 + 0.5 * np.exp(-t / 0.02))
    s = np.sin(2 * np.pi * np.cumsum(f) / SR)
    env = np.minimum(1, t / 0.005) * np.exp(-t / max(0.25, dur * 0.6))
    return gain * np.tanh(2.0 * s) * env


def pad(freqs, dur, gain=0.12, harmonics=4):
    t = _t(dur)
    s = np.zeros_like(t)
    for f in freqs:
        for h in range(1, harmonics + 1):
            detune = 1 + 0.002 * np.sin(2 * np.pi * 0.3 * t + h)
            s += np.sin(2 * np.pi * f * h * detune * t) / (h * h)
    att, rel = min(0.4, dur / 3), min(0.6, dur / 3)
    env = np.minimum(1, t / att) * np.minimum(1, (dur - t) / rel)
    return gain * s / len(freqs) * env


def epiano(freqs, dur, gain=0.16):
    t = _t(dur)
    s = sum(np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) for f in freqs) / len(freqs)
    trem = 1 + 0.15 * np.sin(2 * np.pi * 4.5 * t)
    return gain * s * trem * np.exp(-t / 1.2) * np.minimum(1, t / 0.01)


def _place(buf, sig, at, pan=0.0):
    i = int(at * SR)
    if i >= buf.shape[1]:
        return
    sig = sig[:buf.shape[1] - i]
    buf[0, i:i + len(sig)] += sig * (1 - max(0.0, pan))
    buf[1, i:i + len(sig)] += sig * (1 + min(0.0, pan))


def make_beat(style: str, seconds: float, out: Path, seed: int = 0) -> Path:
    style = style if style in STYLES else "hype"
    rng = np.random.default_rng(seed)
    prog = PROGRESSIONS[seed % len(PROGRESSIONS)]
    bpm = {"hype": 140, "chill": 85, "suspense": 100}[style]
    beat = 60 / bpm
    bar = 4 * beat
    bars = int(np.ceil(seconds / bar)) + 1
    buf = np.zeros((2, int((bars * bar + 2) * SR)))

    for b in range(bars):
        t0 = b * bar
        root, chord = prog[b % 4]
        if style == "hype":
            for k in (0, 1.5, 2.75) if b % 2 == 0 else (0, 1.5, 2.5, 3.25):
                _place(buf, kick(0.9), t0 + k * beat)
                _place(buf, bass808(root, beat * 1.2, 0.42), t0 + k * beat)
            _place(buf, clap(rng, 0.55), t0 + 2 * beat)
            _place(buf, snare(rng, 0.35), t0 + 2 * beat)
            step = 0.5
            for h in np.arange(0, 4, step):
                if b % 2 == 1 and h >= 3:  # hi-hat roll
                    for r in np.arange(0, step, step / 4):
                        _place(buf, hat(rng, 0.12), t0 + (h + r) * beat, pan=0.3)
                else:
                    _place(buf, hat(rng, 0.16 if h % 1 == 0 else 0.11), t0 + h * beat, pan=0.3)
            _place(buf, pad(chord, bar, 0.32), t0)
            _place(buf, epiano([chord[0] * 2, chord[2] * 2], beat * 0.9, 0.10), t0 + 1.5 * beat, pan=-0.2)
        elif style == "chill":
            for k in (0, 2.5):
                _place(buf, kick(0.6), t0 + k * beat)
            for k in (1, 3):
                _place(buf, snare(rng, 0.25), t0 + k * beat)
            for h in np.arange(0, 4, 0.5):
                swing = 0.08 * beat if h % 1 else 0
                _place(buf, hat(rng, 0.08, 0.04), t0 + h * beat + swing, pan=-0.25)
            _place(buf, epiano(chord, bar * 0.95, 0.42), t0)
            _place(buf, epiano([chord[-1] * 2], beat * 1.5, 0.14), t0 + 2.5 * beat, pan=0.3)
            _place(buf, bass808(root * 2, beat * 1.8, 0.25), t0)
            _place(buf, bass808(root * 2, beat * 1.2, 0.18), t0 + 2.5 * beat)
        else:  # suspense
            _place(buf, pad([root * 2, root * 3, root * 4], bar, 0.20, harmonics=3), t0)
            _place(buf, pad([chord[0], chord[1]], bar, 0.22, harmonics=2), t0)
            for e in np.arange(0, 4, 0.5):
                _place(buf, bass808(root * 2, beat * 0.4, 0.28), t0 + e * beat)
            for k in (0, 2):
                _place(buf, kick(0.5), t0 + k * beat)
            for q in np.arange(0, 4, 1):
                _place(buf, hat(rng, 0.1, 0.03), t0 + q * beat + 0.5 * beat, pan=0.4)
            if b % 4 == 3:  # rising swell into the next phrase
                n = rng.standard_normal(int(bar * SR)) * np.linspace(0, 0.03, int(bar * SR))
                _place(buf, np.diff(n, prepend=0), t0)

    if style == "chill":  # vinyl crackle
        crackle = np.zeros(buf.shape[1])
        idx = rng.integers(0, len(crackle), size=int(seconds * 12))
        crackle[idx] = rng.uniform(-0.15, 0.15, size=len(idx))
        buf += crackle * 0.35 + rng.standard_normal(buf.shape) * 0.0006

    buf = buf[:, :int(seconds * SR)]
    buf = np.tanh(buf * 1.2)
    buf /= max(1e-6, np.abs(buf).max()) / 0.89
    fade = int(0.02 * SR)
    buf[:, :fade] *= np.linspace(0, 1, fade)
    buf[:, -fade:] *= np.linspace(1, 0, fade)

    out = Path(out).with_suffix(".wav")
    pcm = (buf.T * 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return out


if __name__ == "__main__":
    import sys
    for s in STYLES:
        print(make_beat(s, float(sys.argv[1]) if len(sys.argv) > 1 else 20, Path(f"beat_{s}"), seed=1))


def make_sfx(duration: float, hit_at: float, out: Path, riser_len: float = 1.8) -> Path:
    """Suspense sound effects: a rising whoosh that ends exactly at `hit_at`, then a deep boom."""
    n = int(duration * SR) + SR
    buf = np.zeros((2, n))
    rng = np.random.default_rng(7)
    rl = min(riser_len, max(0.5, hit_at - 0.1))
    m = int(rl * SR)
    noise = rng.standard_normal(m)
    # time-varying one-pole low-pass: dull -> bright
    alpha = np.linspace(0.02, 0.6, m)
    y = np.empty(m)
    acc = 0.0
    for i in range(m):
        acc += alpha[i] * (noise[i] - acc)
        y[i] = acc
    t = np.arange(m) / SR
    sweep = np.sin(2 * np.pi * np.cumsum(np.linspace(180, 1100, m)) / SR) * 0.25
    riser = (y * 1.6 + sweep) * np.linspace(0.0, 1.0, m) ** 2.2
    _place(buf, riser * 0.7, hit_at - rl)
    # boom
    bt = _t(1.6)
    f = 42 + 70 * np.exp(-bt / 0.06)
    boom = np.tanh(2.5 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.exp(-bt / 0.45)
    crack = np.diff(rng.standard_normal(len(bt)), prepend=0) * np.exp(-bt / 0.03) * 0.6
    _place(buf, (boom + crack) * 0.9, hit_at)
    buf = buf[:, :int(duration * SR)]
    buf /= max(1e-6, np.abs(buf).max()) / 0.85
    out = Path(out).with_suffix(".wav")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((buf.T * 32767).astype("<i2").tobytes())
    return out


# ----------------------------------------------------------------------------- meme sounds
def _saw(freq, dur, harmonics=10):
    t = _t(dur)
    f = np.broadcast_to(np.asarray(freq, dtype=float), t.shape) if np.ndim(freq) else np.full_like(t, freq)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return sum(np.sin(h * ph) / h for h in range(1, harmonics + 1))


def vine_boom():
    t = _t(1.4)
    f = 48 + 90 * np.exp(-t / 0.05)
    s = np.tanh(3 * np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.exp(-t / 0.5)
    # cheap "room" tail
    out = s.copy()
    for d, g in ((0.045, 0.5), (0.09, 0.3), (0.15, 0.18)):
        k = int(d * SR)
        out[k:] += s[:-k] * g
    return out * 0.9


def sad_trombone():
    notes = [(293.66, 0.32), (277.18, 0.32), (261.63, 0.32), (246.94, 1.0)]
    parts = []
    for i, (f, d) in enumerate(notes):
        t = _t(d)
        vib = 1 + (0.025 * np.sin(2 * np.pi * 6 * t) * np.minimum(1, t / 0.3) if i == 3 else 0)
        s = _saw(f * vib, d, 8) * np.minimum(1, t / 0.03) * np.minimum(1, (d - t) / 0.08)
        parts.append(s)
    return np.concatenate(parts) * 0.35


def air_horn():
    parts = []
    for d in (0.16, 0.16, 0.7):
        t = _t(d)
        s = (_saw(466.16 * (1 + 0.004 * np.sin(2 * np.pi * 7 * t)), d, 12)
             + _saw(587.33, d, 12) * 0.8 + _saw(698.46, d, 12) * 0.6)
        s = np.tanh(1.8 * s) * np.minimum(1, t / 0.01) * np.minimum(1, (d - t) / 0.03)
        parts += [s, np.zeros(int(0.05 * SR))]
    return np.concatenate(parts) * 0.4


MEME_SOUNDS = {"boom": vine_boom, "trombone": sad_trombone, "horn": air_horn}


def make_meme_track(duration: float, events: list, out: Path) -> Path:
    """events: [(time_seconds, 'boom'|'trombone'|'horn'), ...]"""
    buf = np.zeros((2, int((duration + 3) * SR)))
    for t, kind in events:
        if kind in MEME_SOUNDS:
            _place(buf, MEME_SOUNDS[kind](), t)
    buf = buf[:, :int(duration * SR)]
    peak = np.abs(buf).max()
    if peak > 0:
        buf /= peak / 0.85
    out = Path(out).with_suffix(".wav")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((buf.T * 32767).astype("<i2").tobytes())
    return out


def make_beep_track(duration: float, intervals: list, out: Path) -> Path:
    """Classic TV bleep (1 kHz tone) over each (start, end) interval."""
    buf = np.zeros((2, int((duration + 1) * SR)))
    for a, b in intervals:
        d = max(0.12, b - a)
        t = _t(d)
        tone = 0.35 * np.sin(2 * np.pi * 1000 * t) * np.minimum(1, t / 0.005) * np.minimum(1, (d - t) / 0.005)
        _place(buf, tone, max(0.0, a))
    buf = buf[:, :int(duration * SR)]
    out = Path(out).with_suffix(".wav")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((buf.T * 32767).astype("<i2").tobytes())
    return out


def record_scratch():
    t = _t(0.55)
    rng = np.random.default_rng(3)
    n = rng.standard_normal(len(t))
    sweep = np.sin(2 * np.pi * np.cumsum(900 * (1 - t / 0.55) ** 2 + 120) / SR)
    env = np.exp(-t / 0.25)
    y = np.empty_like(n)
    acc = 0.0
    alpha = np.linspace(0.6, 0.05, len(n))
    for i in range(len(n)):
        acc += alpha[i] * (n[i] - acc)
        y[i] = acc
    return (y * 1.2 + 0.5 * sweep) * env * 0.6


def dramatic_dun():
    parts = []
    for f, d in ((146.83, 0.28), (138.59, 0.28), (110.0, 1.1)):   # dun dun DUNNN
        t = _t(d)
        s = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 7))
        s += 0.5 * np.sin(2 * np.pi * f / 2 * t)
        env = np.minimum(1, t / 0.01) * np.exp(-t / (0.9 if d > 0.5 else 0.25))
        parts += [np.tanh(1.5 * s) * env, np.zeros(int(0.06 * SR))]
    return np.concatenate(parts) * 0.45


def cartoon_boing():
    t = _t(0.8)
    f = 220 + 160 * np.sin(2 * np.pi * 9 * t) * np.exp(-t / 0.35) + 120 * np.exp(-t / 0.1)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.35) * 0.6


STINGS = {"boom": vine_boom, "scratch": record_scratch, "dun": dramatic_dun, "horn": air_horn,
          "trombone": sad_trombone, "boing": cartoon_boing}


def make_sting(kind: str, out: Path) -> Path:
    s = STINGS.get(kind, vine_boom)()
    buf = np.vstack([s, s])
    buf /= max(1e-6, np.abs(buf).max()) / 0.9
    out = Path(out).with_suffix(".wav")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((buf.T * 32767).astype("<i2").tobytes())
    return out


def crickets():
    parts = []
    for _ in range(3):
        t = _t(0.09)
        chirp = np.sin(2 * np.pi * 4300 * t) * np.sin(np.pi * t / 0.09) * (0.5 + 0.5 * np.sin(2 * np.pi * 60 * t))
        parts += [chirp, np.zeros(int(0.05 * SR)), chirp, np.zeros(int(0.35 * SR))]
    return np.concatenate(parts) * 0.5


def chime():
    t = _t(1.4)
    s = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, d in ((1046.5, 0.9), (1318.5, 0.7), (1568.0, 0.6)))
    return s / 3 * np.minimum(1, t / 0.005) * 0.8


def whoosh():
    t = _t(0.35)
    rng = np.random.default_rng(5)
    n = rng.standard_normal(len(t))
    alpha = np.sin(np.pi * t / 0.35) * 0.5 + 0.02
    y = np.empty_like(n)
    acc = 0.0
    for i in range(len(n)):
        acc += alpha[i] * (n[i] - acc)
        y[i] = acc
    return y * np.sin(np.pi * t / 0.35) * 0.9


STINGS.update({"crickets": crickets, "chime": chime, "whoosh": whoosh})


# ----------------------------------------------------------------------------- pro SFX (layered + real reverb)
def reverb(x: np.ndarray, seconds: float = 1.6, wet: float = 0.35, damp: float = 6000.0, seed: int = 11):
    """Convolution reverb with a synthetic room impulse (decaying, darkening noise), stereo output."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = []
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-t / (seconds / 6.0))
        # darken the tail: one-pole low-pass whose cutoff falls over time
        y = np.empty(n)
        acc = 0.0
        a = np.exp(-2 * np.pi * np.linspace(damp, 900, n) / SR)
        for i in range(n):
            acc = a[i] * acc + (1 - a[i]) * ir[i]
            y[i] = acc
        y[: int(0.012 * SR)] *= np.linspace(0, 1, int(0.012 * SR))   # pre-delay feel
        y /= np.sqrt((y ** 2).sum()) + 1e-9
        size = len(x) + n
        wet_sig = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(y, size), size)[:size]
        dry = np.concatenate([x, np.zeros(n)])
        out.append(dry * (1 - wet) + wet_sig * wet * 3.0)
    o = np.vstack(out)
    keep = len(x) + int(min(0.9, seconds * 0.45) * SR)          # short tail: the hit lands, then fades out
    o = o[:, :keep]
    fade = min(int(0.35 * SR), keep // 3)
    o[:, -fade:] *= np.linspace(1, 0, fade) ** 2
    return o / (np.abs(o).max() + 1e-9) * 0.95


def _norm(x):
    return x / (np.abs(x).max() + 1e-9) * 0.95


def pro_vine_boom():
    t = _t(1.6)
    sub = np.sin(2 * np.pi * np.cumsum(40 + 110 * np.exp(-t / 0.045)) / SR) * np.exp(-t / 0.7)
    body = np.tanh(4 * np.sin(2 * np.pi * np.cumsum(80 + 160 * np.exp(-t / 0.02)) / SR)) * np.exp(-t / 0.18)
    click = np.random.default_rng(1).standard_normal(len(t)) * np.exp(-t / 0.004) * 0.6
    return reverb(_norm(np.tanh(1.6 * (sub + 0.5 * body + click))), 1.4, 0.3)


def pro_skull_hit():   # slowed + reverbed impact for 💀 moments
    t = _t(2.2)
    sub = np.sin(2 * np.pi * np.cumsum(32 + 70 * np.exp(-t / 0.08)) / SR) * np.exp(-t / 1.1)
    metal = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, d in ((523, 0.5), (787, 0.35), (1243, 0.25)))
    return reverb(_norm(np.tanh(2 * sub) + 0.18 * metal), 3.0, 0.55, damp=4000)


def pro_air_horn():
    parts = []
    for d in (0.15, 0.15, 0.75):
        t = _t(d)
        vib = 1 + 0.006 * np.sin(2 * np.pi * 6.5 * t)
        s = sum(_saw(f * vib * (1 + det), d, 16) * g
                for f, g in ((466.16, 1.0), (587.33, 0.8), (698.46, 0.7)) for det in (-0.004, 0.0, 0.004))
        s = np.tanh(2.2 * s) * np.minimum(1, t / 0.008) * np.minimum(1, (d - t) / 0.02)
        parts += [s, np.zeros(int(0.045 * SR))]
    return reverb(_norm(np.concatenate(parts)), 1.2, 0.25)


def pro_record_scratch():
    return reverb(_norm(record_scratch()), 0.6, 0.15)


def pro_sad_trombone():
    return reverb(_norm(sad_trombone()), 1.4, 0.3)


def pro_boing():
    return reverb(_norm(cartoon_boing()), 0.8, 0.2)


def pro_crickets():
    return reverb(_norm(crickets()), 1.8, 0.4, damp=3000)


def pro_riser(dur: float = 2.0):
    """'oh no' style riser: noise + rising tone swelling into the drop."""
    t = _t(dur)
    rng = np.random.default_rng(9)
    noise = rng.standard_normal(len(t))
    y, acc = np.empty_like(noise), 0.0
    a = np.linspace(0.02, 0.5, len(t))
    for i in range(len(t)):
        acc += a[i] * (noise[i] - acc)
        y[i] = acc
    tone = sum(np.sin(2 * np.pi * np.cumsum(np.linspace(f, f * 3.2, len(t))) / SR) for f in (110, 165, 220))
    return reverb(_norm((y * 1.2 + 0.35 * tone) * (t / dur) ** 2.4), 1.0, 0.3)


def pro_ding():
    t = _t(0.9)
    s = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, d in ((1567.98, 0.5), (2093.0, 0.35), (3135.96, 0.2)))
    return reverb(_norm(s * np.minimum(1, t / 0.002)), 0.9, 0.25)


def pro_pop():
    t = _t(0.12)
    s = np.sin(2 * np.pi * np.cumsum(900 * np.exp(-t / 0.02) + 300) / SR) * np.exp(-t / 0.03)
    return reverb(_norm(s), 0.4, 0.15)


def pro_small_boom():
    t = _t(0.7)
    s = np.tanh(3 * np.sin(2 * np.pi * np.cumsum(50 + 100 * np.exp(-t / 0.03)) / SR)) * np.exp(-t / 0.25)
    return reverb(_norm(s), 0.8, 0.2)


def pro_bass_hit():
    t = _t(0.5)
    return reverb(_norm(np.tanh(3 * np.sin(2 * np.pi * np.cumsum(45 + 60 * np.exp(-t / 0.02)) / SR))
                        * np.exp(-t / 0.18)), 0.5, 0.12)


def pro_whoosh():
    return reverb(_norm(whoosh()), 0.7, 0.3)


def pro_cash():   # 'ka-ching' for deal moments
    t = _t(0.9)
    clank = np.random.default_rng(4).standard_normal(int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / SR / 0.01)
    bell = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / 0.35) for f in (2637, 3136, 3951))
    s = np.zeros(len(t))
    s[:len(clank)] += clank * 0.6
    s[int(0.08 * SR):] += bell[: len(t) - int(0.08 * SR)] * 0.5
    return reverb(_norm(s), 0.8, 0.25)


PRO = {"boom": pro_vine_boom, "skull": pro_skull_hit, "horn": pro_air_horn, "scratch": pro_record_scratch,
       "trombone": pro_sad_trombone, "boing": pro_boing, "crickets": pro_crickets, "riser": pro_riser,
       "ding": pro_ding, "pop": pro_pop, "smallboom": pro_small_boom, "basshit": pro_bass_hit,
       "whoosh": pro_whoosh, "cash": pro_cash, "dun": lambda: reverb(_norm(dramatic_dun()), 2.0, 0.35),
       "chime": lambda: reverb(_norm(chime()), 1.5, 0.35)}


def level(stereo: np.ndarray, target_db: float = -10.0) -> np.ndarray:
    """Loudness of the audible part to ~target dB RMS (stream is ~-16 dB, so stings sit ~5 dB above it),
    soft-limited below full scale, with tiny fades so nothing clicks."""
    mono = stereo.mean(axis=0) if stereo.ndim == 2 else stereo
    env = np.abs(mono)
    active = mono[env > env.max() * 0.03] if env.max() > 0 else mono
    rms = float(np.sqrt(np.mean(active ** 2))) + 1e-9
    y = stereo * (10 ** (target_db / 20) / rms)
    y = 0.89 * np.tanh(y / 0.89)                           # soft limit: peaks can never pass -1 dBFS
    n = y.shape[-1]
    fi, fo = min(int(0.006 * SR), n // 4), min(int(0.12 * SR), n // 3)
    y[..., :fi] *= np.linspace(0, 1, fi)
    y[..., n - fo:] *= np.linspace(1, 0, fo)
    return y


def write_wav(stereo: np.ndarray, out: Path) -> Path:
    if stereo.ndim == 1:
        stereo = np.vstack([stereo, stereo])
    out = Path(out).with_suffix(".wav")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(stereo, -1, 1).T * 32767).astype("<i2").tobytes())
    return out


def make_sting(kind: str, out: Path) -> Path:   # (replaces the earlier thin version)
    gen = PRO.get(kind) or STINGS.get(kind) or pro_vine_boom
    x = gen()
    if x.ndim == 1:
        x = np.vstack([x, x])
    quiet = {"ding": -16.0, "pop": -16.0, "whoosh": -15.0, "smallboom": -13.0, "basshit": -13.0, "riser": -15.0}
    return write_wav(level(x, quiet.get(kind, -10.0)), out)
