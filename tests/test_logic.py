"""Fast checks of ClipForge's moment-picking logic (no downloads, no video encoding)."""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clipforge as c  # noqa: E402


def test_heatmap_merges_neighbours_and_skips_start():
    random.seed(1)
    dur, seg = 7200, 72
    vals = [0.25 + 0.05 * random.random() for _ in range(100)]
    vals[0], vals[31], vals[32], vals[58], vals[77] = 1.0, 0.95, 0.80, 0.88, 0.70
    meta = {"duration": dur, "heatmap": [{"start_time": i * seg, "end_time": (i + 1) * seg, "value": v}
                                         for i, v in enumerate(vals)]}
    got = [t for t, _ in c.heatmap_moments(meta, 3, 20)]
    assert len(got) == 3 and all(t > 100 for t in got), got
    assert abs(got[0] - 31.5 * seg) < 1 and abs(got[1] - 58.5 * seg) < 1 and abs(got[2] - 77.5 * seg) < 1, got


def test_comment_timestamps():
    cm = [{"text": "12:10 bro crashed out", "like_count": 5400}, {"text": "12:14 LMAOOO", "like_count": 900},
          {"text": "who's here in 2026", "like_count": 9000}, {"text": "score was 3:2", "like_count": 50},
          {"text": "the 1:02:33 part", "like_count": 3}]
    m = c.parse_comment_mentions(cm, 7200)
    assert [int(t) for t, _, _ in m] == [730, 734, 3753], m
    got = [t for t, _ in c.viewer_moments({"duration": 7200}, m, 2, 20)]
    assert abs(got[0] - 732) < 10, got


def test_chat_replay_parsing():
    random.seed(2)
    d = Path(tempfile.mkdtemp())
    yt = [json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": str(int(t * 1000))}}) for t in
          [random.uniform(0, 600) for _ in range(200)] + [random.uniform(300, 306) for _ in range(150)]]
    (d / "live_chat.json").write_text("\n".join(yt))
    rate, times = c.parse_chat_file(d / "live_chat.json", int(600 / c.HOP))
    assert len(times) == 350 and 294 <= c.smooth(rate, 3.0).argmax() * c.HOP <= 304


def test_crashout_needs_different_words():
    w = lambda seq: [(10 + i * 0.3, 10.2 + i * 0.3, x) for i, x in enumerate(seq)]
    assert c.crashout_count(w(["bro"] * 8), 11) < 4                        # filler repeated
    assert c.crashout_count(w("what the fuck no no no why bro stop".split()), 11) >= 4  # real rage
    assert c.crashout_count(w(["hahaha", "lmao", "bro", "what"]), 11) >= 3


def test_titles_never_generic():
    seg = lambda t: c.Clip(start=0, end=20, peak=10, score=1, segments=[(9, 11, t)])
    assert c.make_title(seg("NO WAY BRO WHAT IS THAT!"), 1).startswith('"')
    c.SOURCE_INFO.update(who="IShowSpeed", game="GTA 6")
    assert c.make_title(seg("um"), 1) == "ISHOWSPEED IN GTA 6"
    assert "CLUTCH" not in c.make_title(seg("um"), 1)


def test_hindi_hype():
    assert c.hype_score("अरे भाई मर गया!")[0] >= 3
    assert c.hype_score("नमस्ते दोस्तों")[0] == 0
    w = lambda seq: [(10 + i * 0.3, 10.2 + i * 0.3, x) for i, x in enumerate(seq)]
    assert c.crashout_count(w("अरे बाप मर गया बचाओ नहीं".split()), 11) >= 4


def test_sources_and_narration():
    src = c.parse_sources("https://www.twitch.tv/videos/123 | 3:00:35, 1:22:10\nhttps://youtu.be/abc\n"
                          "C:\\Users\\Hp\\My Videos\\a.mp4")
    assert src[0] == ("https://www.twitch.tv/videos/123", [4930.0, 10835.0])
    assert src[1] == ("https://youtu.be/abc", []) and src[2][0].endswith("a.mp4")
    m = {"who": "IShowSpeed", "place": "Japan", "hits": ["crashout x5"], "text": "what the fuck no"}
    assert c.moment_line(3, m, 5, "top5") == "Number 3. IShowSpeed completely crashes out in Japan."
    assert c.moment_line(1, m, 5, "top5").startswith("And number one")


def test_bad_scan_range_is_ignored():
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            c.main(["--voice-sample", "-o", tempfile.mkdtemp(), "--start", "https://www.twitch.tv/videos/1",
                    "--end", "abc"])
        except SystemExit:
            pass
    assert "is not a time" in buf.getvalue()


def test_slurs_removed_not_starred():
    assert c.censor("NO NO NIGGA") == "NO NO"
    assert c.censor("spicy food") == "spicy food" and c.censor("chinatown") == "chinatown"
    assert c.censor("what the fuck") == "what the f**k"


def test_log_survives_non_utf8_console():
    import io, contextlib
    raw = io.BytesIO()
    cp = io.TextIOWrapper(raw, encoding="cp1252")
    with contextlib.redirect_stdout(cp):
        c.log("sting + \U0001f610 at the end")
    cp.flush()
    assert b"sting" in raw.getvalue()


def test_labels_match_content():
    def lab(text, score=2.0):
        m = {"text": text, "hits": [], "score": score}
        m["mood"] = c.moment_mood(m)
        return c.moment_label(m, set())
    assert lab("this is crazy look at all these fans") in ("Crowd Swarm", "Fans Go Crazy", "Mobbed By Fans",
                                                            "Chased By Crowd")
    assert lab("how much is it I want to ride it") in ("Haggle King", "Best Deal Ever", "Price Shock",
                                                       "Bargain Master")
    assert lab("oh my god this is crazy") != "Close Call"           # no danger -> never Close Call
    assert lab("this is crazy") != "Close Call"
    assert lab("watch out I almost fell bro") in ("Close Call", "Almost Died", "Pure Panic")


def test_censor():
    assert c.censor("WHAT THE FUCK") == "WHAT THE F**K"
    assert c.censor("assassin class") == "assassin class"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL LOGIC TESTS PASSED")
