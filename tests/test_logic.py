"""Fast checks of ClipForge's moment-picking logic (no downloads, no video encoding)."""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clipforge as c  # noqa: E402
cf = c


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


def test_story_cut_keeps_setup_and_payoff():
    import numpy as np
    # haggling: setup line at 100.0 ("how much to ride it?"), peak at 104, laugh until 108.6, pause, more talk
    segs = [(92.0, 95.5, "okay let's go over here"), (100.0, 102.5, "how much to ride it?"),
            (103.0, 108.6, "no way that's crazy hahaha"), (110.0, 113.0, "anyway let's keep walking")]
    words = [(100.0, 100.4, "how"), (100.4, 100.8, "much"), (100.8, 101.2, "to"), (101.2, 101.6, "ride"),
             (101.6, 102.5, "it"), (103.0, 103.5, "no"), (103.5, 104.0, "way"), (104.2, 104.8, "that's"),
             (104.8, 105.6, "crazy"), (105.7, 108.6, "hahaha"), (110.0, 110.5, "anyway")]
    c_ = c.Clip(start=95, end=120, peak=104.0, score=2)
    c_.all_segs, c_.all_words = segs, words
    sl = np.full(int(130 / c.HOP), -10.0)
    sl[int(108.7 / c.HOP):int(110 / c.HOP)] = -40.0     # quiet after the laugh
    c.story_cut(c_, sl, -30.0, 112.0, 130.0)
    assert c_.start <= 100.0, (c_.start, c_.cut_why)        # includes "how much to ride it?"
    assert 108.6 <= c_.payoff <= 109.0, (c_.payoff, c_.cut_why)   # ends after the laugh, at the pause
    assert 15.0 <= c_.end - c_.start <= 35.0 and "start =" in c_.cut_why


def test_censor():
    assert c.censor("WHAT THE FUCK") == "WHAT THE F**K"
    assert c.censor("assassin class") == "assassin class"




def test_chat_peak_inside_hot_section():
    import numpy as np
    rng = np.random.default_rng(1)
    times = list(rng.uniform(0, 3000, 400)) + list(rng.normal(1150, 3, 300))
    chat = cf.chat_curve(times, 1000.0, 400)          # section 1000-1200 s
    b = cf.chat_boost(chat)
    assert abs(np.argmax(b) * cf.HOP - 146) < 4      # chat burst at 1150 s, shifted 4 s earlier
    assert cf.chat_curve([], 0.0, 10) is None
    c = cf.Clip(start=130, end=160, peak=146, score=1.0, hype_hits=["no way"])
    why = cf.peak_signals(c, np.full(400, -30, np.float32), None, chat, 1000.0)
    assert why.startswith("peak 00:19:06") and "chat" in why and "no way" in why
    print("chat peak ok:", why)


def test_sound_pack_names(tmp_path=None):
    import shutil
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    src = d / "src.wav"
    cf.run([cf.FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=440:d=2", "-f", "lavfi", "-i",
            "anullsrc=r=48000:cl=mono:d=1.5", "-f", "lavfi", "-i", "sine=880:d=6", "-filter_complex",
            "[0][1][2]concat=n=3:v=0:a=1", str(src)])
    fm, da = cf.fetch_meta, cf._download_audio
    cf.fetch_meta = lambda u: {"title": "t", "duration": 9.5, "chapters": [
        {"title": "GTA 5 WASTED", "start_time": 0, "end_time": 3.5},
        {"title": "Who are you?: <1>", "start_time": 3.5, "end_time": 9.5}]}
    cf._download_audio = lambda s, a, b, wd, name: Path(shutil.copy(src, wd / (name + ".wav")))
    try:
        made = cf.make_sound_pack("x", d / "sounds", d, None)
    finally:
        cf.fetch_meta, cf._download_audio = fm, da
    names = sorted(m.name for m in made)
    assert names == ["GTA 5 WASTED.mp3", "Who are you 1.mp3"], names
    assert all(cf.probe(str(m))["duration"] <= 3.1 for m in made)
    shutil.rmtree(d, ignore_errors=True)
    print("sound pack ok:", names)


def test_chat_never_full_download_on_long_streams():
    c.CHAT_TIMES.clear()
    meta = {"duration": 9 * 3600, "subtitles": {"rechat": [{}]}, "extractor_key": "TwitchVod"}
    assert c.chat_times("https://www.twitch.tv/videos/1", meta, Path(tempfile.gettempdir()), 100, 300) is None
    assert "over 2 h" in c.CHAT_NOTE["text"]
    meta = {"duration": 3600, "extractor_key": "Youtube"}
    assert c.chat_times("https://youtu.be/abcdefghijk", meta, Path(tempfile.gettempdir()), 100, 300) is None
    assert "no chat replay" in c.CHAT_NOTE["text"]
    assert c._yt_id("https://www.youtube.com/watch?v=9s6imDGjy08&t=5") == "9s6imDGjy08"
    print("chat gating ok")


def test_partial_chat_coverage_no_bias():
    import numpy as np
    # Chat only covers first 30 hops out of 400 (7.5% coverage) -> must NOT bias peak to start
    rate = np.zeros(400, dtype=np.float32)
    rate[5:25] = 20.0
    b = cf.chat_boost(rate)
    assert float(b.max()) == 0.0, b.max()


def test_hinglish_and_caption_word_clean():
    h = cf.devanagari_to_hinglish("अरे भाई मर गया!")
    assert "bha" in h.lower() and "mar" in h.lower() and "gay" in h.lower(), h
    assert cf.devanagari_to_hinglish("already english") == "already english"
    # Devanagari matras (combining marks) must be preserved in caption word cleaning
    assert cf.clean_caption_word("भाई!") == "भाई!"
    assert cf.clean_caption_word("नहीं!") == "नहीं!"


def test_youtube_chapters_skip_sponsors():
    meta = {
        "duration": 900,
        "extractor_key": "Youtube",
        "was_live": False,
        "chapters": [
            {"title": "Intro", "start_time": 0, "end_time": 40},
            {"title": "Sponsor - NordVPN", "start_time": 120, "end_time": 210},
            {"title": "The Crazy Twist", "start_time": 300, "end_time": 550},
            {"title": "Final Reveal", "start_time": 600, "end_time": 860},
            {"title": "Outro", "start_time": 860, "end_time": 900},
        ],
    }
    got = [t for t, _ in cf.viewer_moments(meta, [], 2, 30)]
    assert len(got) == 2 and all(not (120 <= t <= 210) for t in got), got


def test_story_hooks_and_viral_score():
    sc, hits = cf.story_hook_score("Honestly the biggest mistake? Nobody talks about this, but wait!")
    assert sc >= 4.0 and "biggest mistake" in hits and "nobody talks about" in hits, (sc, hits)
    cl = cf.Clip(start=0, end=32, peak=20, score=4.0,
                 text="Honestly the biggest mistake? Nobody talks about this!",
                 words=[(i * 0.4, i * 0.4 + 0.3, w) for i, w in enumerate("a " * 80 if False else ["word"] * 80)],
                 segments=[(0, 4, "Did you know this?")])
    vs, why = cf.compute_viral_score(cl)
    assert 65 <= vs <= 98 and "hook" in why, (vs, why)


def test_jump_cuts_and_time_remap():
    import numpy as np
    # 20s clip: speech 0-6s, dead silence 6-11s (5s pause), speech 11-18s
    loud = np.full(40, -55.0, dtype=np.float32)
    loud[0:12] = -15.0
    loud[22:36] = -15.0
    words = [(0.5, 1.0, "hello"), (4.5, 5.5, "world"), (11.5, 12.0, "back"), (16.5, 17.5, "again")]
    keeps = cf.find_speech_keeps(loud, 0.0, 20.0, words, min_silence=0.65, pad=0.14)
    assert len(keeps) == 2, keeps
    # Timestamp at 12.0s should map earlier after cutting the ~5s silence
    mapped = cf.remap_time_for_keeps(12.0, keeps)
    assert 6.0 <= mapped <= 8.5, (keeps, mapped)


def test_track_crop_expr_and_hormozi_ass():
    expr = cf.build_track_crop_expr([(0.0, 0.2), (5.0, 0.8), (10.0, 0.5)], 1920, 1080, 1080, 1920)
    assert "if(lt(t\\," in expr and "clip(" in expr, expr
    cl = cf.Clip(start=0, end=15, peak=8, score=2.0,
                 words=[(1.0, 1.3, "um"), (1.5, 2.0, "crazy"), (2.1, 2.6, "money")],
                 segments=[(1.0, 2.6, "um crazy money")])
    ass = cf.build_ass(cl, 1080, 1920, "Arial Black", "WAIT FOR IT", "", True, "yellow",
                       caption_style="submagic", framing_mode="split", auto_emojis=True)
    assert "\\fscx122\\fscy122" in ass and "UM" not in ass and ",5,80,80,0,1" in ass, ass
    assert "🤯" in ass or "💰" in ass, ass


def test_vtt_parser_and_story_miner_blocks_sponsors():
    vtt = """WEBVTT

00:00:15.000 --> 00:00:25.000
This video is sponsored by NordVPN use my promo code for 20 percent off your first month

00:01:30.000 --> 00:01:40.000
Honestly the biggest mistake nobody talks about? Let me tell you the secret.

00:01:40.000 --> 00:01:55.000
Suddenly everything went wrong and it was crazy! Wait until you hear what actually happened!
"""
    segs = cf.parse_vtt_segments(vtt)
    assert len(segs) == 3, segs
    meta = {"duration": 200.0, "extractor_key": "Youtube", "was_live": False}
    stories = cf.mine_transcript_stories(segs, meta, n=2, target_len=30.0)
    assert len(stories) >= 1, stories
    # Sponsor window (15-25s) must NEVER be selected
    assert all(center > 60.0 for center, _, _ in stories), stories


def test_viral_hook_banner_and_sponsor_apps():
    cl_money = cf.Clip(start=0, end=25, peak=12, score=3.0,
                       text="I offered them $2,000 to quit right now",
                       segments=[(0, 5, "I offered them $2,000 to quit")])
    hk = cf.make_viral_hook(cl_money)
    assert "$2,000" in hk, hk
    assert cf.SPONSOR_TEXT_RE.search("download Brawl Stars on Android or Apple right now")
    assert not cf.SPONSOR_TEXT_RE.search("we are playing musical chairs for the final round")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL LOGIC TESTS PASSED")
