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


def test_censor():
    assert c.censor("WHAT THE FUCK") == "WHAT THE F**K"
    assert c.censor("assassin class") == "assassin class"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL LOGIC TESTS PASSED")
