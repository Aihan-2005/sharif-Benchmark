from shubert_data.common import window_starts
from shubert_data.vtt_to_jsonl import normalize_persian, timestamp_seconds

def test_window_starts():
    assert window_starts(2500, 1024, 896, 256) == [(0, 1024), (896, 1920), (1792, 2500)]

def test_persian_normalization():
    assert normalize_persian("كِتاب  ي") == "کِتاب ی"

def test_timestamp_seconds():
    assert timestamp_seconds("00:01:02.500") == 62.5
    assert timestamp_seconds("01:02:03.004") == 3723.004
