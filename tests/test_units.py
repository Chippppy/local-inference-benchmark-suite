from pathlib import Path

import pytest

from benchmark.__main__ import quantise
from benchmark.client import BenchmarkClient
from benchmark.config import Paths, load_matrix, server_command
from benchmark.scoring import is_correct, predicted_number, wilson_interval

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("url", ["ftp://127.0.0.1", "http://example.com", "http://user:pw@127.0.0.1"])
def test_client_only_talks_to_local_servers(url):
    with pytest.raises(ValueError):
        BenchmarkClient(url)


@pytest.mark.parametrize("text, expected", [
    ("so 5 + 5\nANSWER: 1,250", (1250.0, "marker")),
    ("**ANSWER: $18.50**", (18.5, "marker")),
    ("ANSWER: 3\nwait\nANSWER: -4", (-4.0, "marker")),
    ("The total is 22 dollars.", (22.0, "last-number")),
    ("I cannot tell.", (None, "none")),
])
def test_final_answer_extraction(text, expected):
    assert predicted_number(text) == expected


def test_scoring_and_interval():
    assert is_correct("ANSWER: 70000", "70,000")
    assert not is_correct("ANSWER: 7", "70")
    low, high = wilson_interval(90, 100)
    assert 0.82 < low < 0.84 and 0.94 < high < 0.95


def test_published_matrix():
    settings, cases = load_matrix(ROOT / "config/matrix.toml")
    assert len({c.id for c in cases}) == len(cases) == 33
    four = next(c for c in cases if c.parallel == 4 and not c.speculative)
    command = server_command(four, settings)
    assert command[command.index("-c") + 1] == str(four.context * 4)
    assert "--spec-type" not in command
    assert not any("/home/" in part for case in cases for part in server_command(case, settings))


def test_quantise_never_writes_beside_the_source(tmp_path):
    matrix = tmp_path / "m.toml"
    matrix.write_text('[quantise.x]\nsource = "{dir}/big.gguf"\nbinary = "q"\noutputs = { Q4 = "{dir}/q4.gguf" }\n')
    (tmp_path / "paths.toml").write_text(f'dir = "{tmp_path}/models"\n')
    with pytest.raises(SystemExit, match="Refusing"):
        quantise(matrix, Paths(tmp_path / "paths.toml"), dry_run=True)
