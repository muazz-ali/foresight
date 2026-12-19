"""Validation episodes come only from houses never seen in training (DESIGN_V3 §4.1 item 9)."""

import json

import pytest

from policy.train_smolvla import split_by_house, split_from_file


def _fake_root(tmp_path):
    (tmp_path / "meta").mkdir()
    rows = []
    for e in range(40):
        h5 = tmp_path / "raw" / f"ep{e}.h5"
        h5.parent.mkdir(exist_ok=True)
        h5.with_suffix(".json").write_text(json.dumps({"house_usd": f"house_{e % 7}.usd"}))
        rows.append(json.dumps({"episode_index": e, "h5": str(h5)}))
    (tmp_path / "meta" / "source_h5.jsonl").write_text("\n".join(rows) + "\n")


def test_val_houses_are_disjoint_from_train(tmp_path):
    _fake_root(tmp_path)

    train, val, info = split_by_house(tmp_path, 40, 0.2, seed=0)
    house = {e: f"house_{e % 7}.usd" for e in range(40)}
    assert sorted(train + val) == list(range(40))
    assert not {house[e] for e in train} & {house[e] for e in val}
    assert len(val) >= 8 and info["val_houses"] >= 1 and info["train_houses"] >= 1
    assert info["train_houses"] + info["val_houses"] == 7
    # max_episodes cap reads only the first n rows; no val when fraction is 0.
    assert split_by_house(tmp_path, 40, 0.0, seed=0)[1] == []
    assert sorted(sum(split_by_house(tmp_path, 10, 0.2, seed=1)[:2], [])) == list(range(10))


def test_split_file_excludes_test_houses(tmp_path):
    _fake_root(tmp_path)
    sp = {"train": [f"house_{i}.usd" for i in (0, 1, 2, 3)], "val": ["house_4.usd"],
          "test": ["house_5.usd", "house_6.usd"]}
    (tmp_path / "split.json").write_text(json.dumps(sp))
    train, val, info = split_from_file(tmp_path, 40, tmp_path / "split.json")
    assert train == [e for e in range(40) if e % 7 < 4]
    assert val == [e for e in range(40) if e % 7 == 4]
    assert info["test_episodes_excluded"] == [e for e in range(40) if e % 7 > 4]
    sp["test"] = ["house_5.usd"]  # house_6 in no list → refuse
    (tmp_path / "split.json").write_text(json.dumps(sp))
    with pytest.raises(KeyError):
        split_from_file(tmp_path, 40, tmp_path / "split.json")
