"""An interrupted run that resumes must end exactly like one that was never interrupted."""
import pytest
from transformers import BertConfig, BertModel

from src import data, train
from src.model import Extractor


def test_resume_gives_the_same_result(tmp_path, monkeypatch):
    monkeypatch.delenv("CTI_BACKUP", raising=False)      # never write test files to Drive
    cfg = train.smoke_config(data.load_config())
    splits, labels = train.load_splits(cfg)

    def tiny(key, cfg, labels):
        encoder = BertModel(BertConfig(vocab_size=28996, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                       intermediate_size=32), add_pooling_layer=False)
        return Extractor(encoder, labels["entity_types"], labels["relation_types"], 0.1)
    monkeypatch.setattr(train, "build", tiny)

    def go(name):
        monkeypatch.setattr(train, "run_folder", lambda *a: tmp_path / name)
        return train.train_one("bert-base", 1e-3, splits, labels, cfg, log=lambda m: None)
    whole = go("whole")

    real_save = train.save

    def save_then_crash(obj, path):
        real_save(obj, path)
        if path.name == "last.pt":
            raise KeyboardInterrupt
    monkeypatch.setattr(train, "save", save_then_crash)
    with pytest.raises(KeyboardInterrupt):
        go("resumed")
    monkeypatch.setattr(train, "save", real_save)
    resumed = go("resumed")

    assert len(whole["history"]) == 2
    for a, b in zip(whole["history"], resumed["history"], strict=True):
        assert {k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"}


def test_finished_runs_come_back_after_a_disconnect(tmp_path, monkeypatch):
    monkeypatch.setenv("CTI_BACKUP", str(tmp_path / "drive"))
    first, second = tmp_path / "a" / "checkpoints" / "run", tmp_path / "b" / "checkpoints" / "run"
    first.mkdir(parents=True)
    (first / "best.pt").write_bytes(b"weights")
    train.backup(first)
    assert not (tmp_path / "drive").exists()          # an unfinished run is never backed up
    (first / "result.json").write_text("{}")
    train.backup(first)
    train.backup(second, restore=True)
    assert (second / "best.pt").read_bytes() == b"weights" and (second / "result.json").exists()
