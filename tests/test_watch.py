"""miniflims watch: progress log and plot."""
import numpy as np


def test_progress_plot_reads_png_truth_from_a_data_file(tmp_path, monkeypatch):
    from miniflims.watch import _truths

    monkeypatch.chdir(tmp_path)
    np.savez(tmp_path / "mock.npz", counts=np.zeros((1, 2, 2, 2)), truth_png=np.asarray([30.0]))
    cfg = {"data": {"source": "file", "path": "mock.npz"}, "png": {"enabled": True, "template": "local"}}
    assert _truths({"config": cfg}) == {"f_NL": 30.0}
    cfg["png"]["template"] = "feature"
    np.savez(tmp_path / "mock.npz", truth_png=np.asarray([500.0, 20.0, 0.0]))
    assert _truths({"config": cfg}) == {"f_NL": 500.0, "omega": 20.0, "phase": 0.0}
    assert _truths({"config": {**cfg, "data": {"source": "file", "path": "missing.npz"}}}) == {}
