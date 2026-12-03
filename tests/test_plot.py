import pytest

# The plotting tooling is in the `benchmarks` dependency group, not `test`.
plt = pytest.importorskip("matplotlib.pyplot")
pd = pytest.importorskip("pandas")

from vollo_model_zoo import plot


def test_versions_stay_in_order_when_a_size_starts_later(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """
    A size first measured in a later version (a renamed or new size) sorts
    before the older sizes here, so it is plotted first; the axis must still
    run oldest to newest, with its point at the newest version.
    """
    old = ["29.0.0+zoo.0.6.0", "29.1.0+zoo.0.6.0", "30.1.0+zoo.0.6.0"]
    new = "30.1.0+zoo.0.10.0"
    rows = [dict(version=v, meta="dim=400", latency=1.0) for v in old]
    rows.append(dict(version=new, meta="dim=384", latency=1.1))
    group = pd.DataFrame(
        [
            dict(
                version=r["version"],
                meta=r["meta"],
                latency_spaced=r["latency"],
                latency_contiguous=r["latency"],
            )
            for r in rows
        ]
    )

    seen = {}

    def savefig(*_args, **_kwargs):
        fig = plt.gcf()
        fig.canvas.draw()  # string ticks get their text when drawn
        ax = fig.axes[1]
        seen["ticks"] = [t.get_text() for t in ax.get_xticklabels()]
        seen["x"] = {line.get_label(): list(line.get_xdata()) for line in ax.lines}

    monkeypatch.setattr(plot.plt, "savefig", savefig)
    plot._plot_config("model", "V80", group, str(tmp_path))

    assert seen["ticks"] == old + [new]
    assert seen["x"] == {"dim=384": [3], "dim=400": [0, 1, 2]}
