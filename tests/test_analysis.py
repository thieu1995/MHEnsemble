import numpy as np
import pytest

from mhensemble import BanditEnsemble, IslandEnsemble
from mhensemble import visualization as viz
from mhensemble.analysis import compare_paired, holm, incumbent_at


def test_plots_and_export(problem, models, tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    a = IslandEnsemble(models, seed=9, max_evaluations=130, migration_interval=1).solve(problem)
    b = BanditEnsemble(models, seed=9, max_evaluations=130, selection_interval=23).solve(problem)
    runs = {"islands": a, "bandit": b}
    np.testing.assert_array_equal(incumbent_at(a, [1, 130]), a.convergence[[0, -1]])
    for i, (plot, data) in enumerate(
        [
            (viz.plot_convergence, a),
            (viz.plot_individual, a),
            (viz.plot_comparison, runs),
            (viz.plot_contributions, a),
            (viz.plot_allocation, a),
            (viz.plot_diversity, a),
            (viz.plot_migration, a),
            (viz.plot_topology, a),
            (viz.plot_selection, b),
            (viz.plot_rewards, b),
            (viz.plot_fitness, runs),
            (viz.plot_runtime, runs),
        ]
    ):
        path = tmp_path / f"plot.{['png', 'svg', 'pdf'][i % 3]}"
        fig, ax = plt.subplots()
        got = plot(data, ax=ax, path=path, colors=["navy", "orange"], log=i == 0)
        assert got == (fig, ax) and path.stat().st_size > 100
        plt.close(fig)
    a.save(tmp_path / "run.csv")
    assert a.to_dataframe().nfe.sum() == a.nfe
    with pytest.raises(ValueError):
        viz.plot_rewards(a)
    plt.close("all")


def test_paired():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    result = compare_paired(dict(a=[1, 2, 3, 4], b=[3, 3, 4, 7], c=[1, 2, 3, 4]), "a")
    assert result["wilcoxon"]["b"]["rank_biserial"] == 1
    assert result["wilcoxon"]["c"]["holm_p"] == 1
