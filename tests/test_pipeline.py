import pandas as pd
import pytest

from trackrecord import experiment, geo, spikes, synth


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    df = synth.generate(0, n_liner=8, n_tramp=14, n_waiter=4, n_tug=6, n_new=3)
    path = tmp_path_factory.mktemp("d") / "s.parquet"
    df.to_parquet(path)
    return df, str(path)


def test_synthetic_data_is_clean_and_repeatable(small):
    df, _ = small
    assert list(df.columns) == synth.COLUMNS
    assert not df.duplicated(["vessel_id", "t"]).any()
    assert geo.in_box(df.lat, df.lon).all()
    again = synth.generate(0, n_liner=8, n_tramp=14, n_waiter=4, n_tug=6, n_new=3)
    pd.testing.assert_frame_equal(df, again)


def test_spikes_only_touch_test_vessels(small):
    df, _ = small
    w = df[(df.t >= experiment.TEST_START) & (df.t < experiment.TEST_END)]
    spiked, ledger = spikes.inject(w, {}, seed=1, per_kind=2)
    assert len(ledger) and ledger.vessel_id.map(spikes.is_test).all()
    dev = sorted(v for v in w.vessel_id.unique() if not spikes.is_test(v))
    a = w[w.vessel_id.isin(dev)].reset_index(drop=True)
    b = spiked[spiked.vessel_id.isin(dev)].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_detectors_never_see_the_ledger():
    import inspect
    from trackrecord import detect
    src = inspect.getsource(detect)
    assert "ledger" not in src and "spikes" not in src


def test_clone_control_is_flat_across_depths(small):
    _, path = small
    rows = experiment.run(path, seeds=1, per_kind=3)
    s = experiment.summarize(rows)
    rates = {d: s[d]["by_kind"]["cloned_identity"]["rate"] for d in experiment.DEPTHS}
    assert len(set(rates.values())) == 1, rates
