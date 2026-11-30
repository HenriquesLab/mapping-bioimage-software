"""Pattern tests for the whole-article reproducibility audit, with no network access."""
import pytest

from census.build import build_reproducibility_audit as ra


@pytest.mark.parametrize('case', ra.CASES, ids=lambda c: f'{c[0]}:{(c[1] or c[2])[:40]}')
def test_pattern_case(case):
    from census._registry import load_registry
    tool, meth, art, expect = case
    areg = ra.ba.alias_re(load_registry().by_id(tool).aliases)
    m = ra.ba.sentences(meth) if meth else []
    got = ra.signals(m, m + (ra.ba.sentences(art) if art else []), areg, tool)
    for k, v in expect.items():
        assert got[k] == v, f'{k}: {meth or art}'


def test_dl_signals_only_for_dl_packages():
    from census._registry import load_registry
    areg = ra.ba.alias_re(load_registry().by_id('qupath').aliases)
    got = ra.signals(['A custom model was trained on 30 images.'], [], areg, 'qupath')
    assert got['dl_model'] is None and got['dl_training'] is None and got['dl_weights'] is None


def test_evidence_is_matching_sentence():
    from census._registry import load_registry
    areg = ra.ba.alias_re(load_registry().by_id('imagej').aliases)
    s = 'Images were thresholded with the Otsu method in Fiji.'
    got = ra.signals(['Images were acquired.', s], [], areg, 'imagej')
    assert got['threshold_inclusion_evidence'] == s


def test_summarise_replicate_spread():
    import pandas as pd
    rows = []
    for rep, ks in ((1, [1, 1, 0, 0]), (2, [1, 0, 0, 0]), (3, [1, 1, 1, 0])):
        for i, k in enumerate(ks):
            r = dict(year=2025, tool_id='imagej', replicate=rep, pmcid=f'P{rep}{i}', scope='methods',
                     analysed=True, version=False, function=False, parameter=False, code=False)
            r.update({s: None for s in ra.SIGNALS})
            r['raw_images'] = bool(k)
            rows.append(r)
    reps, pooled = ra.summarise(pd.DataFrame(rows))
    p = pooled.query('signal == "raw_images"').iloc[0]
    assert (p.n, p.k) == (12, 6)
    assert (p.rep_min, p.rep_max) == (25.0, 75.0)
    assert 'dl_model' not in set(pooled.signal)
