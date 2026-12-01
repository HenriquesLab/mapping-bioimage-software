"""Check the whole-article reproducibility patterns against two independent annotators.

  python -m census.validation.validate_reproducibility_audit sample
  python -m census.validation.validate_reproducibility_audit batches
  python -m census.validation.validate_reproducibility_audit score

The patterns in `census.build.build_reproducibility_audit` were frozen (commit
a488b3f) before this sample was drawn. `sample` draws a fresh seeded set of
analysed papers per package and year (6 from 2025, 2 each from 2020 and 2015),
excluding no paper on the basis of its pattern result, and writes for each the
Methods text the patterns read plus the article's availability and data or code
statements. `batches` writes prompt files for the two annotators, who label
every signal from that text alone without seeing the pattern results. Label
files go to data/validation/reproducibility_labels_<annotator>.csv (item_id plus
one 0/1 column per signal; deep-learning signals blank for other packages).
`score` writes agreement, Cohen's kappa, and the precision and recall of the
patterns against the items where both annotators agree.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET

import pandas as pd

from census._paths import DATA_DIR
from census.build import build_reporting_audit as ba
from census.build import build_reproducibility_audit as ra
from census.validation.validate_reporting_audit import kappa

SEED = '20261130-reproducibility-validation-v1'
PER_STRATUM = {2025: 6, 2020: 2, 2015: 2}
ITEMS = ra.RAW / 'validation_items.jsonl'
BATCH = ra.RAW / 'batches'
VAL_DIR = DATA_DIR / 'validation'
OUT = ra.OUT / 'reproducibility_audit_validation.csv'
MAX_METHODS = 14000
_AVAIL = re.compile(r'(?i)\b(availab\w*|deposit\w*|zenodo|figshare|dryad|github|gitlab|BioImage Archive|'
                    r'Image Data Resource|EMPIAR|OMERO|osf\.io|accession|weights|on request)\b')

DEFINITIONS = {
    'raw_images': 'The article states that its image data (raw or analysed microscopy images, movies or '
                  'image datasets) are deposited in or available from a named public repository or URL. '
                  '"Available on request" and mentions of other people\'s datasets do not count.',
    'threshold_inclusion': 'The Methods give how images or objects were thresholded (a named method such as '
                           'Otsu, or a threshold value for an image-analysis step) or a rule for including or '
                           'excluding image objects, cells, fields or images from the analysis.',
    'parameters': 'The Methods give at least one image-analysis parameter with its value (for example a '
                  'diameter, sigma, radius, size range or probability threshold), or state that default '
                  'settings were used.',
    'preprocessing': 'The Methods name at least one pre- or post-processing step applied to the images '
                     '(for example background subtraction, filtering, deconvolution, registration, drift '
                     'correction, projection, normalisation, stitching or morphological operations).',
    'environment': 'The Methods describe the computational environment of the analysis: operating system, '
                   'computer or GPU hardware, cluster, or a software environment such as conda or a container.',
    'dep_versions': 'The Methods give a version number for at least one piece of software other than '
                    '{tool} (for example Python, R, MATLAB, a library or another analysis program).',
    'dl_model': 'The Methods say which deep-learning model was used with {tool}: a named pretrained model '
                '(such as cyto3 or 2D_versatile_fluo) or a custom, retrained or fine-tuned model.',
    'dl_training': 'The Methods describe training or fine-tuning a model: the training data, annotations, '
                   'epochs, learning rate or other training settings.',
    'dl_weights': 'The article states that trained model weights are deposited or available from a named '
                  'repository, supplement or model zoo. "On request" does not count.',
}


def _texts(pmcid: str) -> tuple[str, str]:
    root = ET.fromstring((ba.XML_DIR / f'{pmcid}.xml').read_text())
    ba._strip_citations(root)
    methods = [b for s in ba.methods_sections(root) for b in ba._blocks(s)]
    if not methods:
        body = root.find('.//body')
        methods = ba._blocks(body) if body is not None else []
    parts = []
    for sec in root.iter('sec'):
        if 'availab' in (sec.findtext('title') or '').lower():
            parts.append(ba._text(sec))
    for s in ra._sents(ba._blocks(root)):
        if _AVAIL.search(s):
            parts.append(s)
    seen, avail = set(), []
    for x in parts:
        if x not in seen:
            seen.add(x)
            avail.append(x)
    return '\n'.join(methods)[:MAX_METHODS], '\n'.join(avail)[:6000]


def sample(years: list[int] | None = None) -> None:
    """Each year-package stratum has its own seed, so strata drawn later (2015, 2020)
    leave earlier draws unchanged. Items append to ITEMS; existing strata are kept."""
    papers = pd.read_csv(ra.OUT / 'reproducibility_audit_papers.csv')
    ok = papers[papers.analysed]
    if years:
        ok = ok[ok.year.isin(years)]
    old = [json.loads(x) for x in open(ITEMS)] if ITEMS.exists() else []
    done = {(it['year'], it['tool_id']) for it in old}
    items = list(old)
    for (year, tool), g in ok.groupby(['year', 'tool_id']):
        if (int(year), tool) in done:
            continue
        rng = random.Random(f'{SEED}-{int(year)}-{tool}')
        k = PER_STRATUM.get(int(year), 0)
        keys = sorted(set(g.pmcid))
        for pmcid in sorted(rng.sample(keys, min(k, len(keys)))):
            methods, avail = _texts(pmcid)
            items.append(dict(item_id=f'{year}-{tool}-{pmcid}', year=int(year), tool_id=tool,
                              pmcid=pmcid, methods=methods, availability=avail))
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    with open(ITEMS, 'w') as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + '\n')
    print(f'wrote {len(items)} items ({len(items) - len(old)} new) to {ITEMS}')


def _signals_for(tool: str) -> list[str]:
    return [s for s in ra.SIGNALS if tool in ra.DL_TOOLS or not s.startswith('dl_')]


def prompt(item: dict) -> str:
    tool = ba.load_registry().by_id(item['tool_id']).name
    sigs = _signals_for(item['tool_id'])
    defs = '\n'.join(f'- {s}: {DEFINITIONS[s].format(tool=tool)}' for s in sigs)
    return (f'Item {item["item_id"]}. This paper names the image-analysis package {tool}.\n'
            f'Answer 1 (yes) or 0 (no) for each question, from the text below only.\n{defs}\n\n'
            f'=== METHODS ===\n{item["methods"]}\n\n=== AVAILABILITY AND DATA STATEMENTS ===\n'
            f'{item["availability"] or "(none)"}\n\n'
            f'Reply with one JSON object: {{"item_id": "{item["item_id"]}", '
            + ', '.join(f'"{s}": 0 or 1' for s in sigs) + '}')


def batches(years: list[int] | None = None) -> None:
    BATCH.mkdir(parents=True, exist_ok=True)
    items = [json.loads(x) for x in open(ITEMS)]
    if years:
        items = [it for it in items if it['year'] in years]
    tag = '-'.join(map(str, years)) if years else 'all'
    for i in range(0, len(items), 6):
        (BATCH / f'batch_{tag}_{i // 6 + 1:02d}.txt').write_text(
            '\n\n#####\n\n'.join(prompt(it) for it in items[i:i + 6]))
    print(f'wrote {(len(items) + 5) // 6} batches to {BATCH}')


def score() -> None:
    files = sorted(VAL_DIR.glob('reproducibility_labels_*.csv'))
    if len(files) != 2:
        sys.exit(f'need exactly two label files, found {len(files)}')
    names = [f.stem.replace('reproducibility_labels_', '') for f in files]
    a, b = (pd.read_csv(f).set_index('item_id') for f in files)
    papers = pd.read_csv(ra.OUT / 'reproducibility_audit_papers.csv')
    papers = papers[papers.analysed].drop_duplicates(['year', 'tool_id', 'pmcid'])
    papers['item_id'] = papers.year.astype(str) + '-' + papers.tool_id + '-' + papers.pmcid
    pat = papers.set_index('item_id').loc[a.index]
    rows = []
    for sig in ra.SIGNALS + ['code']:
        if sig not in a.columns:
            continue
        m = a[sig].notna() & b[sig].notna() & pat[sig].notna()
        x, y, p = a.loc[m, sig].astype(int), b.loc[m, sig].astype(int), pat.loc[m, sig].astype(bool).astype(int)
        agree = x == y
        ref, pp = x[agree], p[agree]
        tp = int(((pp == 1) & (ref == 1)).sum())
        fp = int(((pp == 1) & (ref == 0)).sum())
        fn = int(((pp == 0) & (ref == 1)).sum())
        rows.append(dict(signal=sig, items=int(m.sum()), annotators=' vs '.join(names),
                         annotator_agreement_pct=round(100 * agree.mean(), 1), kappa=round(kappa(x, y), 2),
                         consensus_items=int(agree.sum()), consensus_positive=int(ref.sum()),
                         pattern_tp=tp, pattern_fp=fp, pattern_fn=fn,
                         precision_pct=round(100 * tp / (tp + fp), 1) if tp + fp else None,
                         recall_pct=round(100 * tp / (tp + fn), 1) if tp + fn else None,
                         pattern_vs_consensus_agreement_pct=round(100 * (pp == ref).mean(), 1)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('command', choices=['sample', 'batches', 'score'])
    ap.add_argument('--years', default='')
    a = ap.parse_args()
    yrs = [int(y) for y in a.years.split(',') if y] or None
    if a.command == 'score':
        score()
    else:
        {'sample': sample, 'batches': batches}[a.command](yrs)
