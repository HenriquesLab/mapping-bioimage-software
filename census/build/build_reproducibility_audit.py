"""Whole-article reproducibility signals for the reporting-audit samples.

  python -m census.build.build_reproducibility_audit draw --years 2015,2020
  python -m census.build.build_reproducibility_audit score
  python -m census.build.build_reproducibility_audit selftest

The 2025 sample is the three-replicate reporting-audit sample (receipts in
data/raw/replicates/audit/). `draw` builds the same design for earlier years:
the same Methods-field Europe PMC frame restricted to that publication year,
three disjoint seeded draws of up to 200 papers per package (a census split
when the frame is shorter than 600), and the mention-window audit of
`build_reporting_audit` on each paper. `score` reads every receipt, parses the
cached full-text XML offline and scores the signals below for each analysed paper.

Signals read the Methods sections (the whole body when a paper has none):

  threshold_inclusion  a thresholding method or value, or an object inclusion or
                       exclusion rule
  parameters           an analysis parameter with its value, or a statement that
                       defaults were used
  preprocessing        a named pre- or post-processing step on the images
  environment          operating system, hardware, GPU or a software environment
  dep_versions         a version for software other than the audited package
  dl_model             the pretrained or custom model used (Cellpose, StarDist, napari)
  dl_training          training or fine-tuning data or settings (same packages)

Signals read the whole article, including availability statements:

  raw_images           image data deposited in a named repository, not only
                       "on request"
  dl_weights           trained model weights shared (Cellpose, StarDist, napari)

The code-availability indicator comes from the existing audit unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from census._paths import PROCESSED_DIR, RAW_DIR
from census._registry import build_boolean_query, load_registry
from census.build import build_reporting_audit as ba

SEED = '20261130-reproducibility-v1'
N = 200
RECEIPTS = {2025: RAW_DIR / 'replicates' / 'audit'}
RAW = RAW_DIR / 'reproducibility'
OUT = PROCESSED_DIR / 'reproducibility'
DL_TOOLS = ('cellpose', 'stardist', 'napari')
SIGNALS = ['raw_images', 'threshold_inclusion', 'parameters', 'preprocessing',
           'environment', 'dep_versions', 'dl_model', 'dl_training', 'dl_weights']
OLD = ['version', 'function', 'parameter', 'code']


def receipt_dir(year: int) -> Path:
    return RECEIPTS.get(year, RAW / str(year))


# --------------------------------------------------------------------------
# Patterns. First frozen 2026-11-30 (commit a488b3f) before any labels were drawn;
# revised 2026-12-01 on the round-1 validation items (used as a development set) and
# re-frozen before the round-2 validation sample.
# --------------------------------------------------------------------------

I = re.I
IMGCTX = re.compile(
    r'\b(images?|imag(?:ed|ing)|micrographs?|microscop\w*|stacks?|channels?|pixels?|voxels?|'
    r'frames?|z-?slices?|slices|fluorescen\w*|ImageJ|Fiji|QuPath|CellProfiler|napari|Cellpose|'
    r'StarDist|ilastik|Imaris|ZEN|NIS-Elements|MetaMorph|Huygens|tiles?|ROIs?)\b', I)
ANA = re.compile(
    r'\b(segment\w*|threshold\w*|detect\w*|track\w*|filter\w*|smooth\w*|blur\w*|watershed|'
    r'deconvol\w*|background|binari[sz]\w*|mask\w*|ROIs?|regions? of interest|particles?|puncta|'
    r'spots?|pixels?|voxels?|objects?|nuclei|cell diameter|model)\b', I)
STATS = re.compile(r'(\bp\s?[<=>≤]|\bt-tests?\b|\bANOVA\b|\bP[- ]values?\b|significan|\bFDR\b|fold[- ]change|'
                   r'false discovery|q[- ]value|\balpha\b|reads?\b|sequenc\w+|\bCt\b|cycle threshold)', I)
NONIMG = re.compile(r'(\bantibod\w*|\bdilution\b|\bFSC\b|\bSSC\b|\bUMIs?\b|flow cytometr\w*|\bFACS\b|'
                    r'sequenc\w+|\breads?\b|mass spectr\w*|\bLC-MS|\bHCD\b|\bETD\b|\bPCR\b|\bqPCR\b|'
                    r'centrifug\w*|\brpm\b|\bgenes?\b|transcript\w*|\bpatients?\b|participants?|'
                    r'forward[- ](?:and )?side scatter|chromatograph\w*|Superose|Superdex|non-?adherent|culture medium)', I)
ANA_STRICT = re.compile(ANA.pattern.replace('threshold\\w*|', ''), I)
GENERIC = re.compile(r'\b(such as|e\.g\.|for example|for instance|resources? like)\b', I)
REQUEST = re.compile(r'\b(?:up)?on (?:reasonable )?request\b|\bfrom the (?:corresponding|lead) author', I)
# model-evaluation metrics, not analysis parameters or thresholds
METRIC = re.compile(r'\bmAP\b|\bIoU\b|intersection over union|average precision|\bF1\b', I)

# raw image data
IMG_DATA = re.compile(
    r'\b(images?|micrographs?|microscopy (?:data|files|datasets?)|imaging (?:data|datasets?|files)|'
    r'raw data|source data|movies|videos|time-?lapse\w*|image stacks?|datasets?)\b', I)
DEPOSIT = re.compile(r'\b(available|deposited|uploaded|accessible|archived|can be (?:found|downloaded|accessed)|'
                     r'accession|hosted|stored)\b', I)
REPO_IMG = re.compile(r'(BioImage Archive|\bS-BIAD\d+|\bS-BSST\d+|Image Data Resource|\bidr\d{4}\b|'
                      r'idr\.openmicroscopy|\bEMPIAR\b|Cell Image Library|\bSSBD\b)', I)
REPO_GEN = re.compile(r'(zenodo|figshare|dryad|\bOSF\b|osf\.io|Mendeley Data|\bOMERO\b|EBRAINS|DANDI|'
                      r'Harvard Dataverse|dataverse|\bdoi\.org/10\.(?:5281|6084|5061|17632|7910))', I)

# thresholds and inclusion criteria
THRESH_VAL = re.compile(r'\bthreshold\w*\b[^.;]{0,50}?\d', I)
THRESH_NAMED = re.compile(r'\b(auto(?:matic)?[- ]?threshold\w*|adaptive threshold\w*|local threshold\w*|'
                          r'manual(?:ly)? threshold\w*|threshold\w* (?:was|were) (?:set|adjusted|chosen|determined)'
                          r' (?:manually|by eye|visually|empirically))', I)
INCL = re.compile(
    r'\b(cells?|nuclei|objects?|particles?|ROIs?|regions?|spots?|puncta|images?|fields?|'
    r'organoids?|embryos?|larvae|tracks?|trajector\w+|segments?|masks?|detections?)\b[^.;]{0,90}?'
    r'\b(?:were|was|are|is) (?:manually )?(?:excluded|discarded|omitted|filtered out|rejected|'
    r'not (?:included|analy[sz]ed|considered|counted))\b'
    r'|\bonly (?:cells|nuclei|objects|particles|ROIs|spots|puncta|tracks|trajectories|organoids)\b'
    r'[^.;]{0,90}?\b(?:were|was) (?:included|analy[sz]ed|counted|quantified|considered|kept|retained)\b'
    r'|\b(?:size|area|intensity|circularity|length) (?:filter|cut-?off|exclusion|criteri\w+)', I)

# preprocessing and post-processing
PRE = re.compile(
    r'\b(background (?:subtraction|subtracted|correction|corrected|removal|was subtracted|were subtracted)|'
    r'subtract(?:ed|ing)? (?:the )?background|rolling[- ]ball|flat[- ]?field\w*|illumination correction|'
    r'shading correction|deconvol\w+|denois\w+|noise reduction|'
    r'(?:Gaussian|median|mean|bandpass|band-pass|top-?hat|Laplacian of Gaussian|LoG|unsharp)[- ](?:filter|blur|mask)\w*|'
    r'drift[- ]correct\w*|(?:image|rigid|affine|elastic|non-?rigid|B-?spline) registration|'
    r'registered (?:to|using|with)|max(?:imum)?[- ](?:intensity )?projections?|z-?projections?|'
    r'bleach(?:ing)?[- ]correct\w*|contrast (?:enhancement|stretching|adjust\w*)|'
    r'histogram equali[sz]\w*|(?:intensity|image) normali[sz]\w*|normali[sz]ed (?:the )?(?:intensit\w+|images?)|'
    r'stitch\w*|spectral unmixing|morphological (?:opening|closing|operations?)|fill(?:ed|ing)? holes|'
    r'hole filling|erosion|dilation)\b', I)

# computational environment
ENV = re.compile(
    r'(\b(?:ana|mini)?conda\b|\bmamba\b|\bDocker\b|\bSingularity\b|\bApptainer\b|containeri[sz]ed|'
    r'container image|virtual environment|\bvenv\b|requirements\.txt|environment\.ya?ml|\bpip install|'
    r'\bGPUs?\b|\bCUDA\b|\b(?:NVIDIA|GeForce|RTX ?\d{3,4}|Tesla [A-Z]?\d+|Quadro|TITAN (?:X|Xp|V|RTX))\b|'
    r'\bWindows (?:7|10|11|XP|Server)\b|\bmacOS\b|\bMac OS\b|\bUbuntu\b|\bLinux\b|\bCentOS\b|'
    r'\b(?:Intel|AMD) (?:Core|Xeon|Ryzen|EPYC)|\b\d+ ?(?:GB|TB) (?:of )?(?:RAM|memory)|'
    r'high[- ]performance comput\w+|\bHPC\b|computing cluster|Google Colab\w*|\bApple (?:M\d|silicon))', I)

# versions of other software
_DEP_NAMES = (r'Python|MATLAB|Java|scikit-image|skimage|scikit-learn|sklearn|numpy|NumPy|scipy|SciPy|pandas|'
               r'PyTorch|torch|TensorFlow|Keras|CUDA|cuDNN|OpenCV|tifffile|aicsimageio|bioio|Bio-?Formats|'
               r'ImageJ2?|Fiji|napari|Cellpose|StarDist|CSBDeep|QuPath|CellProfiler|ilastik|Imaris|ZEN|'
               r'NIS-Elements|NIS Elements|MetaMorph|Volocity|Huygens|Arivis|Icy|TrackMate|CLIJ2?|'
               r'MorphoLibJ|Jupyter|DeepImageJ|ZeroCostDL4Mic|micro-?sam|Ilastik|OMERO|Bitplane|Aivia|'
               r'HALO|Visiopharm|Harmony|Columbus|LAS ?X|Leica Application Suite|cellSens|Elements')
DEP = re.compile(rf'\b({_DEP_NAMES})\b\s*[(\[,]?\s*(?:version|ver\.?|v\.?|release)?\s*'
                 r'(\d+\.\d+(?:\.\d+)*[a-z]?|R20\d\d[ab]?)\b', I)
DEP_R = re.compile(r'\bR (?:version |v\.? ?)?\d\.\d+(?:\.\d+)?\b|\bR(?:Studio)? \(v(?:ersion)?\.? ?\d')

# deep-learning models
DL_MODEL = [re.compile(p) for p in ba.FUNCTION['cellpose'][:3] + ba.FUNCTION['stardist'][:1]] + [
    re.compile(r'(?i)\b(vit_[bhlt]\b|micro-?sam|SAM (?:model|checkpoint)|segment anything model|'
               r'pre-?trained (?:model|network|weights)|custom(?:-| )?(?:trained )?model|'
               r'(?:model|network) (?:was |were )?(?:trained|fine-?tuned|re-?trained))')]
DL_TRAIN = re.compile(
    r'\b(?:trained|training|train|fine-?tun\w+|re-?train\w*)\b[^.;]{0,100}?\b(?:images?|annotations?|'
    r'annotated|labell?ed|ground[- ]truth|masks?|epochs?|learning rate|data ?sets?|patches|tiles|crops|'
    r'examples)\b|\b(?:\d+ epochs|learning rate|batch size|data augmentation|human-in-the-loop|'
    r'validation (?:set|split))\b', I)
DL_WEIGHTS = re.compile(
    r'\b(?:model weights?|network weights?|trained weights|(?:our|the|all) (?:re-?|fine-?tuned |custom |newly )?'
    r'trained (?:models?|networks?)|custom models?|model files?)\b[^.;]{0,120}?\b(?:are|is|have been|has been|were|was)'
    r' (?:also )?(?:made )?(?:publicly |freely |openly )?(?:available|deposited|uploaded|shared|released)\b'
    r'|\b(?:published|deposited|uploaded|shared|available|released)\b[^.;]{0,60}?\b(?:on|in|at|to|through|via) '
    r'(?:the )?(?:BioImage Model Zoo|bioimage\.io)\b', I)


def _any(sents, pred):
    for s in sents:
        if pred(s):
            return s
    return None


def _raw_images(s: str) -> bool:
    if REQUEST.search(s) or GENERIC.search(s) or not DEPOSIT.search(s):
        return False
    return bool((REPO_IMG.search(s) and IMG_DATA.search(s)) or (IMG_DATA.search(s) and REPO_GEN.search(s)))


# "Sigma" the reagent company, not a sigma parameter
_PARAM = re.compile(ba._PARAM.pattern.replace('sigma', 'sigma(?!\\s*[,)]|\\s*\\b(?:aldrich|catalog|co)\\b)'), ba._PARAM.flags)
# parameter word followed by a bound, and 'default ... parameters' with filler words
_PARAM_EXTRA = re.compile(r'(?i)\b((?<!pixel )(?<!voxel )size|area|diameter|radius|length|intensity)\b[^.;]{0,30}?'
                          r'\b(?:of|smaller than|larger than|greater than|less than|above|below|at least|at most|up to|>)\s*[\d.]+'
                          r'|\b(?:at least|at most|minimum of|maximum of)\s*[\d.]+\s*(?:pixels?|voxels?)\b'
                          r'|\b(?:set|fixed)\s+(?:to|as)\s*[\d.]+'
                          r'|\bhyperparameter\w*\b[^.;]{0,80}?\(\s*[\d.]+'
                          r'|\blearning rate\b[^.;]{0,30}?[\d.]+')
_DEFAULTS = re.compile(r'(?i)\bdefault [a-z ]{0,25}?\b(?:parameters|settings|values|options)\b')
_WEXCL = re.compile(r'\bwe (?:excluded|discarded|removed|filtered out)\b', I)


def _threshold(s: str) -> bool:
    if NONIMG.search(s) or METRIC.search(s):
        return False
    if ba._THRESH_METHOD.search(s) or THRESH_NAMED.search(s):
        return True
    if INCL.search(s) and (IMGCTX.search(s) or ANA_STRICT.search(s) or _WEXCL.search(s)):
        return True
    return bool(THRESH_VAL.search(s) and (IMGCTX.search(s) or ANA_STRICT.search(s)) and not STATS.search(s))


def _parameters(s: str) -> bool:
    if STATS.search(s) or METRIC.search(s) or NONIMG.search(s) or not (IMGCTX.search(s) or ANA_STRICT.search(s)):
        return False
    return bool(_PARAM.search(s) or _PARAM_EXTRA.search(s) or _DEFAULTS.search(s))


def _preprocessing(s: str) -> bool:
    return bool(PRE.search(s) and IMGCTX.search(s))


def _dep_versions(s: str, areg: re.Pattern) -> bool:
    for m in DEP.finditer(s):
        if not areg.fullmatch(m.group(1)):
            return True
    return bool(DEP_R.search(s))


def _dl_model(s: str) -> bool:
    return any(p.search(s) for p in DL_MODEL)


def signals(methods: list[str], article: list[str], areg: re.Pattern, tool: str) -> dict:
    """Score one paper. methods and article are lists of sentences. Returns each signal
    as True/False (None for the deep-learning signals of packages outside DL_TOOLS) and
    the first matching sentence for each signal under '<signal>_evidence'."""
    found = {
        'raw_images': _any(article, _raw_images),
        'threshold_inclusion': _any(methods, _threshold),
        'parameters': _any(methods, _parameters),
        'preprocessing': _any(methods, _preprocessing),
        'environment': _any(methods, lambda s: bool(ENV.search(s))),
        'dep_versions': _any(methods, lambda s: _dep_versions(s, areg)),
    }
    if tool in DL_TOOLS:
        found.update(dl_model=_any(methods, _dl_model),
                     dl_training=_any(methods, lambda s: bool(DL_TRAIN.search(s))),
                     dl_weights=_any(article, lambda s: bool(DL_WEIGHTS.search(s)) and not REQUEST.search(s)))
    out = {}
    for sig in SIGNALS:
        if sig not in found:
            out[sig], out[f'{sig}_evidence'] = None, None
        else:
            out[sig], out[f'{sig}_evidence'] = found[sig] is not None, found[sig]
    return out


# --------------------------------------------------------------------------
# Text
# --------------------------------------------------------------------------


def _sents(blocks):
    return [s for b in blocks for s in ba.sentences(b)]


def paper_text(pmcid: str) -> tuple[list[str], list[str]] | None:
    """(Methods sentences, whole-article sentences) from the cached XML, or None."""
    path = ba.XML_DIR / f'{pmcid}.xml'
    if not path.exists() or not path.stat().st_size:
        return None
    try:
        root = ET.fromstring(path.read_text())
    except ET.ParseError:
        return None
    ba._strip_citations(root)
    methods = [b for s in ba.methods_sections(root) for b in ba._blocks(s)]
    if not methods:
        body = root.find('.//body')
        methods = ba._blocks(body) if body is not None else []
    return _sents(methods), _sents(ba._blocks(root))


# --------------------------------------------------------------------------
# Drawing earlier years
# --------------------------------------------------------------------------


def frame_query(tool, context: str, year: int) -> str:
    return f'{build_boolean_query(tool, context, field="METHODS:")} AND OPEN_ACCESS:Y AND PUB_YEAR:{year}'


def draw(years: list[int], n: int = N, tools: list[str] | None = None) -> None:
    from census.validation.replicates import atomic_json, draw_replicates
    reg = load_registry()
    ctx = f'({reg.context_query})'
    ba.XML_DIR.mkdir(parents=True, exist_ok=True)
    for year in years:
        if year in RECEIPTS:
            continue
        for tool in tools or ba.TOOLS:
            dest = RAW / str(year) / f'{tool}.json'
            if dest.exists():
                continue
            t = reg.by_id(tool)
            frame = ba.frame_pmcids(frame_query(t, ctx, year))
            census = len(frame) < 3 * n
            parts = (draw_replicates(frame, n, seed=f'{SEED}-{year}-{tool}', census=census)
                     if frame else [[], [], []])
            areg = ba.alias_re(t.aliases)
            receipts = []
            for rep, chosen in enumerate(parts, 1):
                with ThreadPoolExecutor(max_workers=4) as ex:
                    res = list(ex.map(lambda p, a=areg, tl=tool: ba.audit_paper(p, tl, a), chosen))
                receipts.append(dict(replicate=rep, rows=res))
            atomic_json(dest, dict(tool_id=tool, year=year, frame=len(frame), cap=n, census=census,
                                   seed=f'{SEED}-{year}-{tool}', sizes=[len(p) for p in parts],
                                   receipts=receipts))
            print(f'{year} {tool}: frame {len(frame)}, sizes {[len(p) for p in parts]}', flush=True)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def wilson(k: int, n: int) -> tuple[float, float]:
    lo, hi = ba.wilson(k, n)
    return 100 * lo, 100 * hi


def _score_row(row: dict, year: int, rep: int, areg, tool: str) -> dict:
    out = dict(year=year, tool_id=tool, replicate=rep, pmcid=row['pmcid'],
               scope=row['scope'], analysed=row['scope'] != 'none')
    out.update({k: bool(row[k]) for k in OLD})
    txt = paper_text(row['pmcid']) if out['analysed'] else None
    if txt is None:
        out['analysed'] = False
        out.update({s: None for s in SIGNALS})
        return out
    out.update(signals(*txt, areg, tool))
    return out


def score_years(years: list[int] | None = None) -> pd.DataFrame:
    reg = load_registry()
    rows = []
    years = years or sorted(set(RECEIPTS) | {int(p.name) for p in RAW.glob('[12][09][0-9][0-9]') if p.is_dir()})
    for year in years:
        for path in sorted(receipt_dir(year).glob('*.json')):
            obj = json.loads(path.read_text())
            tool = obj['tool_id']
            areg = ba.alias_re(reg.by_id(tool).aliases)
            for rec in obj['receipts']:
                with ThreadPoolExecutor(max_workers=6) as ex:
                    rows.extend(ex.map(lambda r, rp=rec['replicate'], t=tool, a=areg, y=year:
                                       _score_row(r, y, rp, a, t), rec['rows']))
    return pd.DataFrame(rows)


def summarise(papers: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ok = papers[papers.analysed]
    reps, pooled = [], []
    for (year, tool), g in ok.groupby(['year', 'tool_id']):
        for sig in OLD + SIGNALS:
            col = g[sig].dropna()
            if col.empty:
                continue
            per = []
            for rep, h in g.groupby('replicate'):
                c = h[sig].dropna()
                k, n = int(c.astype(bool).sum()), len(c)
                pct = 100 * k / n if n else math.nan
                per.append(pct)
                reps.append(dict(year=year, tool_id=tool, replicate=rep, signal=sig, n=n, k=k, pct=pct))
            k, n = int(col.astype(bool).sum()), len(col)
            lo, hi = wilson(k, n)
            pooled.append(dict(year=year, tool_id=tool, signal=sig, n=n, k=k, pct=100 * k / n,
                               lo=lo, hi=hi, rep_min=min(per), rep_max=max(per)))
    return pd.DataFrame(reps), pd.DataFrame(pooled)


def score(years: list[int] | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    papers = score_years(years)
    ev = [c for c in papers.columns if c.endswith('_evidence')]
    RAW.mkdir(parents=True, exist_ok=True)
    papers[['year', 'tool_id', 'replicate', 'pmcid'] + ev].to_json(
        RAW / 'evidence.jsonl', orient='records', lines=True)
    flat = papers.drop(columns=ev)
    flat.to_csv(OUT / 'reproducibility_audit_papers.csv', index=False)
    reps, pooled = summarise(flat)
    reps.to_csv(OUT / 'reproducibility_audit_replicates.csv', index=False)
    pooled.to_csv(OUT / 'reproducibility_audit.csv', index=False, float_format='%.2f')
    for year, g in flat.groupby('year'):
        print(f'{year}: {len(g)} sampled, {int(g.analysed.sum())} analysed', flush=True)
    print('wrote', OUT)


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------

CASES = [
    # (tool, methods sentence, article sentence, expected)
    ('imagej', 'Raw images are deposited in the BioImage Archive (S-BIAD1234).', '', dict(raw_images=True)),
    ('imagej', '', 'All microscopy images are available on Zenodo (doi.org/10.5281/zenodo.123).', dict(raw_images=True)),
    ('imagej', '', 'Raw images are available from the corresponding author upon reasonable request.', dict(raw_images=False)),
    ('imagej', '', 'Sequencing data are deposited in GEO under accession GSE1234.', dict(raw_images=False)),
    ('imagej', 'Images were thresholded with the Otsu method in Fiji.', '', dict(threshold_inclusion=True)),
    ('imagej', 'Cells touching the image border were excluded from the analysis.', '', dict(threshold_inclusion=True)),
    ('imagej', 'Patients with diabetes were excluded.', '', dict(threshold_inclusion=False)),
    ('imagej', 'A p-value threshold of 0.05 was used for significance.', '', dict(threshold_inclusion=False, parameters=False)),
    ('imagej', 'Particles with a minimum size of 50 pixels were counted.', '', dict(parameters=True)),
    ('imagej', 'Images were analysed in ImageJ.', '', dict(parameters=False, preprocessing=False, threshold_inclusion=False)),
    ('imagej', 'Background was subtracted with a rolling ball radius of 50 pixels in Fiji.', '', dict(preprocessing=True, parameters=True)),
    ('imagej', 'Maximum intensity projections of the z-stacks were generated.', '', dict(preprocessing=True)),
    ('imagej', 'Bulk RNA-seq deconvolution estimated cell-type proportions.', '', dict(preprocessing=False)),
    ('imagej', 'Trial registration: NCT01234567.', '', dict(preprocessing=False)),
    ('cellpose', 'Segmentation ran on an NVIDIA RTX 3090 GPU in a conda environment.', '', dict(environment=True)),
    ('imagej', 'Samples were kept in sterile containers at 4 °C.', '', dict(environment=False)),
    ('imagej', 'Analysis used Fiji with scikit-image 0.19.3 and Python 3.10.', '', dict(dep_versions=True)),
    ('imagej', 'Images were analysed in Fiji 2.14.0.', '', dict(dep_versions=False)),
    ('imagej', 'Statistics were computed in R version 4.2.1.', '', dict(dep_versions=True)),
    ('cellpose', 'Cells were segmented with Cellpose using the cyto3 model.', '', dict(dl_model=True, dl_training=False)),
    ('cellpose', 'The model was fine-tuned on 40 manually annotated images for 200 epochs.', '', dict(dl_model=True, dl_training=True)),
    ('stardist', 'Nuclei were detected with StarDist.', '', dict(dl_model=False, dl_training=False, dl_weights=False)),
    ('stardist', '', 'The trained model weights are available on Zenodo.', dict(dl_weights=True)),
    ('napari', '', 'Trained models are available upon request.', dict(dl_weights=False)),
    ('imagej', 'Cells were segmented with a custom model.', '', dict(dl_model=None, dl_weights=None)),
    # false positives seen in the 2025 evidence before freezing
    ('imagej', 'The threshold was set 5000 for forward scatter (FSC) and 500 for the side scatter (SSC).', '', dict(threshold_inclusion=False, parameters=False)),
    ('imagej', 'We selected a minimum UMI threshold of 100 for a bin.', '', dict(threshold_inclusion=False)),
    ('imagej', 'Anti-laminin antibody (Sigma, MAB19562X, 1:200 dilution) was used for detection.', '', dict(parameters=False)),
    ('imagej', 'CD measurements were performed on a Chirascan V100 instrument.', '', dict(environment=False)),
    ('napari', '', 'Projects like DeepImageJ and its model sharing platform BioImage Model Zoo go in this direction.', dict(dl_weights=False)),
    ('napari', '', 'We published our models on BioImage.IO.', dict(dl_weights=True)),
    ('imagej', '', 'Data sets such as the ones hosted on BioImage Archive are a valuable resource.', dict(raw_images=False)),
    ('imagej', 'Unpaired t-tests compared cell diameter between 3 replicates.', '', dict(parameters=False)),
    ('cellpose', 'Cellpose was run with model = cyto, diameter = 30 and flow threshold = 0.4.', '', dict(threshold_inclusion=True, parameters=True)),
]


def run_cases() -> list[str]:
    reg = load_registry()
    fails = []
    for tool, meth, art, expect in CASES:
        areg = ba.alias_re(reg.by_id(tool).aliases)
        m = ba.sentences(meth) if meth else []
        got = signals(m, m + (ba.sentences(art) if art else []), areg, tool)
        for k, v in expect.items():
            if got[k] != v:
                fails.append(f'{tool} {k}: expected {v}, got {got[k]} :: {meth or art}')
    return fails


def selftest() -> None:
    fails = run_cases()
    for f in fails:
        print('FAIL', f)
    print(f'{len(CASES)} cases: {"all pass" if not fails else f"{len(fails)} failures"}')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['draw', 'score', 'selftest'])
    ap.add_argument('--years', default='')
    ap.add_argument('--n', type=int, default=N)
    ap.add_argument('--tools', default=','.join(ba.TOOLS))
    a = ap.parse_args()
    yrs = [int(y) for y in a.years.split(',') if y]
    if a.command == 'selftest':
        selftest()
    elif a.command == 'draw':
        draw(yrs, a.n, a.tools.split(','))
    else:
        score(yrs or None)
