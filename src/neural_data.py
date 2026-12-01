"""Rebuild the folded views a network reads at the committed blind-search ephemerides."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import pandas as pd

from config import GLOBAL_BINS, LOCAL_BINS, SEARCH_SECTORS
from src import candidates, inject, survey, tess
from src.features import DIAGNOSTIC_NUMBERS, diagnostic_views, flatten, views

# `views` (global, local, secondary), then `diagnostic_views` (odd, even, centroid column
# and row, numbers).
WIDTH = GLOBAL_BINS + 6 * LOCAL_BINS + DIAGNOSTIC_NUMBERS

TOI_266_TIC = 164767175
TOI_266_PERIOD = 5.83924
INJECTION_FIELDS = ('period', 'epoch', 'ratio', 'impact', 'density')


def read_signals(signals_path):
    """The search signals, each with its `row` in the file and the signals masked before it."""
    signals = candidates.read_signals(signals_path)
    signals['row'] = np.arange(len(signals))
    signals['earlier'] = earlier_signals(signals)
    return signals


def ranking_rows(signals_path):
    """The signals the real-signal model learns from, and the detections it ranks."""
    signals = read_signals(signals_path)
    ranked = signals[signals['sample'].isin(['hosts', 'field']) & ~signals.inverted]
    return candidates.real_training(signals), ranked.reset_index(drop=True)


def comparison_rows(signals_path):
    signals = read_signals(signals_path)
    training = candidates.real_training(signals)
    target = toi_266_signal(signals)
    if len(target) != 1:
        raise ValueError(f'Expected one ungated TOI-266 candidate, found {len(target)}')
    return training, target


def toi_266_signal(signals):
    """The uncatalogued TOI-266 detection on the unmasked, uninverted host-star search."""
    return signals[(signals.tic == TOI_266_TIC) & (signals['sample'] == 'hosts')
                   & ~signals.inverted & (signals.catalogue == '')
                   & np.isclose(signals.period, TOI_266_PERIOD, rtol=0, atol=0.0001)]


def earlier_signals(signals):
    """Per detection, the signals the search had found on the star before it, which it
    masked. Only the matching detection of a fake planet was kept, so those have none."""
    plain = signals[~signals['sample'].str.startswith('injected')]
    later = plain[plain['rank'] > 1]
    keys = ['sample', 'inverted', 'tic']
    first = plain.merge(later[keys].drop_duplicates(), on=keys).sort_values('rank')
    found = defaultdict(list)
    for *key, rank, period, epoch, hours in first[
            keys + ['rank', 'period', 'epoch', 'duration_hours']].itertuples(index=False):
        found[tuple(key)].append((rank, (period, epoch, hours / 24)))
    out = pd.Series([()] * len(signals), index=signals.index, dtype=object)
    for index, *key, rank in later[keys + ['rank']].itertuples():
        out[index] = tuple(signal for r, signal in found[tuple(key)] if r < rank)
    return out


def is_field(sample):
    return sample.endswith('field')


def star_groups(rows):
    columns = ['sample', 'inverted', 'sectors_used', 'earlier', 'period', 'epoch',
               'duration_hours']
    columns.extend('injected_' + key for key in INJECTION_FIELDS)
    groups = defaultdict(list)
    for index, (tic, sample, *parameters) in enumerate(
            rows[['tic', *columns]].itertuples(index=False, name=None)):
        groups[is_field(sample), tic].append((index, sample, *parameters))
    return groups


def fetch_share(job):
    targets, stamps, folder, workers = job
    tess.fetch_all(targets, stamps, folder, workers=workers, log=lambda *_: None)


def fetch_light_curves(groups, tois, stamps, cache, workers, processes=1, log=print):
    """Fetch only the stars used in the comparison, honoring the search sector inputs.

    Reading the files is what limits one process, so `processes` of them share the stars,
    each with `workers` download threads.
    """
    hosts = tess.toi_sectors(tois)
    fields = {tic for field, tic in groups if field}
    field_sectors = defaultdict(list)
    if fields:
        sectors = SEARCH_SECTORS
        with ThreadPoolExecutor(len(sectors)) as pool:
            for sector, tics in zip(sectors, pool.map(tess.sector_targets, sectors)):
                for tic in fields.intersection(tics):
                    field_sectors[tic].append(sector)
    host_jobs = {tic: hosts[tic] for field, tic in groups if not field}
    missing = fields - field_sectors.keys()
    if missing:
        raise ValueError(f'{len(missing)} field stars absent from search sector manifests')
    start = perf_counter()
    for targets, folder in ((host_jobs, cache), (field_sectors, cache / 'field')):
        folder.mkdir(parents=True, exist_ok=True)
        for _ in range(3):  # stars a network error skipped are tried again
            left = {tic: s for tic, s in targets.items() if not (folder / f'{tic}.npz').exists()}
            if not left:
                break
            log(f'Fetching {len(left)} of {len(targets)} stars into {folder}')
            tics = sorted(left)
            shares = [({tic: left[tic] for tic in tics[i::processes]}, stamps, folder, workers)
                      for i in range(processes)]
            with ProcessPoolExecutor(processes) as pool:
                list(pool.map(fetch_share, shares))
    log(f'Light-curve download/cache lookup: {perf_counter() - start:.1f}s')


def fold_detection(target, sample, inverted, ephemeris, injection, masked):
    if inverted:
        target = dict(target, flux=(2 - target['flux']).astype(np.float32))
    if sample.startswith('injected '):
        target = inject.inject(target, dict(zip(INJECTION_FIELDS, injection)))
    lc = flatten(target, [ephemeris, *masked])
    if not len(lc['time']):
        raise ValueError('No detrendable flux')
    return np.concatenate([views(lc['time'], lc['flux'], *ephemeris),
                           diagnostic_views(lc, *ephemeris)])


def fold_star(job):
    folder, tic, rows, known = job
    target = tess.load_target(folder, tic)
    if target is None:
        raise ValueError(f'TIC {tic} has no cached light curve in {folder}')
    sector_count = len(np.unique(target['sector']))
    output = []
    for index, sample, inverted, sectors, earlier, period, epoch, duration, *planet in rows:
        if sectors != sector_count:
            raise ValueError(f'TIC {tic}: expected {sectors:g} sectors, got {sector_count}')
        ephemeris = (period, epoch, duration / 24)
        # As in the search: catalogued signals are masked except where it looks for them.
        masked = [*(known if sample != 'recovery' else ()), *earlier]
        curve = fold_detection(target, sample, inverted, ephemeris, planet, masked)
        output.append((index, curve))
    return output


def prepare_views(training, candidate, signals, catalogue, sectors, cache,
                  workers=16, processes=4, log=print, name='neural_search_inputs.npz'):
    """Network inputs (WIDTH each) in the order of the GB training table, then of
    `candidate` (TOI-266 for the comparison). `name` is the file in `cache` that keeps them."""
    key = '.'.join(sha256(path.read_bytes()).hexdigest() for path in (signals, catalogue, sectors))
    saved = cache / name
    shape = (len(training) + len(candidate), WIDTH)
    if saved.exists():
        with np.load(saved) as data:
            if data['key'].item() == key and data['views'].shape == shape:
                log(f'Reusing {saved}')
                return data['views']
    groups = star_groups(pd.concat([training, candidate], ignore_index=True))
    tois = tess.tidy_tois(pd.read_csv(catalogue))
    stamps = {int(k): tuple(v) for k, v in json.loads(sectors.read_text()).items()}
    fetch_light_curves(groups, tois, stamps, cache, workers, processes, log)
    known, _ = survey.toi_inputs(tois)
    jobs = ((cache / 'field' if field else cache, tic, rows, known.get(tic, ()))
            for (field, tic), rows in groups.items())
    start = perf_counter()
    matrix = np.empty(shape, dtype=np.float32)
    with ProcessPoolExecutor(processes) as pool:
        for i, rows in enumerate(pool.map(fold_star, jobs, chunksize=32), 1):
            for index, curve in rows:
                matrix[index] = curve
            if i % 2000 == 0:
                log(f'Folded {i}/{len(groups)} stars')
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite network input')
    np.savez_compressed(saved, key=key, views=matrix)
    log(f'Folded {len(matrix)} detections: {perf_counter() - start:.1f}s')
    return matrix
