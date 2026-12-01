"""Independent detrending and phase-blind, targeted BLS around the supplied period.

The reported candidate epoch is never used to detrend or locate the signal.
Known planet masks use the published Akana Murphy et al. (2023) ephemerides.
"""

from pathlib import Path
import json
import numpy as np
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.ndimage import median_filter
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output'
OUT.mkdir(exist_ok=True)
KNOWN = [(10.75101, 1758.620, 2.9 / 24), (19.6053, 1751.195, 4.3 / 24)]


def phase(t, p, e):
    return (t - e + p / 2) % p - p / 2


def sigma(y):
    return 1.4826 * np.median(np.abs(y - np.median(y)))


def read_data():
    arrays = []
    for r in json.loads((ROOT / 'data_manifest.json').read_text()):
        with fits.open(ROOT / r['file']) as h:
            d = h[1].data
            t, f, err, sap, se = [
                np.asarray(d[k], float)
                for k in ['TIME', 'PDCSAP_FLUX', 'PDCSAP_FLUX_ERR', 'SAP_FLUX', 'SAP_FLUX_ERR']
            ]
            good = (
                (d['QUALITY'] == 0)
                & np.isfinite(t)
                & np.isfinite(f)
                & np.isfinite(err)
                & (err > 0)
            )
            med = np.median(f[good])
            smed = np.nanmedian(sap[good])
            arrays.append(
                np.column_stack(
                    (
                        t[good],
                        f[good] / med,
                        err[good] / med,
                        sap[good] / smed,
                        se[good] / smed,
                        np.full(good.sum(), r['sector']),
                    )
                )
            )
    a = np.concatenate(arrays)
    return a[np.argsort(a[:, 0])]


def detrend(a):
    t, f, e, _, _, sec = a.T
    keep = np.ones(len(t), bool)
    for p, epoch, duration in KNOWN:
        keep &= np.abs(phase(t, p, epoch)) > 0.9 * duration  # conservative full window 1.8*T14
    flat = np.empty(len(t))
    # Split every >0.3-day gap; use a 1.5-day running median on an even grid.
    for ii in np.split(
        np.arange(len(t)), np.flatnonzero((np.diff(t) > 0.3) | (np.diff(sec) != 0)) + 1
    ):
        tt = t[ii]
        ff = f[ii]
        kk = keep[ii]
        if kk.sum() < 10:
            flat[ii] = ff / np.median(ff)
            continue
        grid = np.arange(tt[0], tt[-1] + 1 / 720, 1 / 720)
        interp = np.interp(grid, tt[kk], ff[kk])
        trend = median_filter(interp, size=1081, mode='nearest')
        flat[ii] = ff / np.interp(tt, grid, trend)
    # Symmetric 7-sigma rejection; does not preferentially remove shallow dips.
    for s in np.unique(sec):
        m = sec == s
        keep[m] &= np.abs(flat[m] - np.median(flat[m])) < 7 * sigma(flat[m])
    return flat, keep


def bin_data(t, f, e, sec, width=10 / 1440):
    k = np.floor((t - t.min()) / width).astype(int)
    unique, inv = np.unique(k, return_inverse=True)
    w = 1 / e**2
    sw = np.bincount(inv, weights=w)
    return (
        np.bincount(inv, weights=t * w) / sw,
        np.bincount(inv, weights=f * w) / sw,
        1 / np.sqrt(sw),
    )


def main():
    a = read_data()
    flat, keep = detrend(a)
    t, f, e, sap, se, sec = a.T
    np.savez(
        OUT / 'photometry.npz',
        t=t,
        flux=f,
        err=e,
        sap=sap,
        sap_err=se,
        sector=sec,
        flat=flat,
        keep=keep,
    )
    # Broad enough to resolve neighboring integer-cycle aliases; phase is wholly free.
    bt, bf, be = bin_data(t[keep], flat[keep], e[keep], sec[keep])
    bls = BoxLeastSquares(bt, bf, be)
    periods = np.linspace(5.80, 5.88, 6001)
    durations = np.linspace(1.5, 4.5, 13) / 24
    r = bls.power(periods, durations, oversample=15)
    j = np.argmax(r.power)
    p = float(r.period[j])
    epoch = float(r.transit_time[j])
    # Choose the first observed candidate transit, without the reported epoch.
    epoch += np.ceil((t.min() - epoch) / p) * p
    result = dict(
        period=p,
        epoch_btjd=epoch,
        duration_days=float(r.duration[j]),
        box_depth_ppm=float(r.depth[j] * 1e6),
        box_snr=float(r.depth_snr[j]),
        power=float(r.power[j]),
        n_good=len(t),
        n_after_known_mask=int(keep.sum()),
        search='targeted 5.80--5.88 d; no epoch prior; 10-minute bins for BLS only',
    )
    print(json.dumps(result, indent=2), flush=True)
    (OUT / 'search.json').write_text(json.dumps(result, indent=2))
    np.savez(
        OUT / 'bls.npz',
        period=r.period,
        power=r.power,
        depth=r.depth,
        transit_time=r.transit_time,
        duration=r.duration,
    )
    fig, axs = plt.subplots(5, 1, figsize=(12, 10), layout='constrained')
    for ax, s in zip(axs, [3, 30, 97, 107, 108]):
        m = sec == s
        ax.scatter(t[m], (flat[m] - 1) * 1e6, s=1, c='#64748b', rasterized=True)
        for n in range(
            int(np.floor((t[m].min() - epoch) / p)), int(np.ceil((t[m].max() - epoch) / p)) + 1
        ):
            tc = epoch + n * p
            if t[m].min() < tc < t[m].max():
                ax.axvline(tc, color='#d97706', alpha=0.6, lw=1)
        ax.set(xlabel='BTJD = BJD_TDB - 2457000', ylabel=f'S{s} flux (ppm)', ylim=(-2200, 2200))
    fig.suptitle(
        'Original quality-zero SPOC PDCSAP, independently detrended\nOrange lines: targeted BLS transit times'
    )
    fig.savefig(OUT / 'light_curves.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    ax.plot(r.period, r.power, color='#1d4ed8')
    ax.axvline(p, color='#d97706')
    ax.set(
        xlabel='Period (days)',
        ylabel='BLS log-likelihood power',
        title=f'Phase-blind targeted search: P = {p:.8f} d, box S/N = {r.depth_snr[j]:.1f}',
    )
    fig.savefig(OUT / 'periodogram.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
