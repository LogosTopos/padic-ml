"""Run the same cubic fit on random pairs and on Cartesian batches."""
import argparse
import time
import numpy as np

from experiments.valuation.cubic import Cubic, prepare, fit


def trial(seed, d, width, grid, digits=5, pad=6, corrupt=False):
    rng = np.random.default_rng(seed)
    q = 3**digits
    v = rng.integers(q, size=width)
    teacher = Cubic(v, rng.integers(q, size=(width, d-1)), digits)
    n = d+pad if grid else d*width+pad
    x = rng.integers(q, size=(n, d))
    g = rng.integers(q, size=(width+pad if grid else n, width))
    y = teacher.predict(x, g, q, grid)
    if corrupt:
        y.flat[0] += 1
    start = time.perf_counter()
    decoder = prepare(x, g, grid)
    mid = time.perf_counter()
    net = fit(x, g, y, digits, decoder)
    end = time.perf_counter()
    base = fit(x, g, y, digits, decoder, adaptive=False)
    xt = rng.integers(q, size=(128, d))
    gt = rng.integers(q, size=(128, width))
    expected = teacher.predict(xt, gt, q)
    adaptive = np.array_equal(net.predict(xt, gt, q), expected)
    uniform = np.array_equal(base.predict(xt, gt, q), expected)
    return (decoder is not None, adaptive, uniform, net.depth, mid-start, end-mid)


def report(trials, start, d, width, grid, corrupt=False):
    runs = np.array([trial(start+i, d, width, grid, corrupt=corrupt) for i in range(trials)])
    counts = runs[:, :3].sum(axis=0).astype(int)
    med_ms = np.median(runs[runs[:, 0] > 0, 4:], axis=0)*1000
    mode = 'grid' if grid else 'pairs'
    print(mode, 'corrupt' if corrupt else 'clean', d, width, *counts,
          f'{med_ms[0]:.3f} {med_ms[1]:.3f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=32)
    parser.add_argument('--start', type=int, default=73000)
    args = parser.parse_args()
    print('mode data d width full_rank delayed uniform prepare_ms fit_ms')
    for d, width in [(4, 2), (8, 4), (16, 8), (32, 8)]:
        report(args.trials, args.start, d, width, False)
    for d, width in [(32, 8), (64, 32), (128, 64), (256, 128)]:
        report(args.trials, args.start, d, width, True)
    report(args.trials, args.start, 8, 4, False, True)
