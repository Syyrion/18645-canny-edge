"""Run from the repo root. Python schedules runs and summarizes C++ timings only."""
import argparse
import csv
import datetime
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
from collections import defaultdict
from statistics import median


def numbers(value):
    result = [int(x) for x in value.split(',')]
    if len(result) != len(set(result)) or min(result) < 0:
        raise argparse.ArgumentTypeError('expected distinct nonnegative integers')
    return result


def read_times(file):
    groups = defaultdict(list)
    with file.open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['image'] == 'image':
                continue
            key = (int(row['threads']), Path(row['image']).name, row['width'], row['height'])
            for field, value in row.items():
                if (field == 'ms' or field.endswith('_ms')) and value != 'NA':
                    groups[key, row['implementation'], field].append(float(value))
    return {key: median(times) for key, times in groups.items()}


def summarize(out, opts):
    data = read_times(out / 'trials.tsv')
    old = read_times(opts.baseline) if opts.baseline else {}
    with (out / 'summary.tsv').open('w') as f:
        for t in opts.threads:
            keys = [k for k, method, field in data
                    if k[0] == t and method == 'ours' and field == 'ms']
            cols = {'threads': t, 'images': len(keys)}
            ours = [data[k, 'ours', 'ms'] for k in keys]
            cols['ours_ms'] = median(ours)
            if opts.stages:
                for stage in ('gradient_ms', 'nonmax_ms', 'hysteresis_ms', 'output_ms'):
                    cols[stage] = median(data[k, 'ours', stage] for k in keys)
            if not opts.ours_only:
                for method in ('opencv-matched', 'opencv-canny'):
                    other = [data[k, method, 'ms'] for k in keys]
                    cols[method + '_ms'] = median(other)
                    cols[method + '_over_ours'] = median(b/a for a, b in zip(ours, other))
            if opts.baseline:
                ratios = [old[k, 'ours', 'ms']/a for k, a in zip(keys, ours)
                          if (k, 'ours', 'ms') in old]
                cols['paired_images'] = len(ratios)
                cols['old_over_new'] = median(ratios) if ratios else 'NA'
            if t == opts.threads[0]:
                print(*cols, sep='\t', file=f)
            print(*(format(x, '.4f') if isinstance(x, float) else x for x in cols.values()),
                  sep='\t', file=f)
    print((out / 'summary.tsv').read_text(), end='')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path('build/div2k/DIV2K_valid_HR'),
                   help='DIV2K validation directory')
    p.add_argument('--step', type=int, default=5, help='sample IDs 801..900, use 1 for all')
    p.add_argument('--limit', type=int, help='maximum number of images')
    p.add_argument('--threads', type=numbers, default='1,2,4,8,10', help='thread counts')
    p.add_argument('--cpus', type=numbers, default='0,2,4,6,8,10,12,14,16,18',
                   help='use first N CPUs for N threads')
    p.add_argument('--trials', type=int, default=11, help='timed trials per method')
    p.add_argument('--stages', action='store_true', help='record stage times in addition to totals')
    p.add_argument('--ours-only', action='store_true', help='skip timing OpenCV, still check correctness')
    p.add_argument('--baseline', type=Path, help='earlier trials TSV for paired speedups')
    p.add_argument('--out', type=Path, help='new results directory, defaults to timestamp under results/')
    p.add_argument('images', nargs='*', type=Path, help='explicit files instead of DIV2K sampling')
    a = p.parse_args()
    if min(a.threads + [a.step, a.trials]) < 1 or (a.limit is not None and a.limit < 1):
        p.error('threads, step, trials and limit must be positive')
    if max(a.threads) > len(a.cpus):
        p.error('supply enough CPUs for the largest thread count')
    if a.baseline and not a.baseline.is_file():
        p.error('missing baseline ' + str(a.baseline))
    images = (a.images or [a.dataset / ('%04d.png' % i) for i in range(801, 901, a.step)])[:a.limit]
    if len({im.name for im in images}) != len(images):
        p.error('image basenames must be unique')
    for im in images:
        if not im.is_file():
            p.error('missing image ' + str(im))
    out = a.out or Path('results') / datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    print('Saving results in', out, flush=True)
    env = dict(os.environ, OMP_DYNAMIC='FALSE', OMP_PLACES='cores', OMP_PROC_BIND='close')
    with (out / 'info.txt').open('w') as log, (out / 'trials.tsv').open('w') as raw:
        print(platform.node(), vars(a), file=log)
        print('OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close', file=log)
        print(subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip(), file=log)
        for im in images:
            print(hashlib.sha256(im.read_bytes()).hexdigest(), im, file=log)
        for t in a.threads:
            cpus = ','.join(map(str, a.cpus[:t]))
            cmd = ['taskset', '-c', cpus, './build/benchmark_canny', str(t), str(a.trials)]
            if a.stages:
                cmd.append('--stages')
            if a.ours_only:
                cmd.append('--ours-only')
            print('threads={} cpus={}'.format(t, cpus), flush=True)
            print(' '.join(cmd), file=log, flush=True)
            count = 0
            with subprocess.Popen(cmd + list(map(str, images)), stdout=subprocess.PIPE,
                                  stderr=log, universal_newlines=True,
                                  env=dict(env, OMP_NUM_THREADS=str(t))) as proc:
                for line in proc.stdout:
                    if line.startswith('image\t'):
                        if t != a.threads[0]:
                            continue
                    else:
                        count += 1
                    raw.write(line)
                raw.flush()
            if proc.returncode or count != len(images) * a.trials * (1 if a.ours_only else 3):
                sys.exit('Benchmark failed or incomplete. See ' + str(out / 'info.txt'))
    summarize(out, a)


if __name__ == '__main__':
    main()
