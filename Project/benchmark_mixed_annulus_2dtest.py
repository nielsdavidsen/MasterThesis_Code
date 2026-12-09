"""Time setup and simulation steps for mixed_annulus_2dtest.py."""

import argparse
import json
import os
import sys
import time

import numpy


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = os.path.dirname(os.path.abspath(__file__))


def timed(fn, name, acc):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            acc[name] = acc.get(name, 0.0) + time.perf_counter() - t0
    return wrapper


def save_timing_plot(per_step, args, setup_total, setup_greens, initial_cells, final_cells, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    arrays = {name: numpy.asarray(values) for name, values in per_step.items()}
    categories = [
        (0, 'Whole simulator step', arrays['step_total'], '#343a40'),
        (1, 'Biophysics.step()', arrays['biophysics'], '#2a78d6'),
        (2, 'within biophysics: set_cells()', arrays['biophysics_set_cells'], '#5b9be6'),
        (1, 'Regulation.step()', arrays['regulation'], '#59636e'),
        (1, 'Integrator.step()', arrays['integrator_total'], '#845ec2'),
        (2, 'within integrator: convolution', arrays['convolution'], '#eb6834'),
        (2, 'within integrator: transportRates()', arrays['transport_rates'], '#eda100'),
        (2, 'within integrator: dydt()', arrays['cell_kernels'], '#1baf7a'),
        (2, 'within integrator: diluteSpecies()', arrays['species_dilution'], '#e87ba4'),
    ]
    medians = [(depth, label, float(numpy.median(values)) * 1e3, color)
               for depth, label, values, color in categories]

    fig, ax = plt.subplots(figsize=(10, 5.2), constrained_layout=True)
    for row, (depth, label, width, color) in enumerate(medians):
        ax.barh(row, width, color=color, height=0.65)
        ax.text(width + max(width * 0.015, 0.05), row, f'{width:.2f} ms',
                va='center', fontsize=8)
    labels = ['  ' * depth + label for depth, label, width, color in medians]
    ax.set_yticks(range(len(medians)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(item[2] for item in medians) * 1.2)
    ax.set_xlabel('Median wall-clock time per step (ms)')
    ax.grid(axis='x', color='#e4e3df', linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title('Indented bars are timed subparts of their nearest parent bar',
                 fontsize=9)
    fig.suptitle(f'Mixed annulus benchmark: {initial_cells} -> {final_cells} cells, '
                 f'dt = {args.dt:g} h\nSetup {setup_total:.2f} s '
                 f'(Green function {setup_greens:.3f} s)\n'
                 , fontsize=10)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def simulator(args):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    if PROJECT not in sys.path:
        sys.path.insert(0, PROJECT)

    if args.max_cells is not None:
        os.environ['MAX_CELLS'] = str(args.max_cells)
    for item in args.param:
        name, sep, value = item.partition('=')
        if not sep or not name:
            raise ValueError('--param must be NAME=VALUE, got %r' % item)
        os.environ[name] = value

    from CellModeller.Simulator import Simulator
    return Simulator('mixed_annulus_2dtest', args.dt,
                     clPlatformNum=args.platform, clDeviceNum=args.device)


def benchmark(args):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import CellModeller.Integration.CLCrankNicIntegrator as integ_mod

    acc = {}
    cls = integ_mod.CLCrankNicIntegrator
    original_greens = cls.computeGreensFunc
    cls.computeGreensFunc = timed(original_greens, 'setup_greens', acc)
    try:
        t0 = time.perf_counter()
        sim = simulator(args)
        setup_total = time.perf_counter() - t0
    finally:
        cls.computeGreensFunc = original_greens
    setup_greens = acc.get('setup_greens', 0.0)

    integ = sim.integ
    patches = []

    def patch(obj, name, timing_name):
        original = getattr(obj, name)
        setattr(obj, name, timed(original, timing_name, acc))
        patches.append((obj, name, original))

    patch(integ_mod, 'convolve', 'convolution')
    patch(integ.signalling, 'transportRates', 'transport_rates')
    patch(integ, 'dydt', 'cell_kernels')
    patch(integ, 'diluteSpecies', 'species_dilution')
    patch(integ, 'step', 'integrator_total')
    patch(sim.reg, 'step', 'regulation')
    patch(sim.phys, 'set_cells', 'biophysics_set_cells')
    patch(sim.phys, 'step', 'biophysics')

    parts = [
        'regulation',
        'biophysics_set_cells',
        'biophysics',
        'convolution',
        'transport_rates',
        'cell_kernels',
        'species_dilution',
        'integrator_total',
    ]
    per_step = {name: [] for name in parts + ['step_total', 'cells']}
    try:
        for n in range(args.warmup + args.steps):
            acc.clear()
            cell_count = len(sim.cellStates)
            t0 = time.perf_counter()
            sim.step()
            step_total = time.perf_counter() - t0
            if n >= args.warmup:
                for name in parts:
                    per_step[name].append(acc.get(name, 0.0))
                per_step['step_total'].append(step_total)
                per_step['cells'].append(cell_count)
    finally:
        for obj, name, original in reversed(patches):
            setattr(obj, name, original)

    model = sim.module
    model_parameters = {}
    for name in (
        'N_CELLS', 'N_RES', 'S_R', 'R_INNER', 'R_OUTER', 'Diff_A',
        'ANTIBIOTIC', 'k_deg_eff', 'max_cells', 'grid_dim', 'grid_size',
        'dt',
    ):
        if hasattr(model, name):
            value = getattr(model, name)
            if isinstance(value, tuple):
                value = list(value)
            if isinstance(value, numpy.generic):
                value = value.item()
            model_parameters[name] = value

    out = {
        'parameters': model_parameters,
        'dt': args.dt,
        'steps': args.steps,
        'warmup': args.warmup,
        'initial_cells_after_warmup': per_step['cells'][0],
        'final_cells': len(sim.cellStates),
        'setup_total': setup_total,
        'setup_greens': setup_greens,
        'per_step_seconds': {
            name: values for name, values in per_step.items() if name != 'cells'
        },
        'cells_per_step': per_step['cells'],
    }

    output_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(output_dir, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)

    plot_path = os.path.splitext(os.path.abspath(args.out))[0] + '.png'
    save_timing_plot(per_step, args, setup_total, setup_greens,
                     out['initial_cells_after_warmup'], out['final_cells'], plot_path)

    medians = {
        name: float(numpy.median(values)) * 1e3
        for name, values in per_step.items()
        if name != 'cells'
    }
    print('grid %s, cells %d -> %d: setup %.2f s (Green\'s %.2f s), '
          'median step %.2f ms (biophysics %.2f ms, integrator %.2f ms)'
          % (sim.sig.gridDim[1:], out['initial_cells_after_warmup'], out['final_cells'],
             setup_total, out['setup_greens'], medians['step_total'],
             medians['biophysics'], medians['integrator_total']))
    print('Wrote benchmark timings to %s' % args.out)
    print('Saved timing bar plot to %s' % plot_path)


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark setup and per-step timings for mixed_annulus_2dtest.py')
    parser.add_argument('--dt', type=float, default=0.0005, help='time step in h (default: 0.0005)')
    parser.add_argument('--steps', type=int, default=200, help='timed steps (default: 200)')
    parser.add_argument('--warmup', type=int, default=10, help='untimed warmup steps (default: 10)')
    parser.add_argument('--max-cells', type=int, default=None,
                        help='override MAX_CELLS (otherwise use the model default)')
    parser.add_argument('--param', action='append', default=[], metavar='NAME=VALUE',
                        help='model environment parameter; may be repeated')
    parser.add_argument('--out', required=True, help='output JSON file')
    parser.add_argument('--platform', type=int, default=0, help='OpenCL platform number')
    parser.add_argument('--device', type=int, default=0, help='OpenCL device number')
    args = parser.parse_args()

    if args.dt <= 0:
        parser.error('--dt must be positive')
    if args.steps < 1:
        parser.error('--steps must be at least 1')
    if args.warmup < 0:
        parser.error('--warmup must be non-negative')
    if args.max_cells is not None and args.max_cells < 1:
        parser.error('--max-cells must be positive')

    benchmark(args)


if __name__ == '__main__':
    main()
