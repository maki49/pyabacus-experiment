"""Compare closed-shell water TDA roots or force components against a serial reference."""

import argparse
import os
from pathlib import Path

import numpy as np

from lr.parallel import get_comm


def calculate(args, comm):
    if args.task == 'tda':
        from lr.hybrid_tda import WaterTDA
        model = WaterTDA(args.repo, args.work, args.libxc, nvirt=args.nvirt,
                         device=args.device, comm=comm, distributed=args.distributed, exchange_device=args.exchange_device)
        roots, amplitudes, residuals = model.solve(args.nroots)
        # For these isolated water roots the overall sign of each eigenvector is arbitrary.
        return dict(energies=roots, amplitudes=amplitudes, residual=residuals)
    if args.task == 'hse-force':
        from lr.hse_force import force_components
        result = force_components(args.repo, args.work, args.libxc, nvirt=args.nvirt, nroots=args.nroots,
                                  device=args.device, comm=comm, distributed=args.distributed, exchange_device=args.exchange_device)
    else:
        if args.device != 'cpu':
            raise ValueError('The LDA force workflow uses the CPU Gint context')
        from lr.lda_force import force_components
        result = force_components(args.repo, args.work, args.libxc, comm=comm, distributed=args.distributed)
    return dict(energies=result.energies, residual=result.z_residuals, ground=result.ground_force,
                excitation=result.excitation_force, total=result.total_force, **result.excitation_terms)


def compare(values, path):
    differences = {}
    with np.load(path, allow_pickle=False) as reference:
        if set(reference.files) != set(values):
            raise ValueError('Reference observables do not match this calculation')
        for name, value in values.items():
            baseline = reference[name]
            if baseline.shape != value.shape:
                raise ValueError(f'{name} shape differs: {baseline.shape} vs {value.shape}')
            if name == 'amplitudes':
                # Per-state comparison for the nondegenerate H2O roots.
                value = value.reshape(len(value), -1)
                baseline = baseline.reshape(len(value), -1)
                overlaps = np.einsum('ij,ij->i', value, baseline)
                value = value * np.where(overlaps >= 0, 1., -1.)[:, None]
            limit = 1e-9 if name in ('energies', 'residual') else 1e-7
            if name == 'residual':
                np.testing.assert_allclose(value, 0., rtol=0., atol=limit)
            np.testing.assert_allclose(value, baseline, rtol=0., atol=limit, err_msg=name)
            differences[name] = np.max(np.abs(value-baseline))
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('tda', 'lda-force', 'hse-force'))
    parser.add_argument('repo', type=Path)
    parser.add_argument('work', type=Path)
    parser.add_argument('--nvirt', type=int)
    parser.add_argument('--nroots', type=int)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--libxc', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write-reference', type=Path, help='create a serial, single-thread reference file')
    mode.add_argument('--reference', type=Path, help='compare every rank with this .npz reference')
    parser.add_argument("--exchange-device", choices=("cpu", "cuda"), help="LibRI backend (defaults to --device)")
    parser.add_argument("--distributed", action="store_true")
    args = parser.parse_args()
    if args.task == 'lda-force':
        if args.nvirt is not None or args.nroots is not None:
            parser.error('lda-force takes its active window and lr_nstates from the supplied ABACUS run')
    elif args.nroots is None:
        args.nroots = 2
    comm = get_comm()
    threads = os.environ.get('OMP_NUM_THREADS', 'unset')
    if args.write_reference and (comm.size != 1 or threads != '1'):
        parser.error('write the reference with one rank and OMP_NUM_THREADS=1')
    values = calculate(args, comm)
    if args.write_reference:
        with args.write_reference.open('xb') as stream:
            np.savez(stream, **values)
        print(f'Wrote {args.task} reference to {args.write_reference}')
        return
    # Every rank must receive the same observables; an erroneous worker cannot silently pass.
    try:
        errors = compare(values, args.reference)
        status = None
    except (OSError, ValueError, AssertionError) as error:
        errors, status = {}, f'rank {comm.rank}: {error}'
    reports = comm.allgather((status, errors)) if comm.size > 1 else [(status, errors)]
    for status, _ in reports:
        if status is not None:
            raise AssertionError(status)
    if comm.rank == 0:
        print(f'{args.task} {args.device}, MPI ranks={comm.size}, OMP_NUM_THREADS={threads}')
        for name in values:
            worst = max(report[name] for _, report in reports)
            print(f'{name:<22} {worst:.3e}')


if __name__ == '__main__':
    main()
