"""Command-line entry point for the headless VGGT-Omega replay pipeline."""

import argparse
from pathlib import Path

from .recording import DEMO_TAKES, extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)

    sync = commands.add_parser('extract', help='select and extract synchronized RGB-D frames')
    sync.add_argument('recordings', type=Path, help='directory containing task/take recording folders')
    sync.add_argument('output', type=Path)
    sync.add_argument('--fps', type=float, default=5)
    sync.add_argument('--take', action='append', help='relative task/take path, repeat once per task')

    inference = commands.add_parser('estimate', help='estimate all seven camera poses with VGGT-Omega')
    inference.add_argument('frames', type=Path)
    inference.add_argument('output', type=Path)
    inference.add_argument('--source', type=Path, required=True, help='official VGGT-Omega Git checkout')
    inference.add_argument('--checkpoint', type=Path, required=True, help='VGGT-Omega 1B-512 checkpoint')
    inference.add_argument('--samples', type=int, default=5, help='inference frames per take')
    inference.add_argument('--device', default='cuda')

    registration = commands.add_parser('align', help='align the poses to the D405 board coordinates')
    registration.add_argument('frames', type=Path)
    registration.add_argument('predictions', type=Path)
    registration.add_argument('output', type=Path)
    registration.add_argument('--charuco', type=Path, help='optional directory of high-resolution frame_* captures')

    build = commands.add_parser('export', help='render WebM clips and a static 3D replay')
    build.add_argument('frames', type=Path)
    build.add_argument('poses', type=Path)
    build.add_argument('output', type=Path)
    build.add_argument('--stride', type=int, default=5, help='D405 pixel subsampling step')

    args = parser.parse_args()
    if args.command == 'extract':
        extract(args.recordings, args.output, args.fps, args.take or DEMO_TAKES)
    elif args.command == 'estimate':
        from .estimate import estimate
        estimate(args.frames, args.output, args.source, args.checkpoint, args.samples, args.device)
    elif args.command == 'align':
        from .registration import align
        align(args.frames, args.predictions, args.charuco, args.output)
    else:
        from .export import export
        export(args.frames, args.poses, args.output, args.stride)


if __name__ == '__main__':
    main()
