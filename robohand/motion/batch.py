"""Run the explicitly selected recording configs, with resumable completed stages."""
import argparse
from pathlib import Path

from .pipeline import Pipeline, configure_runtime, read_json, run_stages
from .refine import run_refinement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--stages', default='segment,mesh,hand_observations,fit')
    parser.add_argument('--rerun', action='store_true')
    args = parser.parse_args()
    configure_runtime()
    manifest = read_json(args.manifest)
    stages = args.stages.split(',')
    refinement = manifest.get('refinement') if 'fit' in stages else None
    for item in manifest['sessions']:
        config = read_json(item['config'])
        if Path(config['session']).name != item['id']:
            raise ValueError(f'Session/config mismatch: {item["id"]}')
        pipeline = Pipeline(item['config'])
        try:
            run_stages(pipeline, stages, rerun=args.rerun, publish=refinement is None)
            if refinement:
                run_refinement(pipeline, refinement['run'], checkpoint=refinement.get('hand_image_checkpoint'),
                               rerun=args.rerun)
        finally:
            pipeline.close()


if __name__ == '__main__':
    main()
