"""Run a frozen phase of the C6 search-distillation study."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from jungle_nnue.c5_collection import run_receipt
from jungle_nnue.c6_labels import generate, inventory
from jungle_nnue.data.supervision_study import committed_config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path, required=True)
    parser.add_argument('phase',choices=('probe','labels','early','pipeline','train','tactics-extra','followup'))
    args=parser.parse_args()
    config=ROOT/args.config
    cfg=committed_config(ROOT,config)
    if cfg['schema']!='jungle-c6-search-distillation-v1':
        raise ValueError('invalid C6 experiment schema')
    base=ROOT/cfg['output']
    run=run_receipt(ROOT,base,cfg,config)
    if args.phase=='followup':
        from jungle_nnue.c6_followup import follow_up
        result=follow_up(ROOT,base,cfg,run,config)
        print(json.dumps(result,ensure_ascii=False))
        return 0 if result['passed'] else 2
    if args.phase=='tactics-extra':
        from jungle_nnue.c6_tactics import supplement
        result=supplement(ROOT,base,cfg)
        print(json.dumps(result,ensure_ascii=False))
        return 0 if result['passed'] else 2
    if args.phase=='early':
        from jungle_nnue.c6_evaluation import early
        result=early(ROOT,base,cfg,run)
        print(json.dumps({k:v for k,v in result.items() if k not in ('games','comparisons')},ensure_ascii=False))
        return 0 if result['passed'] else 2
    if args.phase in ('train','pipeline'):
        if args.phase=='train':
            from jungle_nnue.c6_training import train
            result=train(ROOT,base,cfg,run,config)
        else:
            from jungle_nnue.c6_pipeline import run_pipeline
            result=run_pipeline(ROOT,base,cfg,run,config)
        print(json.dumps({k:v for k,v in result.items() if k not in ('players','arms')},ensure_ascii=False))
        return 0 if result['passed'] else 2
    dataset=inventory(ROOT,base,cfg)
    report=generate(ROOT,base,cfg,run,dataset,probe=True)
    print(json.dumps({'phase':'probe',**report},ensure_ascii=False),flush=True)
    if args.phase=='labels':
        report=generate(ROOT,base,cfg,run,dataset,probe=False)
        print(json.dumps({'phase':'labels',**report},ensure_ascii=False),flush=True)
    return 0 if report['passed'] else 2


if __name__=='__main__':
    raise SystemExit(main())
