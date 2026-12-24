from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
for _path in (_REPO / "third_party" / "unilm", _REPO):
    sys.path.insert(0, str(_path))

import argparse
import os
import yaml

import torch


def main(args):
    if not args.checkpoint or not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    import models
    from tools.train import BEiT3Tokenizer, evaluate, local_rank, make_data_loader

    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    spm_path = config.get('beit3_spm', '${CKPT_ROOT}/beit3.spm')
    tokenizer = BEiT3Tokenizer(spm_path, max_length=64)

    split = args.split
    loader = make_data_loader(config[f'{split}_dataset'], tag=split)

    model = models.make(config['model']).cuda()

    ckpt = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(ckpt.get('model', ckpt), strict=False)
    if local_rank == 0:
        print(f'Loaded checkpoint: {args.checkpoint}')

    model = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=[args.local_rank],
        output_device=args.local_rank,
        find_unused_parameters=True,
        broadcast_buffers=False,
    )

    thresholds = config.get('eval_thresholds', [0.5, 0.6, 0.7, 0.8, 0.9])
    results = evaluate(loader, model, tokenizer, thresholds)

    if local_rank == 0:
        print('\n' + '=' * 60)
        print(f'Evaluation Results on {split} split:')
        print('=' * 60)
        for k, v in results.items():
            print(f'  {k}: {v:.4f}')
        print('=' * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/evisam3/rrsisd-evf-sam3.yaml')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--split', default='test', choices=['val', 'test'])
    parser.add_argument('--local-rank', type=int, default=0)
    args = parser.parse_args()

    if 'LOCAL_RANK' in os.environ:
        args.local_rank = int(os.environ['LOCAL_RANK'])

    main(args)
