"""Paired EF test: same EchoNet clip and missing mask for baseline and Mamba."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torchvision.models.video import r2plus1d_18
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'dynamic-master')]
import echonet
from src.mamba_ef import MambaEF
from src.missing_frames import make_mask


def metrics(y, p, complete=None):
    y, p = np.asarray(y), np.asarray(p)
    error = p-y
    mse = mean_squared_error(y, p)
    result = dict(n=len(y), mae=mean_absolute_error(y, p), mse=mse,
                  rmse=np.sqrt(mse), r2=r2_score(y, p),
                  mape=100*np.mean(np.abs(error/y)) if np.all(y != 0) else None,
                  pearson=np.corrcoef(y, p)[0, 1], bias=error.mean())
    if complete is not None:
        result['prediction_shift'] = np.abs(p-np.asarray(complete)).mean()
    return {k: (float(v) if v is not None else None) for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=str(ROOT/'EchoNet-Dynamic'))
    parser.add_argument('--baseline', default=str(ROOT/'echonet_ef_full/best.pt'))
    parser.add_argument('--mamba', default=str(ROOT/'outputs/mamba_full/best.pt'))
    parser.add_argument('--output', default=str(ROOT/'outputs/paired_test'))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int, help='Smoke check only')
    args = parser.parse_args()
    device = torch.device(args.device)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    baseline_ckpt = torch.load(args.baseline, map_location='cpu', weights_only=False)
    mamba_ckpt = torch.load(args.mamba, map_location='cpu', weights_only=False)
    if baseline_ckpt['frames'] != 32 or baseline_ckpt['period'] != 2:
        raise ValueError('Expected 32-frame stride-2 baseline')
    torch.manual_seed(0)
    base = r2plus1d_18(weights=None)
    base.fc = torch.nn.Linear(base.fc.in_features, 1)
    base.load_state_dict({k.removeprefix('module.'): v for k,v in baseline_ckpt['state_dict'].items()})
    base.to(device).eval()
    # Baseline checkpoint lacks normalization values; recreate its official
    # TRAIN-split estimator with the same seed, as in evaluate_baseline.py.
    np.random.seed(0)
    base_mean, base_std = echonet.utils.get_mean_and_std(
        echonet.datasets.Echo(root=args.data, split='train'))
    mamba = MambaEF(pretrained=False,
                    identity_unit_gap=mamba_ckpt.get('config', {}).get('identity_unit_gap', False)).to(device)
    mamba.load_state_dict(mamba_ckpt['model'])
    mamba.eval()
    mamba_mean, mamba_std = mamba_ckpt['mean'], mamba_ckpt['std']
    def norm(x, mean, std):
        return (x - torch.as_tensor(mean, device=x.device)[None,:,None,None,None]) / torch.as_tensor(std, device=x.device)[None,:,None,None,None]
    ds = echonet.datasets.Echo(root=args.data, split='test', target_type='EF',
                               length=32, period=2, clips=1, mean=0., std=1.)
    count = min(args.limit, len(ds)) if args.limit else len(ds)
    conditions = [('complete', 0.)] + [(pattern, ratio) for pattern in ('random','block') for ratio in (.1,.25,.5,.75)]
    (out/'config.json').write_text(json.dumps(dict(vars(args), n=count,
        baseline_epoch=baseline_ckpt['epoch']+1, mamba_epoch=mamba_ckpt['epoch'],
        baseline_mean=np.asarray(base_mean).tolist(), baseline_std=np.asarray(base_std).tolist(),
        mamba_mean=np.asarray(mamba_mean).tolist(), mamba_std=np.asarray(mamba_std).tolist(),
        protocol='one fixed random 32-frame stride-2 clip per test video; removal'), indent=2))
    raw = {model: {c: [] for c in conditions} for model in ('baseline','mamba')}
    truth = []
    with open(out/'predictions.csv', 'w', newline='') as file, open(out/'masks.jsonl','w') as masks_file:
        writer = csv.writer(file)
        writer.writerow(['filename','clip_seed','model','pattern','ratio','true_ef','predicted_ef'])
        with torch.inference_mode():
            for i in tqdm(range(count), desc='Paired TEST videos', mininterval=5):
                clip_seed = args.seed+i
                np.random.seed(clip_seed)
                clip, ef = ds[i]
                name = ds.fnames[i]
                truth.append(float(ef))
                video = torch.from_numpy(clip).unsqueeze(0).to(device)
                for pattern, ratio in conditions:
                    mask = (torch.ones(32, dtype=torch.bool) if pattern == 'complete' else
                            make_mask(32, ratio, pattern, clip_seed + int(ratio*1000) + (10000 if pattern=='block' else 0)))
                    indices = mask.nonzero().flatten().to(device)
                    missing = video.index_select(2, indices)
                    masks_file.write(json.dumps(dict(filename=name, clip_seed=clip_seed, pattern=pattern,
                                                     ratio=ratio, observed_indices=indices.cpu().tolist()))+'\n')
                    # Removal is identical for both. Mamba also sees elapsed
                    # positions, which are part of its gap-aware innovation.
                    predictions = {
                        'baseline': base(norm(missing, base_mean, base_std)).item(),
                        'mamba': mamba(norm(missing, mamba_mean, mamba_std),
                                       times=indices[None]).item()}
                    for model_name, value in predictions.items():
                        raw[model_name][(pattern,ratio)].append(value)
                        writer.writerow([name,clip_seed,model_name,pattern,ratio,float(ef),value])
                file.flush(); masks_file.flush()
    rows=[]
    for model_name in ('baseline','mamba'):
        complete = raw[model_name][('complete',0.)]
        complete_mae = mean_absolute_error(truth, complete)
        for pattern, ratio in conditions:
            result = metrics(truth, raw[model_name][(pattern,ratio)], complete)
            result.update(model=model_name, pattern=pattern, ratio=ratio,
                          delta_mae=result['mae']-complete_mae,
                          relative_delta_mae=(result['mae']-complete_mae)/complete_mae)
            rows.append(result)
    with open(out/'metrics.csv','w',newline='') as file:
        writer=csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(rows,indent=2), flush=True)
    print(f'Saved results to {out}', flush=True)

if __name__=='__main__':
    main()
