"""Train only sign_head: real (0) versus unknown (1), using simulator sign boxes."""
import argparse
import random
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve()
for directory in (SCRIPT.parent, SCRIPT.parents[1], SCRIPT.parents[3]):
    sys.path.insert(0, str(directory))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from architectures.model import build_hydranet
from sim_dataset_loader import SimDataset, sim_sign_collate_fn


def run_epoch(model, loader, device, optimizer=None):
    model.eval()  # Keep every frozen BatchNorm buffer unchanged.
    if optimizer is not None:
        model.sign_head.train()
    loss_sum, count = 0., 0
    confusion = torch.zeros(2, 2, dtype=torch.long)
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            labels = torch.cat(batch['sign_labels']).to(device)
            if labels.numel() == 0:
                continue  # Augmentation can crop away labeled signs.
            images = batch['images'].to(device)
            boxes = [b.to(device) for b in batch['sign_boxes']]
            with torch.no_grad():
                p3, _, _ = model.neck(*model.backbone(images))
            logits = model.sign_head(p3, boxes)
            loss = F.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite sign loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.sign_head.parameters(), 10.)
                optimizer.step()
            loss_sum += loss.item() * labels.numel()
            count += labels.numel()
            encoded = (labels * 2 + logits.argmax(1)).detach().cpu()
            confusion += torch.bincount(encoded, minlength=4).reshape(2, 2)
    if count == 0:
        raise RuntimeError('No labeled signs survived in this epoch')
    return dict(loss=loss_sum / count, accuracy=confusion.diag().sum().item() / count,
                confusion=confusion.tolist(), signs=count)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--pretrained')
    source.add_argument('--resume')
    ap.add_argument('--out', default='sim_sign_classifier.pt')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--num_workers', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--img_h', type=int, default=544)
    ap.add_argument('--img_w', type=int, default=960)
    ap.add_argument('--split_seed', type=int, default=0)
    ap.add_argument('--val_frac', type=float, default=.1)
    ap.add_argument('--test_frac', type=float, default=.1)
    args = ap.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA unavailable. Check nvidia-smi inside the container.')
    device = torch.device(args.device)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(device))
    ck = torch.load(args.resume or args.pretrained, map_location='cpu', weights_only=False)
    if args.resume and ck.get('training_head') != 'sign_head':
        ap.error('--resume requires a checkpoint from finetune_sign.py')
    model = build_hydranet(ck['model_variant'], input_size=(args.img_h, args.img_w),
                          num_seg_classes=ck['num_seg_classes'],
                          num_obj_classes=ck['num_obj_classes']).to(device)
    model.load_state_dict(ck['full_state_dict'], strict=True)
    model.requires_grad_(False)
    model.sign_head.requires_grad_(True)
    print('Training ONLY sign_head: real=0, unknown=1. Everything else frozen.')
    optimizer = torch.optim.AdamW(model.sign_head.parameters(), lr=args.lr)
    start, best, bad = 0, float('inf'), 0
    if args.resume:
        optimizer.load_state_dict(ck['optimizer'])
        start, best, bad = ck['next_epoch'], ck['best_val_loss'], ck['bad_epochs']
    loaders = {}
    for split in ('train', 'val'):
        ds = SimDataset(args.root, split, img_size=(args.img_h, args.img_w),
                        with_sign_labels=True, seed=args.split_seed,
                        val_frac=args.val_frac, test_frac=args.test_frac)
        indices = ds.sign_image_indices()
        if not indices:
            ap.error(f'No real/unknown sign annotations in {split}')
        print(f'{split}: {len(indices)} images with labeled signs')
        loaders[split] = DataLoader(Subset(ds, indices), batch_size=args.batch_size,
                                   shuffle=split == 'train', num_workers=args.num_workers,
                                   collate_fn=sim_sign_collate_fn,
                                   pin_memory=device.type == 'cuda')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    last = out.with_name(out.stem + '_last' + out.suffix)
    for epoch in range(start, args.epochs):
        train = run_epoch(model, loaders['train'], device, optimizer)
        val = run_epoch(model, loaders['val'], device)
        improved = val['loss'] < best
        if improved:
            best, bad = val['loss'], 0
        else:
            bad += 1
        print(f'Epoch {epoch + 1}/{args.epochs} | train loss {train["loss"]:.4f} | '
              f'val loss {val["loss"]:.4f} | val accuracy {val["accuracy"]:.1%}', flush=True)
        print('Confusion: rows=true, columns=predicted; order real, unknown:', val['confusion'])
        checkpoint = {k: ck[k] for k in ('model_variant', 'model_kwargs', 'num_seg_classes',
                                        'num_obj_classes', 'seg_classes', 'obj_classes') if k in ck}
        checkpoint.update(full_state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                          training_head='sign_head', sign_classes=['real', 'unknown'],
                          epoch=epoch, next_epoch=epoch + 1, best_val_loss=best,
                          bad_epochs=bad, val_metrics=val, training_args=vars(args))
        torch.save(checkpoint, last)
        if improved:
            torch.save(checkpoint, out)
            print('Saved best:', out)
        if bad >= args.patience:
            print('Early stopping.')
            break
    print('Finished. Best sign classifier:', out)


if __name__ == '__main__':
    main()
