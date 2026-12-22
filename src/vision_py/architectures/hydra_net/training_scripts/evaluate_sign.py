"""Visualize sign authenticity on annotated boxes (classifier-only evaluation)."""
import argparse
import csv
import json
from pathlib import Path

from finetune_sign import build_hydranet, SimDataset, sim_sign_collate_fn
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from training_scripts.bdd_dataset_loader import IMAGENET_MEAN, IMAGENET_STD


def save_visuals(image, boxes, labels, probabilities, base):
    arr = image.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    original = Image.fromarray(np.rint(arr * 255).clip(0, 255).astype(np.uint8))
    prediction = original.copy()
    draw = ImageDraw.Draw(prediction)
    names = ['real', 'unknown']
    for box, label, prob in zip(boxes, labels, probabilities):
        predicted = int(prob.argmax())
        color = 'lime' if predicted == int(label) else 'red'
        xy = [float(v) for v in box]
        draw.rectangle(xy, outline=color, width=3)
        text = f'Pred: {names[predicted]} {float(prob[predicted]):.1%} | GT: {names[int(label)]}'
        try:
            bounds = draw.textbbox((0, 0), text)
            text_w, text_h = bounds[2] - bounds[0], bounds[3] - bounds[1]
        except (AttributeError, ValueError):
            # Older Pillow requires a TrueType font for textbbox, while its
            # default bitmap font is supported by textsize.
            text_w, text_h = draw.textsize(text)
        x = max(0, min(xy[0], original.width - text_w - 8))
        y = max(0, xy[1] - text_h - 10)
        draw.rectangle((x, y, x + text_w + 8, y + text_h + 8), fill='black')
        draw.text((x + 4, y + 2), text, fill=color)
    comparison = Image.new('RGB', (original.width * 2, original.height + 32), '#202020')
    comparison.paste(original, (0, 32))
    comparison.paste(prediction, (original.width, 32))
    title = ImageDraw.Draw(comparison)
    title.text((8, 10), 'Original (resized)', fill='white')
    title.text((original.width + 8, 10), 'Sign classifier on annotated boxes | green=correct, red=incorrect', fill='white')
    original.save(str(base) + '_original.jpg')
    prediction.save(str(base) + '_sign_pred.jpg', quality=95)
    comparison.save(str(base) + '_comparison.jpg', quality=95)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True)
    ap.add_argument('--ckpt', default='sim_sign_classifier.pt')
    ap.add_argument('--out_dir', default='sign_test_outputs')
    ap.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--num_workers', type=int, default=0)
    args = ap.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA unavailable; check container GPU access or pass --device cpu')
    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    if ck.get('training_head') != 'sign_head':
        ap.error('Use the sign-head checkpoint from finetune_sign.py')
    config = ck.get('training_args', {})
    size = (config.get('img_h', 544), config.get('img_w', 960))
    model = build_hydranet(ck['model_variant'], input_size=size,
                          num_seg_classes=ck['num_seg_classes'],
                          num_obj_classes=ck['num_obj_classes']).to(device)
    model.load_state_dict(ck['full_state_dict'], strict=True)
    model.eval()
    ds = SimDataset(args.root, args.split, img_size=size, augment=False,
                    with_sign_labels=True, seed=config.get('split_seed', 0),
                    val_frac=config.get('val_frac', .1), test_frac=config.get('test_frac', .1))
    indices = ds.sign_image_indices()
    if not indices:
        ap.error('No labeled signs in this split')
    loader = DataLoader(Subset(ds, indices), batch_size=args.batch_size,
                        num_workers=args.num_workers, collate_fn=sim_sign_collate_fn)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    confusion = torch.zeros(2, 2, dtype=torch.long)
    rows = []
    with torch.inference_mode():
        for batch in loader:
            boxes = [b.to(device) for b in batch['sign_boxes']]
            p3, _, _ = model.neck(*model.backbone(batch['images'].to(device)))
            probabilities = model.sign_head(p3, boxes).softmax(1).cpu()
            offset = 0
            for image, name, box, label in zip(batch['images'], batch['names'],
                                               batch['sign_boxes'], batch['sign_labels']):
                prob = probabilities[offset:offset + len(label)]
                offset += len(label)
                save_visuals(image, box, label, prob, out_dir / Path(name).stem)
                for b, target, scores in zip(box, label, prob):
                    pred = int(scores.argmax())
                    confusion[int(target), pred] += 1
                    rows.append([name, *b.tolist(), ['real', 'unknown'][int(target)],
                                 ['real', 'unknown'][pred], *scores.tolist()])
    with (out_dir / 'predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'x1', 'y1', 'x2', 'y2', 'ground_truth', 'prediction',
                         'p_real', 'p_unknown'])
        writer.writerows(rows)
    total = int(confusion.sum())
    metrics = dict(split=args.split, images=len(indices), signs=total,
                   accuracy=float(confusion.diag().sum()) / total if total else None,
                   class_order=['real', 'unknown'], confusion=confusion.tolist(),
                   evaluation='Sign classifier on ground-truth boxes, not detector predictions')
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f'Images saved to {out_dir.resolve()} — open *_comparison.jpg')


if __name__ == '__main__':
    main()
