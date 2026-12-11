"""Train the scratch CNN or the fine-tuned EfficientNet-B0, then score Test once with the best checkpoint."""
import argparse
import json
import os
import random
import time
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import make_loaders
from model import ScratchCNN, build_finetuned


def run_epoch(net, loader, loss_fn, device, limit, opt=None, sched=None, scaler=None):
    """One pass over a loader. Trains when opt is given, otherwise only evaluates.

    Returns (mean loss, top-1, top-5, predictions, labels)."""
    training = opt is not None
    net.train(training)
    if training and not any(p.requires_grad for p in net.features.parameters()):
        net.features.eval()  # frozen backbone: keep its BatchNorm statistics fixed too
    amp = device.type == "cuda"
    loss_sum = top1 = top5 = seen = 0
    preds, labels = [], []
    for x, y in islice(loader, limit):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=amp):
            logits = net(x)
            loss = loss_fn(logits, y)
        if training:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        best = logits.topk(min(5, logits.shape[1]), dim=1).indices
        top1 += (best[:, 0] == y).sum().item()
        top5 += (best == y[:, None]).any(1).sum().item()
        loss_sum += loss.item() * len(y)
        seen += len(y)
        preds += best[:, 0].tolist()
        labels += y.tolist()
    return loss_sum / seen, top1 / seen, top5 / seen, preds, labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder with Train/, Valid/, Test/")
    p.add_argument("--model", choices=["scratch", "finetuned"], required=True)
    p.add_argument("--out", required=True, help="run folder for best.pt and history.json")
    p.add_argument("--epochs", type=int, help="scratch: all epochs (60); finetuned: unfrozen epochs (12)")
    p.add_argument("--frozen-epochs", type=int, default=3, help="finetuned only: epochs with the backbone frozen")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit-batches", type=int, default=None, help="cap batches per epoch (smoke runs)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, valid, test, classes = make_loaders(args.data, args.batch, args.workers)
    if device.type == "cuda":  # faster host-to-GPU copies
        for loader in (train, valid, test):
            loader.pin_memory = True
    K = len(classes)
    if args.model == "scratch":
        net = ScratchCNN(K)
        epochs = args.epochs or 60
        phases = [(epochs, [dict(params=net.parameters(), lr=2e-3)])]  # (epochs, param groups) per phase
    else:
        net = build_finetuned(K, pretrained=not os.environ.get("DOGS_NO_PRETRAINED"))
        head, backbone = list(net.classifier.parameters()), list(net.features.parameters())
        phases = [
            (args.frozen_epochs, [dict(params=head, lr=1e-3)]),
            (args.epochs or 12, [dict(params=head, lr=3e-4), dict(params=backbone, lr=1e-4)]),
        ]
    net.to(device)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    steps = min(len(train), args.limit_batches or len(train))
    history, best_acc, epoch, start = [], -1.0, 0, time.time()

    for phase, (n_epochs, groups) in enumerate(phases):
        if args.model == "finetuned":  # phase 0 trains the head only
            for q in net.features.parameters():
                q.requires_grad = phase == 1
        opt = torch.optim.AdamW(groups, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g["lr"] for g in groups], total_steps=max(1, n_epochs * steps))
        for _ in range(n_epochs):
            epoch += 1
            t_loss, t_acc, *_ = run_epoch(net, train, loss_fn, device, args.limit_batches, opt, sched, scaler)
            v_loss, v_acc, *_ = run_epoch(net, valid, loss_fn, device, args.limit_batches)
            history.append(dict(epoch=epoch, train_loss=t_loss, train_acc=t_acc,
                                valid_loss=v_loss, valid_acc=v_acc, lr=sched.get_last_lr()[0]))
            print(f"epoch {epoch:3d}  train {t_loss:.3f}/{t_acc:.3f}  valid {v_loss:.3f}/{v_acc:.3f}"
                  f"  lr {history[-1]['lr']:.2e}", flush=True)
            if v_acc > best_acc:
                best_acc = v_acc
                torch.save(dict(state_dict=net.state_dict(), classes=classes, model=args.model), out / "best.pt")

    # Test is scored once, with the best Valid checkpoint.
    net.load_state_dict(torch.load(out / "best.pt", map_location=device)["state_dict"])
    _, top1, top5, preds, labels = run_epoch(net, test, loss_fn, device, args.limit_batches)
    totals, hits = Counter(labels), Counter(t for t, p_ in zip(labels, preds) if t == p_)
    confusions = Counter((t, p_) for t, p_ in zip(labels, preds) if t != p_)
    result = dict(
        model=args.model, classes=classes, epochs=history, test_top1=top1, test_top5=top5,
        per_breed_acc=[hits[i] / totals[i] if totals[i] else 0.0 for i in range(K)],
        confusions=[dict(true=t, pred=p_, count=n) for (t, p_), n in confusions.most_common(20)],
        params=sum(p_.numel() for p_ in net.parameters()),
        train_seconds=time.time() - start, device=device.type,
        gpu=torch.cuda.get_device_name() if device.type == "cuda" else None)
    (out / "history.json").write_text(json.dumps(result, indent=1))
    print(f"test top-1 {top1:.3f}  top-5 {top5:.3f}  ({result['train_seconds']:.0f}s on {device.type})")


if __name__ == "__main__":
    main()
