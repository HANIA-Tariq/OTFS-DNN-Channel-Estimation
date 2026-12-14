"""Train the DNN channel estimator of Fig. 3 (80 -> 256 -> 128 -> 14, ReLU, Adam, MSE) in PyTorch.

Usage:  python train.py --ep 14                              (paper's main networks, one per pilot power)
        python train.py --ep 23
        python train.py --ep 20 --layout two_pilots          (Fig. 4: DNN, 2 pilots)
        python train.py --ep 30 --layout superimposed        (Fig. 4: DNN, data-aided)
"""
import argparse
import time
import numpy as np
import torch
import otfs
from otfs.dnn import make_net, DNNEstimator


def make_dataset(n, rng, ep, layout, snr_range):
    """Random channels, each batch at an SNR drawn uniformly from snr_range -> (DNN inputs, labels)."""
    kmax = otfs.kmax_from_speed(otfs.MAX_SPEED_KMH)
    X, Y = [], []
    for _ in range(n // 10_000):                                        # build in chunks of 10k
        ch = otfs.random_channels(10_000, rng, kmax, p_single=0.2)
        snr = rng.uniform(*snr_range)
        S = otfs.simulate(10_000, rng, ch, snr, ep, layout)
        X.append(otfs.dnn_input(S["Y"], S["xp"]).astype(np.float32))
        Y.append(otfs.encode_label(ch, otfs.phase_ref(S["Y"], S["xp"])).astype(np.float32))
    return np.concatenate(X), np.concatenate(Y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ep", type=int, required=True, help="pilot power Ep/Es [dB]")
    p.add_argument("--layout", default="embedded", choices=["embedded", "two_pilots", "superimposed"])
    p.add_argument("--snr", default="10,10", help="training SNR range [dB]; paper: 10 dB")
    p.add_argument("--gain-weight", type=float, default=1.0, help="extra loss weight of the gain outputs (1 = plain MSE)")
    p.add_argument("--samples", type=int, default=5_000_000)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--name", default=None, help="output name (default dnn_ep<ep>[_layout])")
    args = p.parse_args()
    name = args.name or f"dnn_ep{args.ep}" + ("" if args.layout == "embedded" else f"_{args.layout}")
    torch.manual_seed(0)

    # Step 1: training set
    t = time.time()
    snr_range = tuple(float(s) for s in args.snr.split(","))
    X, Y = make_dataset(args.samples, np.random.default_rng(args.ep), args.ep, args.layout, snr_range)
    print(f"dataset {X.shape} -> {Y.shape} in {time.time() - t:.0f}s", flush=True)

    # Step 2: standardise inputs and targets; outputs that are always 0 (e.g. Im of a delay) get weight 0
    mx, sx = X.mean(0), X.std(0) + 1e-6
    my, sy = Y.mean(0), Y.std(0) + 1e-6
    w = (sy > 1e-3).astype(np.float32)
    w[[0, 1, 7, 8]] *= args.gain_weight                                 # Re/Im of h1, h2
    X -= mx; X /= sx                                                    # in place, to save memory
    Y -= my; Y /= sy
    Xt, Yt, wt = torch.from_numpy(X), torch.from_numpy(Y), torch.from_numpy(w)

    # Step 3: Adam with a one-cycle learning-rate schedule, weighted MSE loss
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    steps = args.epochs * (len(Xt) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.1)
    for epoch in range(args.epochs):
        perm, total = torch.randperm(len(Xt)), 0.0
        for i in range(0, len(Xt) - args.batch + 1, args.batch):
            b = perm[i:i + args.batch]
            loss = (((net(Xt[b]) - Yt[b]) ** 2) * wt).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"epoch {epoch + 1}/{args.epochs}  loss {total / (len(Xt) // args.batch):.4f}  "
              f"{time.time() - t:.0f}s", flush=True)

    # Step 4: save
    DNNEstimator(net, mx, sx, my, sy).save(f"models/{name}.pt")
    print(f"saved models/{name}.pt")


if __name__ == "__main__":
    main()
