"""Time real training steps on the RSV F dataset (no training run is launched).

Measures seconds per optimizer step at two batch sizes per configuration so the
fixed per-step cost (structure encoding) can be separated from the per-pair cost.
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from confdpo.dataset import DataSpec, load_dataset
from confdpo.pairs import build_pair_examples
from confdpo.trainer import ConformationDPOTrainer, TrainConfig, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="configs/rsvf_data.yaml")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--weights-dir", default="weights")
    ap.add_argument("--batches", type=int, nargs=2, default=[4, 16])
    ap.add_argument("--min-gap", type=float, default=0.2)
    a = ap.parse_args()

    ds = load_dataset(DataSpec.from_yaml(a.spec))
    f = ds.frame[["variant", "seq", "label"]].reset_index(drop=True)
    print(f"{len(f)} variants; eligible pairs at gap {a.min_gap}: "
          f"{int(((f.label.values[:, None] - f.label.values[None]) >= a.min_gap).sum())}")
    pre, post = ds.structure_inputs("P0")
    print(f"encoder positions per structure (trimer, target + 2 context): {pre.coords.shape[0]}")
    rng = np.random.default_rng(0)
    out = []
    for reward_mode in ("differential", "pre_only"):
        for noise in (0.1, 0.0):
            cfg = TrainConfig(init="proteindpo", device=a.device, reward_mode=reward_mode, noise_sigma=noise,
                              lr=1e-7, train_scope="decoder",
                              vanilla_weights=os.path.join(a.weights_dir, "esm_if1_gvp4_t16_142M_UR50.pt"),
                              dpo_weights=os.path.join(a.weights_dir, "paired_weights.pt"))
            model, alphabet = load_model(cfg)
            tr = ConformationDPOTrainer(cfg, model, alphabet, pre, post, ds.both_resolved)
            t0 = time.time(); tr.precompute_reference(f["seq"]); torch.cuda.synchronize(a.device)
            ref_s = time.time() - t0
            times = {}
            for bs in a.batches:
                ex = build_pair_examples(f, bs, a.min_gap, rng)
                tr.train_step(ex, rng); torch.cuda.synchronize(a.device)      # warm-up
                ts = []
                for _ in range(2):
                    t0 = time.time(); tr.train_step(ex, rng); torch.cuda.synchronize(a.device); ts.append(time.time() - t0)
                times[bs] = float(np.mean(ts))
            (b1, b2) = a.batches
            per_pair = (times[b2] - times[b1]) / (b2 - b1)
            fixed = times[b1] - per_pair * b1
            peak = torch.cuda.max_memory_allocated(a.device) / 2**30
            row = {"reward": reward_mode, "noise": noise, f"s/step@{b1}": times[b1], f"s/step@{b2}": times[b2],
                   "s/pair": per_pair, "fixed s/step": fixed, "ref precompute s (769 seqs)": ref_s, "peak GiB": peak}
            print(row, flush=True); out.append(row)
            del tr, model; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(a.device)
    pd.DataFrame(out).to_csv("results/step_timing.csv", index=False)


if __name__ == "__main__":
    main()
