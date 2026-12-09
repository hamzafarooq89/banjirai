"""Uncertainty tools: MC dropout, temperature scaling, calibration error."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def mc_dropout_predict(model, x, temperature=1.0, n_samples=20):
    """Run the model n_samples times with dropout ON.

    Returns a dict per image with:
      probs           mean class probabilities
      confidence      max mean probability
      norm_entropy    predictive entropy / log(K), 0 = sure, 1 = fully unsure
      mutual_info     epistemic part (model uncertainty), higher = model has not seen such images
    """
    model.eval()
    model.dropout.train()  # only the head dropout is stochastic
    feats = model.features(x)  # backbone is deterministic, compute once
    samples = torch.stack([F.softmax(model.classify(feats) / temperature, dim=1)
                           for _ in range(n_samples)])  # (S, B, K)
    model.dropout.eval()

    mean = samples.mean(0)
    k = mean.shape[1]
    ent = -(mean * torch.log(mean + 1e-12)).sum(1)
    exp_ent = -(samples * torch.log(samples + 1e-12)).sum(2).mean(0)
    out = []
    for i in range(mean.shape[0]):
        out.append({
            "probs": mean[i].cpu().numpy(),
            "confidence": float(mean[i].max()),
            "pred_idx": int(mean[i].argmax()),
            "norm_entropy": float(ent[i] / math.log(k)),
            "mutual_info": float(ent[i] - exp_ent[i]),
        })
    return out


def fit_temperature(logits, labels, max_iter=100):
    """Find T that minimises NLL on a validation set (Guo et al., 2017)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=max_iter)
    nll = nn.CrossEntropyLoss()

    def step():
        opt.zero_grad()
        loss = nll(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(step)
    return float(log_t.detach().exp())


def expected_calibration_error(probs, labels, n_bins=15):
    """ECE: gap between confidence and accuracy. Lower is better."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    conf = probs.max(1)
    pred = probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(ece)
