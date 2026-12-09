"""lidar_net.py - the LiDAR network: a camera-only depth heat map.  Needs PyTorch (the Trainer's job imports it; the window and the tests of the data never do).

The network is a small encoder-decoder (a U-Net) trained from scratch.  It is given the picture (resized to the size the model file says) and two channels that say where in the picture
each pixel is (row and column, from -1 to 1: how high a thing sits in the picture is the strongest hint of how far it is), and answers for every pixel with a distance in metres.  It has
two ways to answer (the model file's "head" says which; every file made before the second existed has the first):

    * one number per cell: the natural log of the distance, trained with a smooth L1 loss
    * a spread of chances per cell over `bins` distance ranges (equal steps in ln distance, from dmin to the range), trained with the cross-entropy against a bell of credit around the
      true distance (lidar_data.soft_target); the distance it shows is the median of the chances (lidar_data.median_ln), so a cell that is split between near and far shows the likelier
      side and not the middle.  The maps, the scoring, predict() and the model file's other contents are the same for both: the viewer and Model testing only ever see a map in metres.

Five things are kept simple on purpose:

    * the answer is held between ln(dmin) and ln(range): a thing at or beyond the maximum range is "range or more"
    * the loss is only at real dots: the cells of the target (lidar_data.dots_to_grid) that hold a dot; a cell at the range asks only that the answer is not below it (the one-number answer),
      or has all of its credit in the last ranges (the bins answer)
    * a cell pulls as hard as it can be trusted (lidar_data.calibrate_weights: how many dots it holds and how well they agree), unless that is switched off; the held-out score and the choice
      of the best epoch never use the weights, so a run scores the same with them on or off
    * no zoom, crop or scale change in the training data: how far a thing is depends on how big it looks, so changing the scale changes the right answer.  What is changed:
      a mirror image (a mirrored scene has the same distances), and brightness, contrast and a small colour cast; with the Trainer's distortions on, these are replaced by lidar_distort's
      (the same photometric changes as the YOLO types, haze, and a small vertical shift of the picture with its dots)
    * the first layer's width is the size: k (Speck) 4, t (Tiny) 8, n (Nano) 16, s 24, m 32, l 48 channels, doubling at each of the four steps down

Everything the job does with it is here: build, train, evaluate at held-out dots, save and load a .oplm file (lidar_model), and predict a map for one picture.
"""
import io
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import lidar_data as ld
import lidar_distort as lx
import lidar_model as lm

WIDTHS = {"k": 4, "t": 8, "n": 16, "s": 24, "m": 32, "l": 48}      # Speck, Tiny, Nano, Small, Medium, Large: the channels of the first layer (they double at each of the four steps down)
MEAN, STD = 0.45, 0.25                                   # the picture (0 to 1) is moved and scaled by these before it goes in


def conv_block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


def soft_target_t(ln, lo, hi, bins, softness):
    """lidar_data.soft_target for tensors: ln (n,) -> (n, bins) chances that add up to 1 along each row (the answer key of the bins answer)."""
    v = ln.float().clamp(lo, hi)
    e = lo + (hi - lo) * torch.arange(bins + 1, device=v.device, dtype=torch.float32) / bins
    cdf = 0.5 * (1.0 + torch.erf((e[None, :] - v[:, None]) / (float(softness) * math.sqrt(2.0))))
    mass = cdf[:, 1:] - cdf[:, :-1]
    return mass / mass.sum(1, keepdim=True).clamp_min(1e-12)


def median_ln_t(logits, lo, hi):
    """lidar_data.median_ln for tensors: raw scores (B, bins, H, W) -> the median of the chances as ln distance (B, 1, H, W).  A median in the last range is the range itself."""
    p = torch.softmax(logits.float(), 1)
    n = p.shape[1]
    cdf = p.cumsum(1)
    k = (cdf < 0.5).sum(1, keepdim=True).clamp(max=n - 1)
    pk = p.gather(1, k)
    prev = cdf.gather(1, k) - pk
    frac = ((0.5 - prev) / pk.clamp_min(1e-12)).clamp(0.0, 1.0)
    ln = lo + (k.to(p.dtype) + frac) * ((hi - lo) / n)
    return torch.where(k == n - 1, torch.full_like(ln, hi), ln)


class LidarNet(nn.Module):
    """picture (B, 3, H, W) in 0 to 1  ->  ln distance (B, 1, H, W).  H and W are multiples of 16.
    bins = 0: the head is one number per cell.  bins > 0: the head is `bins` scores per cell (logits() gives them), and forward() gives the median of the chances they stand for."""

    def __init__(self, width=24, coords=True, dmin=ld.DMIN, range_m=30.0, bins=0):
        super().__init__()
        self.coords = bool(coords)
        self.bins = max(0, int(bins))
        self.lo, self.hi = math.log(dmin), math.log(range_m)
        self.mid = 0.5 * (self.lo + self.hi)                 # the one-number answer starts in the middle of what is allowed
        c = int(width)
        chs = [c, 2 * c, 4 * c, 8 * c, 8 * c]
        self.enc = nn.ModuleList([conv_block(3 + 2 * int(self.coords), chs[0]), conv_block(chs[0], chs[1], 2), conv_block(chs[1], chs[2], 2),
                                  conv_block(chs[2], chs[3], 2), conv_block(chs[3], chs[4], 2)])
        self.ctx = nn.Sequential(nn.Linear(chs[4], chs[4]), nn.ReLU(inplace=True))        # what the whole picture is like, added to every place of the smallest map
        self.dec = nn.ModuleList([conv_block(chs[4] + chs[3], chs[3]), conv_block(chs[3] + chs[2], chs[2]), conv_block(chs[2] + chs[1], chs[1]), conv_block(chs[1] + chs[0], chs[0])])
        self.head = nn.Conv2d(chs[0], max(1, self.bins), 1)

    def features(self, x):
        """The last layer of the decoder, (B, width, H, W): what both heads read."""
        x = (x - MEAN) / STD
        if self.coords:
            b, _c, h, w = x.shape
            ys = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
            xs = torch.linspace(-1.0, 1.0, w, device=x.device, dtype=x.dtype).view(1, 1, 1, w).expand(b, 1, h, w)
            x = torch.cat([x, ys, xs], 1)
        skips = []
        for blk in self.enc:
            x = blk(x)
            skips.append(x)
        x = x + self.ctx(x.mean((2, 3)))[:, :, None, None]
        for k, blk in enumerate(self.dec):
            skip = skips[3 - k]
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, skip], 1))
        return x

    def logits(self, x):
        """The raw scores of the bins head, (B, bins, H, W): a softmax over the second axis is the chance of each distance range."""
        if not self.bins:
            raise ValueError("this network answers with one number per cell: it has no scores per distance range")
        return self.head(self.features(x))

    def forward(self, x):
        y = self.head(self.features(x))
        return median_ln_t(y, self.lo, self.hi) if self.bins else self.mid + y

    def depth(self, x):
        """Metres (B, H, W), held between dmin and the range."""
        return torch.exp(self.forward(x).float().clamp(self.lo, self.hi)).squeeze(1)


def build(size, coords=True, dmin=ld.DMIN, range_m=30.0, bins=0):
    """bins: 0 = one number per cell; otherwise the number of distance ranges the network gives chances for."""
    if size not in WIDTHS:
        raise ValueError(f"unknown size {size!r}: use one of {', '.join(WIDTHS)}")
    return LidarNet(WIDTHS[size], coords, dmin, range_m, bins)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def masked_loss(pred, ln, mask, far, beta=0.2, weight=None):
    """Smooth L1 on ln distance at the cells that hold a dot.  At a far cell (the dots are at or beyond the range) an answer above the range's is right, so only a lower one costs.
    `weight` (the same shape as the maps; lidar_data.weights_to_grid, an average of 1 over the cells that hold dots) makes a cell pull as hard as its weight: the sum of weight times error
    over the number of cells that hold dots.  None: every cell pulls the same (the plain mean)."""
    if not bool(mask.any()):
        return pred.sum() * 0.0
    eff = torch.where(far & (pred > ln), ln, pred)
    if weight is None:
        return F.smooth_l1_loss(eff[mask], ln[mask], beta=beta)
    per = F.smooth_l1_loss(eff[mask], ln[mask], beta=beta, reduction="none")
    return (per * weight[mask].to(per.dtype)).sum() / mask.sum().to(per.dtype)


def bins_loss(logits, ln, mask, lo, hi, softness, weight=None):
    """The loss of the bins answer: at the cells that hold a dot, the cross-entropy between the network's chances (softmax of `logits`, (B, bins, H, W)) and the bell of credit around the
    cell's true distance `ln` (soft_target_t; a cell at the range has the half bell below it, so its credit is all in the last ranges).  `weight`: as masked_loss."""
    if not bool(mask.any()):
        return logits.sum() * 0.0
    sel = logits.float().permute(0, 2, 3, 1)[mask]
    per = -(soft_target_t(ln[mask], lo, hi, sel.shape[1], softness) * F.log_softmax(sel, 1)).sum(1)
    if weight is None:
        return per.mean()
    return (per * weight[mask].to(per.dtype)).sum() / mask.sum().to(per.dtype)


# ---------------------------------------------------------------- the pictures
def load_picture(path, w, h):
    """The picture as float32 (3, h, w) in 0 to 1, resized to the network's size."""
    import zipsrc                                           # (filter test: a path may point into a dataset zip)
    with Image.open(zipsrc.opener(path)) as im:
        im = im.convert("RGB").resize((int(w), int(h)), Image.BILINEAR)
        return np.asarray(im, np.float32).transpose(2, 0, 1) / 255.0


class Frames(torch.utils.data.Dataset):
    """rows: [{"id", "image", "depth"}].  Gives (picture, ln target, mask, far, weight) at the network's size.  train=True mirrors the picture half of the time and, by default, changes
    brightness, contrast and colour a little; with `distort` (lidar_distort.clean's answer, or the raw settings) those small changes are replaced by the Trainer's distortions, new ones
    every time a picture is loaded (seeded by `seed` and the worker, so a run is the same on every start with one worker).
    weight: with `cal` (lidar_data.calibrate_weights) how far each cell can be trusted, scaled to an average of 1 over the cells that hold dots; without it 1 at every cell that holds a dot."""

    def __init__(self, rows, w, h, range_m, train, cal=None, distort=None, seed=0):
        self.rows, self.w, self.h, self.range_m, self.train, self.cal = list(rows), int(w), int(h), float(range_m), bool(train), cal
        self.distort = lx.clean(distort) if train and distort else None
        self.seed, self._rng = int(seed), None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = load_picture(r["image"], self.w, self.h)
        d = ld.read_depth_mm(r["depth"])
        u, v, z = ld.dots_of(d)
        ln, mask, far = ld.dots_to_grid(u, v, z, d.shape[1], d.shape[0], self.w, self.h, self.range_m)
        wt = ld.weights_to_grid(u, v, z, d.shape[1], d.shape[0], self.w, self.h, self.range_m, self.cal) if self.cal else mask.astype(np.float32)
        if self.train:
            if random.random() < 0.5:
                img, ln, mask, far, wt = img[:, :, ::-1], ln[:, ::-1], mask[:, ::-1], far[:, ::-1], wt[:, ::-1]
            if self.distort is not None:
                if self._rng is None:                                # made in the worker that uses it, from the torch seed it was given, so no two workers make the same changes
                    self._rng = np.random.default_rng([self.seed % (2 ** 32), torch.initial_seed() % (2 ** 32)])
                img, (ln, mask, far, wt), _rows = lx.apply(self.distort, self._rng, np.ascontiguousarray(img, np.float32), (ln, mask, far, wt))
            else:
                gain = np.array([random.uniform(0.92, 1.08) for _ in range(3)], np.float32)[:, None, None]
                img = np.clip((img * gain - 0.5) * random.uniform(0.8, 1.25) + 0.5 + random.uniform(-0.1, 0.1), 0.0, 1.0)
        return (torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(ln)),
                torch.from_numpy(np.ascontiguousarray(mask)), torch.from_numpy(np.ascontiguousarray(far)), torch.from_numpy(np.ascontiguousarray(wt, dtype=np.float32)))


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- scoring at held-out dots
def eval_loader(rows, w, h, range_m, batch=16, workers=0):
    """The loader that gives the pictures of `rows` in order for scoring.  With helpers they stay alive between epochs (persistent), so they are not started again at every epoch."""
    return torch.utils.data.DataLoader(Frames(rows, w, h, range_m, False), batch_size=batch, shuffle=False, num_workers=workers, persistent_workers=workers > 0)


def _read_dots(row):
    d = ld.read_depth_mm(row["depth"])
    u, v, z = ld.dots_of(d)
    return d.shape[1], d.shape[0], u, v, z


@torch.no_grad()
def evaluate(model, rows, w, h, range_m, device, batch=16, seed=0, workers=0, amp=False, cal=None, loader=None, threads=1):
    """The error of the network at the dots of held-out frames.  -> (scores at all dots, scores at the hidden dots the baseline was asked for), both as lidar_data.score_dots.
    With `cal` (lidar_data.calibrate_weights) both also hold "by_trust": the error at the dots of well supported cells, middle ones and poorly supported ones (lidar_data.trust_scores).
    Nothing here is weighted: every dot counts once, so the score is the same with the weights on or off.
    `loader` = an eval_loader of the same rows kept between calls (else one is made, with `workers` helpers); `threads` read the depth images of the frames ahead of the scoring: the numbers
    are the same with any of them."""
    model.eval()
    dl = loader if loader is not None else eval_loader(rows, w, h, range_m, batch, workers)
    pa, ta, ph, th, la, lh = [], [], [], [], [], []
    k = 0
    dots = ld.par_iter(_read_dots, rows, threads)
    for img, _ln, _m, _f, _w in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            maps = model.depth(img.to(device)).cpu().numpy()
        for j in range(maps.shape[0]):
            r = rows[k]
            k += 1
            dw, dh, u, v, z = next(dots)
            p = ld.sample_map(maps[j], u, v, dw, dh)
            pa.append(p)
            ta.append(z)
            hide = ld.hidden_dots(r["id"], len(z), seed)
            ph.append(p[hide])
            th.append(z[hide])
            if cal:
                lv = ld.dot_levels(u, v, z, dw, dh, w, h, range_m, cal)
                la.append(lv)
                lh.append(lv[hide])
    cat = lambda xs, dt=float: np.concatenate(xs) if xs else np.zeros(0, dt)       # noqa: E731
    sc, sh = ld.score_dots(cat(pa), cat(ta), range_m), ld.score_dots(cat(ph), cat(th), range_m)
    if cal:
        sc["by_trust"] = ld.trust_scores(cat(pa), cat(ta), cat(la, np.int64), range_m)
        sh["by_trust"] = ld.trust_scores(cat(ph), cat(th), cat(lh, np.int64), range_m)
    return sc, sh


@torch.no_grad()
def collect_dots(model, rows, w, h, range_m, device, batch=16, workers=0, amp=False, cal=None, threads=1, shifts=(), per_frame_cap=20000, shift_dots=300, seed=0):
    """Every dot of `rows` with what the network answers there, for the Trainer's diagnostic (lidar_diag).  Nothing is weighted and nothing is hidden: the dots are those of evaluate().
    -> {"frame": index into rows, "cell": the cell of the network's map the dot falls in (row * w + column), "fu", "fv": where in the picture (0 to 1), "true": LiDAR metres, "pred": the network's metres, "level": trust level 0 / 1 / 2 (-1 with no `cal`),
        "capped": frames that had more than `per_frame_cap` dots (evenly thinned), "cap": `per_frame_cap`, "shifts": the offsets, "shift_rel": (n, len(shifts) ** 2) relative error at up to `shift_dots` dots per frame
        when the map is read dy cells down and dx cells right of the dot (dy major), "shift_frame": the frame of each of those dots}.
    `shifts` (cells of the network's map) empty = no such table."""
    model.eval()
    dl = eval_loader(rows, w, h, range_m, batch, workers)
    keys = ("frame", "cell", "fu", "fv", "true", "pred", "level")
    parts = {k: [] for k in keys}
    srel, sfr = [], []
    capped, k = 0, 0
    dots = ld.par_iter(_read_dots, rows, threads)
    for img, _ln, _m, _f, _w in dl:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            maps = model.depth(img.to(device)).cpu().numpy()
        for j in range(maps.shape[0]):
            r = rows[k]
            fi = k
            k += 1
            dw, dh, u, v, z = next(dots)
            lv = ld.dot_levels(u, v, z, dw, dh, w, h, range_m, cal).astype(np.int8) if cal and len(z) else np.full(len(z), -1, np.int8)        # from all the dots of the frame, before any are thinned
            if len(z) > per_frame_cap:
                keep = np.unique(np.linspace(0, len(z) - 1, per_frame_cap).round().astype(np.int64))
                u, v, z, lv = u[keep], v[keep], z[keep], lv[keep]
                capped += 1
            p = ld.sample_map(maps[j], u, v, dw, dh)
            cu0, cv0 = ld.cell_of(u, v, dw, dh, w, h)
            parts["frame"].append(np.full(len(z), fi, np.int32))
            parts["cell"].append((cv0 * w + cu0).astype(np.int32))
            parts["fu"].append(((u + 0.5) / max(1, dw)).astype(np.float32))
            parts["fv"].append(((v + 0.5) / max(1, dh)).astype(np.float32))
            parts["true"].append(np.asarray(z, np.float32))
            parts["pred"].append(np.asarray(p, np.float32))
            parts["level"].append(lv)
            if shifts and len(z):
                pick = np.sort(ld.frame_rng(r["id"], seed).choice(len(z), size=min(int(shift_dots), len(z)), replace=False))
                cu, cv = ld.cell_of(u[pick], v[pick], dw, dh, w, h)
                tc = np.clip(z[pick].astype(np.float64), ld.DMIN, range_m)
                cols = []
                for dy in shifts:
                    for dx in shifts:
                        q = np.clip(maps[j][np.clip(cv + dy, 0, h - 1), np.clip(cu + dx, 0, w - 1)].astype(np.float64), ld.DMIN, range_m)
                        cols.append(np.abs(q - tc) / tc)
                srel.append(np.stack(cols, 1).astype(np.float32))
                sfr.append(np.full(len(pick), fi, np.int32))
    out = {key: (np.concatenate(parts[key]) if parts[key] else np.zeros(0, np.float32 if key not in ("frame", "cell", "level") else np.int32)) for key in keys}
    out["capped"] = capped
    out["cap"] = int(per_frame_cap)
    out["shifts"] = tuple(shifts)
    out["shift_rel"] = np.concatenate(srel) if srel else np.zeros((0, len(shifts) ** 2), np.float32)
    out["shift_frame"] = np.concatenate(sfr) if sfr else np.zeros(0, np.int32)
    return out


# ---------------------------------------------------------------- training
def train(rows_train, rows_val, cfg, log=print, stop=None, on_best=None):
    """Trains from scratch.  cfg: size, width (picture size across), height, range_m, epochs, batch, lr, seed, workers, patience (0 = never), weights (lidar_data.calibrate_weights, or
    None / missing: every cell that holds a dot pulls the same).  The weights only change how hard a cell pulls in training; the held-out score, the choice of the best epoch and the
    stop-early rule never use them.
    head: None / missing = one number per cell, or what lidar_data.clean_head gives for "bins" (the answer is a spread of chances over distance ranges: bins, softness).
    distortions: None / missing = the built-in small colour change, else what lidar_distort.clean takes (share, ranges, haze, shift): see lidar_distort for what is done to a training picture.
    weight_decay: "soft" (1e-4, the default, what every run used before the setting), "moderate" (1e-2) or "aggressive" (5e-2): lidar_data.WEIGHT_DECAY, passed to AdamW; anything else is "soft".
    probe: how many training frames (evenly spaced, at most; default lidar_data.PROBE_FRAMES, 0 = none) are scored after every epoch the way the held-out frames are (no mirror, no colour
    change, the network in evaluation mode), so the log shows the error on frames the network trains on next to the error on frames it has not seen.
    -> {"state": best state_dict (cpu), "history": [per epoch dict], "best_epoch", "scores", "scores_hidden", "params", "device", "head"}; on_best(epoch, state) is called at each new best."""
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    device = pick_device()
    amp = device.type == "cuda"
    w, h, range_m = int(cfg["width"]), int(cfg["height"]), float(cfg["range_m"])
    head = ld.clean_head(cfg.get("head"))
    model = build(cfg["size"], True, ld.DMIN, range_m, head["bins"] if head else 0).to(device)
    params = count_params(model)
    probe = ld.evenly_spaced(rows_train, int(cfg.get("probe", ld.PROBE_FRAMES)))
    cal = cfg.get("weights") or None
    workers = int(cfg.get("workers", 0))
    batch = max(1, min(int(cfg.get("batch", 8)), len(rows_train)))
    distort = lx.clean(cfg.get("distortions"))
    dl = torch.utils.data.DataLoader(Frames(rows_train, w, h, range_m, True, cal, distort, seed), batch_size=batch, shuffle=True, num_workers=workers, drop_last=len(rows_train) > batch,
                                     pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    epochs = int(cfg.get("epochs", 30))
    threads = max(1, int(cfg.get("threads", 1)))
    ebatch = max(1, min(16, batch * 2))
    val_dl = eval_loader(rows_val, w, h, range_m, ebatch, min(workers, 4)) if rows_val and workers > 0 else None        # scoring after every epoch: its helpers stay alive between epochs
    probe_dl = eval_loader(probe, w, h, range_m, ebatch, min(workers, 2)) if probe and workers > 0 else None
    steps = max(1, len(dl)) * epochs
    decay_level = ld.clean_weight_decay(cfg.get("weight_decay"))              # "soft" (1e-4, what every run used before the setting), "moderate" or "aggressive"
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 2e-3)), weight_decay=ld.WEIGHT_DECAY[decay_level])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(cfg.get("lr", 2e-3)), total_steps=steps, pct_start=ld.ONECYCLE_PCT)
    scaler = make_scaler(amp)
    log(f"network {cfg['size']}: {params:,} parameters, picture {w} x {h}, range {range_m:g} m, {len(rows_train)} training frames, {len(rows_val)} held out, batch {batch}, "
        f"{epochs} epochs on {device.type}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    for line in ld.bins_text(head, range_m):
        log(line)
    log(f"weight decay: {decay_level} ({ld.WEIGHT_DECAY[decay_level]:g}); at every step each weight is also shrunk by the learning rate times this, so a weight stays large only if the loss keeps asking for it")
    log("training loss: " + ("each cell pulls as hard as it can be trusted (few dots, or dots that disagree, pull less; average weight 1); the held-out score is not weighted" if cal
                             else "every cell that holds a dot pulls the same"))
    for line in lx.describe(distort):
        log(line)
    if probe:
        log(f"training error: after every epoch {len(probe)} training frames are scored the way the held-out frames are (no mirror or colour change), to show how well the network does on frames it trains on")
    patience = int(cfg.get("patience", 0))
    if patience:
        log(f"stops early after {patience} epochs without a better score, counted from epoch {ld.stop_counts_from(epochs)} (when the learning rate is down to half of its largest value); "
            "the best epoch is kept")
    best, best_state, best_epoch, history, since = None, None, 0, [], 0
    for epoch in range(1, epochs + 1):
        if stop is not None and stop():
            log("stopped")
            break
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for img, ln, mask, far, wt in dl:
            img, ln, mask, far = img.to(device, non_blocking=True), ln.to(device), mask.to(device), far.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model.logits(img) if head else model(img)
            if head:
                loss = bins_loss(out, ln, mask, model.lo, model.hi, head["softness"], weight=wt.to(device) if cal else None)
            else:
                loss = masked_loss(out.float().squeeze(1), ln, mask, far, weight=wt.to(device) if cal else None)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss)
            n += 1
        sc, sh = evaluate(model, rows_val, w, h, range_m, device, batch=ebatch, seed=seed, workers=0, amp=amp, cal=cal, loader=val_dl, threads=threads) if rows_val else (None, None)
        tr = evaluate(model, probe, w, h, range_m, device, batch=ebatch, seed=seed, workers=0, amp=amp, loader=probe_dl, threads=threads)[0] if probe else None
        row = {"epoch": epoch, "loss": total / max(1, n), "val_median_rel": sc["median_rel"] if sc else None, "val_within_20": sc["within_20"] if sc else None,
               "val_mae_m": sc["mae_m"] if sc else None, "seconds": time.time() - t0}
        if tr and tr.get("n"):
            row["train_median_rel"], row["train_within_20"], row["train_mae_m"] = tr["median_rel"], tr["within_20"], tr["mae_m"]
        trust = {t["name"]: t["median_rel"] for t in sc.get("by_trust", [])} if sc else {}
        if trust:
            row["val_by_trust"] = trust
        history.append(row)
        err = row["val_median_rel"]
        by_trust = ("  by trust (high / middle / low): " + " / ".join("-" if trust.get(k) is None else f"{100 * trust[k]:.1f}" for k in ("high", "middle", "low")) + " %") if trust else ""
        on_train = f"  training frames: median error {100 * row['train_median_rel']:.1f} %, {100 * row['train_within_20']:.0f} % within 20 %" if "train_median_rel" in row else ""
        log(f"epoch {epoch}/{epochs}  loss {row['loss']:.4f}" + (f"  held out: median error {100 * err:.1f} %, {100 * row['val_within_20']:.0f} % within 20 %, mean {row['val_mae_m']:.2f} m"
                                                                  if err is not None else "") + on_train + by_trust + f"  ({row['seconds']:.0f} s)")
        score = err if err is not None else row["loss"]
        improved = best is None or score < best
        if improved:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_scores = (sc, sh)
            if on_best:
                on_best(epoch, best_state)
        since, done = ld.early_stop_step(since, improved, epoch, epochs, patience)
        if done:
            log(f"no better score for {since} epochs: stopping early after epoch {epoch} of {epochs} (the best was epoch {best_epoch})")
            break
    if best_state is None:
        raise RuntimeError("training ended before the first epoch finished")
    return {"state": best_state, "history": history, "best_epoch": best_epoch, "scores": best_scores[0], "scores_hidden": best_scores[1], "params": params, "device": device.type,
            "head": head, "weight_decay": decay_level}


# ---------------------------------------------------------------- files and predictions
def state_bytes(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    return buf.getvalue()


def load(path, device=None):
    """-> (model in eval mode, header) from a .oplm file."""
    h = lm.read_header(path)
    if h is None:
        raise ValueError(f"{os.path.basename(path)} is not a LiDAR network file")
    device = device or pick_device()
    head = ld.clean_head(h.get("head"))                          # a file made before the bins answer existed has no head: one number per cell
    model = build(h["size"], h.get("coords", True), h["dmin"], h["range_m"], head["bins"] if head else 0)
    data = io.BytesIO(lm.read_weights(path))
    try:
        state = torch.load(data, map_location="cpu", weights_only=True)
    except TypeError:                                                # an older torch has no weights_only
        data.seek(0)
        state = torch.load(data, map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval(), h


def from_state(size, range_m, state, device=None, coords=True, head=None):
    """A network in eval mode from a state_dict held in memory (what train() returns), for predict() before the file is written.  head: what train() returned under "head"."""
    head = ld.clean_head(head)
    model = build(size, coords, ld.DMIN, range_m, head["bins"] if head else 0)
    model.load_state_dict(state)
    return model.to(device or pick_device()).eval()


@torch.no_grad()
def predict(model, header, picture, device=None):
    """The depth map in metres, (h, w) at the network's size, for a picture given as a path or a PIL image or an array (H, W, 3) uint8."""
    device = device or next(model.parameters()).device
    w, h = header["input"]
    if isinstance(picture, str):
        x = load_picture(picture, w, h)
    else:
        im = picture if isinstance(picture, Image.Image) else Image.fromarray(np.asarray(picture, np.uint8))
        x = np.asarray(im.convert("RGB").resize((int(w), int(h)), Image.BILINEAR), np.float32).transpose(2, 0, 1) / 255.0
    model.eval()
    return model.depth(torch.from_numpy(np.ascontiguousarray(x))[None].to(device))[0].cpu().numpy()
