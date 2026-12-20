#!/usr/bin/env python
"""Step (c): one model for many MedMNIST v2 datasets.

Models
  j12         (i)   one 2D ResNet-50 on the 12 MedMNIST2D datasets (224 x 224)
  j6          (ii)  one 3D ResNet-50 (full 3D convolutions) on the 6 MedMNIST3D datasets
  j6_acs            control: the six 3D datasets with ACS convolutions instead of 3D
  j18         (iii) one trunk for all 18: the same 2D-shaped weights are used as 2D
                    convolutions on images and as ACS convolutions on volumes
  j18_untied        control: as j18 but with separate trunk weights for 2D and 3D

Every model has one linear head per dataset (the organ datasets can share one),
separate batch-norm per dataset (or shared, for the ablation), cyclic rounds with
size limits, and a moving-average teacher that is evaluated next to the student.

Inputs follow the authors' code (github.com/MedMNIST/experiments):
  2D: 28x28 -> nearest-neighbour resize to 224x224, grayscale copied to 3 channels,
      scaled to [0,1] then normalised with mean 0.5, std 0.5.
  3D: 28x28x28, 1 channel, scaled to [0,1]; AdrenalMNIST3D and VesselMNIST3D are
      multiplied by a random scalar in training and by 0.5 at evaluation.
Loss: BCE-with-logits for ChestMNIST (multi-label), cross-entropy otherwise.
Optimiser: Adam, lr 0.001, multiplied by 0.1 at 50% and 75% of the rounds.
Metrics: AUC and ACC from the official medmnist evaluator functions.
"""
import argparse, copy, csv, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

D2 = ['pathmnist', 'chestmnist', 'dermamnist', 'octmnist', 'pneumoniamnist', 'retinamnist',
      'breastmnist', 'bloodmnist', 'tissuemnist', 'organamnist', 'organcmnist', 'organsmnist']
D3 = ['organmnist3d', 'nodulemnist3d', 'adrenalmnist3d', 'fracturemnist3d', 'vesselmnist3d', 'synapsemnist3d']
SHAPE = {'adrenalmnist3d', 'vesselmnist3d'}
ORGAN = {'organamnist', 'organcmnist', 'organsmnist', 'organmnist3d'}
# flag: (paper AUC, paper ACC, my 5-run mean AUC, my 5-run mean ACC) from steps (a) and (b)
BASE = {
    'pathmnist': (.989, .892, .9906, .8877), 'chestmnist': (.773, .948, .7709, .9474),
    'dermamnist': (.912, .731, .9077, .7289), 'octmnist': (.958, .776, .9582, .7632),
    'pneumoniamnist': (.962, .884, .9506, .8452), 'retinamnist': (.716, .511, .7068, .5000),
    'breastmnist': (.866, .842, .8552, .8141), 'bloodmnist': (.997, .950, .9975, .9551),
    'tissuemnist': (.932, .680, .9298, .6738), 'organamnist': (.998, .947, .9969, .9348),
    'organcmnist': (.993, .911, .9935, .9131), 'organsmnist': (.975, .785, .9740, .7711),
    'organmnist3d': (.994, .883, .9948, .8984), 'nodulemnist3d': (.875, .847, .8773, .8471),
    'adrenalmnist3d': (.828, .745, .8553, .7577), 'fracturemnist3d': (.725, .494, .7210, .5250),
    'vesselmnist3d': (.907, .918, .8772, .9084), 'synapsemnist3d': (.851, .795, .8471, .8114),
}


# ----------------------------------------------------------------------------- model
class MultiNorm(nn.Module):
    """One batch-norm per slot; `cur` selects the slot for the current dataset."""
    def __init__(self, c, slot_dims):
        super().__init__()
        self.bns = nn.ModuleList([nn.BatchNorm2d(c) if d == 2 else nn.BatchNorm3d(c) for d in slot_dims])
        self.cur = 0

    def forward(self, x):
        return self.bns[self.cur](x)


class SharedConv(nn.Module):
    """A k x k kernel stored once in 2D form.
    4D input (image): ordinary 2D convolution.
    5D input (volume): ACS convolution - the output channels are split into three
    groups applied in the axial, coronal and sagittal planes (Yang et al., 2021)."""
    def __init__(self, cin, cout, k, stride=1):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, cin, k, k))
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        self.k, self.stride, self.pad = k, stride, k // 2
        a = cout // 3 + (1 if cout % 3 > 0 else 0)
        c = cout // 3 + (1 if cout % 3 > 1 else 0)
        self.split = (a, c)

    def forward(self, x):
        w, s, p = self.weight, self.stride, self.pad
        if x.dim() == 4:
            return F.conv2d(x, w, None, s, p)
        if self.k == 1:
            return F.conv3d(x, w.unsqueeze(2), None, s, 0)
        a, c = self.split
        ya = F.conv3d(x, w[:a].unsqueeze(2), None, s, (0, p, p))
        yc = F.conv3d(x, w[a:a + c].unsqueeze(3), None, s, (p, 0, p))
        ys = F.conv3d(x, w[a + c:].unsqueeze(4), None, s, (p, p, 0))
        return torch.cat([ya, yc, ys], 1)


def native3d(cin, cout, k, stride=1):
    return nn.Conv3d(cin, cout, k, stride, k // 2, bias=False)


class Bottleneck(nn.Module):
    def __init__(self, cin, planes, stride, conv, norm):
        super().__init__()
        self.c1, self.n1 = conv(cin, planes, 1), norm(planes)
        self.c2, self.n2 = conv(planes, planes, 3, stride), norm(planes)
        self.c3, self.n3 = conv(planes, planes * 4, 1), norm(planes * 4)
        self.has_down = stride != 1 or cin != planes * 4
        if self.has_down:
            self.cd, self.nd = conv(cin, planes * 4, 1, stride), norm(planes * 4)

    def forward(self, x):
        o = F.relu(self.n1(self.c1(x)))
        o = F.relu(self.n2(self.c2(o)))
        o = self.n3(self.c3(o))
        s = self.nd(self.cd(x)) if self.has_down else x
        return F.relu(o + s)


def make_stages(conv, norm):
    layers, cin = [], 64
    for planes, blocks, stride in [(64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)]:
        for b in range(blocks):
            layers.append(Bottleneck(cin, planes, stride if b == 0 else 1, conv, norm))
            cin = planes * 4
    return nn.Sequential(*layers)


class JointNet(nn.Module):
    """ResNet-50 [3,4,6,3] trunk, per-dataset norm and heads.
    2D stem as torchvision (7x7 stride 2 + max-pool); 3D stem as the authors'
    28-pixel ResNet (3x3x3 stride 1, no max-pool)."""
    def __init__(self, flags, dims, ncls, kind='shared', bn='dataset', untie=False, share_organ=True,
                 projector=False):
        super().__init__()
        self.flags, self.dims = list(flags), list(dims)
        n = len(flags)
        if bn == 'dataset':
            self.slot, slot_dims = list(range(n)), list(dims)
        else:  # one batch-norm per rank
            uniq = sorted(set(dims))
            self.slot, slot_dims = [uniq.index(d) for d in dims], uniq
        norm = lambda c: MultiNorm(c, slot_dims)
        conv = native3d if kind == 'native3d' else SharedConv
        self.has2, self.has3 = 2 in dims, 3 in dims
        if self.has2:
            self.stem2, self.sn2 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), norm(64)
        if self.has3:
            self.stem3, self.sn3 = nn.Conv3d(1, 64, 3, 1, 1, bias=False), norm(64)
        self.untie = untie and self.has2 and self.has3
        self.stages = make_stages(conv, norm)
        if self.untie:
            self.stages3 = make_stages(conv, norm)
        # heads
        self.hidx, heads, organ_head = [], [], None
        for f, c in zip(flags, ncls):
            if share_organ and f in ORGAN:
                if organ_head is None:
                    organ_head = len(heads); heads.append(nn.Linear(2048, c))
                self.hidx.append(organ_head)
            else:
                self.hidx.append(len(heads)); heads.append(nn.Linear(2048, c))
        self.heads = nn.ModuleList(heads)
        self.proj = nn.Sequential(nn.Linear(2048, 2048), nn.ReLU(inplace=True), nn.Linear(2048, 256)) if projector else None
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        self.norm_list = [m for m in self.modules() if isinstance(m, MultiNorm)]

    def set_domain(self, d):
        s = self.slot[d]
        for m in self.norm_list:
            m.cur = s

    def features(self, x, d):
        self.set_domain(d)
        if x.dim() == 4:
            x = F.max_pool2d(F.relu(self.sn2(self.stem2(x))), 3, 2, 1)
            x = self.stages(x)
        else:
            x = F.relu(self.sn3(self.stem3(x)))
            x = self.stages3(x) if self.untie else self.stages(x)
        return x.flatten(2).mean(2)

    def forward(self, x, d):
        h = self.features(x, d)
        return self.heads[self.hidx[d]](h), h


# ------------------------------------------------------------------------------ data
class DS:
    def __init__(self, flag, dev, root=None):
        import medmnist
        from medmnist import INFO
        info = INFO[flag]
        cls = getattr(medmnist, info['python_class'])
        self.flag, self.task, self.ncls = flag, info['task'], len(info['label'])
        self.dim = 3 if flag in D3 else 2
        self.multilabel = 'multi-label' in self.task
        self.x, self.y, self.yt = {}, {}, {}
        root = root or os.path.join(os.path.expanduser('~'), '.medmnist')
        os.makedirs(root, exist_ok=True)
        kw = {'root': root}
        for sp in ('train', 'val', 'test'):
            ds = cls(split=sp, download=True, **kw)
            imgs = np.ascontiguousarray(ds.imgs)
            self.scale = 255.0 if imgs.max() > 1.5 else 1.0
            self.x[sp] = torch.from_numpy(imgs).to(dev)
            y = np.asarray(ds.labels)
            self.y[sp] = y
            self.yt[sp] = (torch.from_numpy(y).float() if self.multilabel
                           else torch.from_numpy(y.reshape(-1)).long()).to(dev)
        self.n = {sp: len(self.x[sp]) for sp in self.x}

    def prep(self, xb, train):
        x = xb.float() / self.scale
        if self.dim == 2:
            x = x[:, None].expand(-1, 3, -1, -1) if x.dim() == 3 else x.permute(0, 3, 1, 2)
            x = (x - 0.5) / 0.5
            return F.interpolate(x.contiguous(), scale_factor=8, mode='nearest')
        x = x[:, None]
        if self.flag in SHAPE:
            x = x * (torch.rand(x.size(0), 1, 1, 1, 1, device=x.device) if train else 0.5)
        return x


def augment3d(x, flip=True, max_shift=2):
    """x: (B, 1, D, H, W). One random shift per batch (zero padding), independent flips per volume and axis."""
    m = max_shift
    x = F.pad(x, (m, m, m, m, m, m))
    o = torch.randint(0, 2 * m + 1, (3,))
    D, H, W = x.shape[2] - 2 * m, x.shape[3] - 2 * m, x.shape[4] - 2 * m
    x = x[:, :, o[0]:o[0] + D, o[1]:o[1] + H, o[2]:o[2] + W]
    if flip:
        for ax in (2, 3, 4):
            mask = torch.rand(x.size(0), device=x.device) < 0.5
            x = torch.where(mask[:, None, None, None, None], x.flip(ax), x)
    return x.contiguous()


def batch_stream(n, bs, dev):
    while True:
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if idx.numel() >= 2:
                yield idx


def metrics(y_true, y_score, task):
    try:
        from medmnist.evaluator import getAUC, getACC
        return float(getAUC(y_true, y_score, task)), float(getACC(y_true, y_score, task))
    except Exception:
        try:
            from sklearn.metrics import roc_auc_score, accuracy_score
            yt = np.asarray(y_true).squeeze(); ys = np.asarray(y_score).squeeze()
            if task == 'multi-label, binary-class':
                auc = float(np.mean([roc_auc_score(yt[:, i], ys[:, i]) for i in range(ys.shape[1])]))
                acc = float(np.mean([accuracy_score(yt[:, i], ys[:, i] > 0.5) for i in range(ys.shape[1])]))
            elif task == 'binary-class':
                s = ys[:, -1] if ys.ndim == 2 else ys
                auc, acc = float(roc_auc_score(yt, s)), float(accuracy_score(yt, s > 0.5))
            else:
                auc = float(np.mean([roc_auc_score((yt == i).astype(float), ys[:, i]) for i in range(ys.shape[1])]))
                acc = float(accuracy_score(yt, ys.argmax(1)))
            return auc, acc
        except Exception:
            return float('nan'), float('nan')


@torch.no_grad()
def evaluate(net, data, split, amp, limit=None):
    net.eval()
    out = {}
    for d, ds in enumerate(data):
        n = ds.n[split] if not limit else min(limit, ds.n[split])
        bs = 512 if ds.dim == 2 else 64
        ps = []
        for i in range(0, n, bs):
            xb = ds.prep(ds.x[split][i:min(i + bs, n)], False)
            with torch.amp.autocast('cuda', enabled=amp):
                logit, _ = net(xb, d)
            if amp and not bool(torch.isfinite(logit).all()):  # half-precision overflow: repeat the batch in full precision
                with torch.amp.autocast('cuda', enabled=False):
                    logit, _ = net(xb.float(), d)
            p = torch.sigmoid(logit.float()) if ds.multilabel else torch.softmax(logit.float(), 1)
            ps.append(p.cpu())
        out[ds.flag] = metrics(ds.y[split][:n], torch.cat(ps).numpy(), ds.task)
    return out


def mean_auc(res):
    v = [a for a, _ in res.values() if a == a]
    return float(np.mean(v)) if v else float('nan')


@torch.no_grad()
def ema_update(teacher, student, m):
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(m).add_(ps.detach(), alpha=1 - m)
    for bt, bs in zip(teacher.buffers(), student.buffers()):
        if bt.dtype.is_floating_point:
            bt.mul_(m).add_(bs, alpha=1 - m)
        else:
            bt.copy_(bs)


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['j12', 'j6', 'j6_acs', 'j18', 'j18_untied'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--rounds', type=int, default=0, help='0 = choose from --hours after the first round')
    ap.add_argument('--hours', type=float, default=7.5)
    ap.add_argument('--max_rounds', type=int, default=100)
    ap.add_argument('--schedule', default='cyclic', choices=['cyclic', 'mixed'])
    ap.add_argument('--umin', type=int, default=20, help='minimum batches per dataset per round')
    ap.add_argument('--umax', type=int, default=150, help='maximum batches per dataset per round (0 = full epoch)')
    ap.add_argument('--bn', default='dataset', choices=['dataset', 'shared'])
    ap.add_argument('--no_share_organ', action='store_true')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--bs2d', type=int, default=128)
    ap.add_argument('--bs3d', type=int, default=32)
    ap.add_argument('--ema', type=float, default=0.9, help='teacher momentum, applied after each dataset visit')
    ap.add_argument('--lam', type=float, default=0.0, help='weight of the student-teacher consistency loss')
    ap.add_argument('--eval_every', type=int, default=2)
    ap.add_argument('--no_amp', action='store_true')
    ap.add_argument('--root', default=None)
    ap.add_argument('--wd', type=float, default=0.0, help='decoupled weight decay (AdamW); 0 = Adam as before')
    ap.add_argument('--aug', action='store_true', help='3D training batches: random shift of up to 2 voxels; random flips except organ datasets (left/right classes)')
    ap.add_argument('--dstop', type=int, default=0, help='stop gradient steps on a dataset after this many evaluations without a better validation AUC (0 = off)')
    ap.add_argument('--only', default='', help='comma-separated dataset flags: train on these only (one flag = single-task training with this code)')
    ap.add_argument('--smoke', action='store_true', help='2 batches per dataset, 1 round, small evaluation')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    logf = open(os.path.join(args.out, 'log.txt'), 'a')

    def log(*a):
        s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
        print(s, flush=True); logf.write(s + '\n'); logf.flush()

    if os.path.exists(os.path.join(args.out, 'DONE')) and not args.smoke:
        log('already finished:', args.out); return
    t0 = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    assert torch.cuda.is_available(), 'no GPU visible'
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    amp = not args.no_amp
    log('args', json.dumps(vars(args)))
    log('gpu', torch.cuda.get_device_name(0), 'torch', torch.__version__)
    json.dump(vars(args), open(os.path.join(args.out, 'config.json'), 'w'), indent=1)

    flags = {'j12': D2, 'j6': D3, 'j6_acs': D3, 'j18': D2 + D3, 'j18_untied': D2 + D3}[args.model]
    if args.only:
        flags = [f for f in flags if f in args.only.split(',')]
        assert flags, 'no dataset left after --only'
    data = []
    for f in flags:
        ds = DS(f, dev, args.root); data.append(ds)
        log(f'data {f:16s} dim {ds.dim} task {ds.task:26s} classes {ds.ncls:2d} train/val/test {ds.n["train"]}/{ds.n["val"]}/{ds.n["test"]}')
    dims = [ds.dim for ds in data]
    net = JointNet(flags, dims, [ds.ncls for ds in data],
                   kind='native3d' if args.model == 'j6' else 'shared', bn=args.bn,
                   untie=args.model == 'j18_untied', share_organ=not args.no_share_organ,
                   projector=args.lam > 0).to(dev)
    teacher = copy.deepcopy(net)
    for p in teacher.parameters():
        p.requires_grad_(False)
    log('parameters (M):', round(sum(p.numel() for p in net.parameters()) / 1e6, 2))
    opt = (torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd) if args.wd > 0
           else torch.optim.Adam(net.parameters(), lr=args.lr))
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    bs = [args.bs2d if d == 2 else args.bs3d for d in dims]
    full = [math.ceil(ds.n['train'] / b) for ds, b in zip(data, bs)]
    u = [max(f, args.umin) if args.umax <= 0 else min(max(f, args.umin), args.umax) for f in full]
    if args.smoke:
        u = [2] * len(u)
    streams = [batch_stream(ds.n['train'], b, dev) for ds, b in zip(data, bs)]
    i2 = [i for i, d in enumerate(dims) if d == 2]; i3 = [i for i, d in enumerate(dims) if d == 3]
    order = []
    for k in range(max(len(i2), len(i3))):  # alternate 2D and 3D visits
        if k < len(i2): order.append(i2[k])
        if k < len(i3): order.append(i3[k])
    log('batches per round:', {f: n for f, n in zip(flags, u)}, 'total', sum(u))

    def train_batch(d):
        ds = data[d]
        idx = next(streams[d])
        xb, yb = ds.prep(ds.x['train'][idx], True), ds.yt['train'][idx]
        if args.aug and ds.dim == 3:
            xb = augment3d(xb, flip='organ' not in ds.flag)
        with torch.amp.autocast('cuda', enabled=amp):
            logit, h = net(xb, d)
            loss = (F.binary_cross_entropy_with_logits(logit.float(), yb) if ds.multilabel
                    else F.cross_entropy(logit.float(), yb))
            if args.lam > 0:
                with torch.no_grad():
                    teacher.eval(); ht = teacher.proj(teacher.features(xb, d).float())
                loss = loss + args.lam * F.mse_loss(net.proj(h.float()), ht)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        return float(loss.detach())

    stopped, dbest, dbad = set(), [-1.0] * len(flags), [0] * len(flags)

    def step(d):
        """A training step, or for a stopped dataset a forward pass that only keeps its batch-norm statistics current."""
        if d not in stopped:
            losses[flags[d]].append(train_batch(d)); return
        ds = data[d]
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=amp):
            net(ds.prep(ds.x['train'][next(streams[d])], True), d)

    # ---- smoke check: one set of weights really serves both ranks
    if args.smoke and args.model == 'j18':
        d2, d3 = i2[0], i3[0]
        x3 = data[d3].prep(data[d3].x['val'][:8], False)
        net.train()  # batch statistics: the 3D norm slots have no running statistics yet
        w0 = net.stages[0].c2.weight.detach().clone()
        with torch.no_grad():
            before = net(x3, d3)[0].float().clone()
        l2, tries = float('nan'), 0
        while tries < 12:  # mixed precision may skip the first steps while its gradient scale settles
            l2 = train_batch(d2); tries += 1
            if float((net.stages[0].c2.weight.detach() - w0).abs().max()) > 0:
                break
        log('steps taken before the first weight update:', tries, '| gradient scale now', float(scaler.get_scale()))
        with torch.no_grad():
            after = net(x3, d3)[0].float()
        dw = float((net.stages[0].c2.weight.detach() - w0).abs().max())
        delta = float((after - before).abs().max())
        ok = dw > 0 and delta > 0 and bool(torch.isfinite(after).all()) and math.isfinite(l2)
        log('TIED-WEIGHT CHECK: 2D loss', round(l2, 4), '| shared 3x3 weight moved by', dw,
            '| 3D output moved by', delta, '| 3D output finite', bool(torch.isfinite(after).all()),
            'PASS' if ok else 'FAIL')
        assert ok

    # ---- resume
    R = args.rounds if args.rounds > 0 else None
    start, best_s, best_t, hist = 0, -1.0, -1.0, []
    last = os.path.join(args.out, 'last.pt')
    if os.path.exists(last) and not args.smoke:
        ck = torch.load(last, map_location=dev, weights_only=False)
        net.load_state_dict(ck['net']); teacher.load_state_dict(ck['teacher']); opt.load_state_dict(ck['opt'])
        start, best_s, best_t, hist, R = ck['round'], ck['best_s'], ck['best_t'], ck['hist'], ck['R']
        log('resumed at round', start, 'of', R)
    if args.smoke:
        R = 1
    limit = 256 if args.smoke else None

    r = start
    while R is None or r < R:
        tr0 = time.time()
        lr = args.lr
        if R is not None:
            lr = args.lr * (0.1 if r >= 0.5 * R else 1) * (0.1 if r >= 0.75 * R else 1)
        for g in opt.param_groups:
            g['lr'] = lr
        net.train()
        losses = {f: [] for f in flags}
        if args.schedule == 'cyclic':
            for d in order:
                for _ in range(u[d]):
                    step(d)
                ema_update(teacher, net, args.ema)
        else:  # same batches, shuffled across datasets
            seq = np.random.permutation(np.repeat(np.arange(len(u)), u))
            step_m = args.ema ** (len(order) / max(len(seq), 1))
            for d in seq:
                step(int(d))
                ema_update(teacher, net, step_m)
        t_tr = time.time() - tr0
        ml = float(np.mean([np.mean(v) for v in losses.values() if v] or [float('nan')]))
        do_eval = (r + 1) % args.eval_every == 0 or R is None or (R is not None and r + 1 >= R)
        t_ev = 0.0
        if do_eval:
            e0 = time.time()
            vs, vt = evaluate(net, data, 'val', amp, limit), evaluate(teacher, data, 'val', amp, limit)
            t_ev = time.time() - e0
            ms, mt = mean_auc(vs), mean_auc(vt)
            hist.append({'round': r + 1, 'lr': lr, 'loss': ml, 'val_auc_student': ms, 'val_auc_teacher': mt,
                         'student': vs, 'teacher': vt, 'train_s': t_tr, 'eval_s': t_ev})
            for d, f in enumerate(flags):
                a = vs[f][0]
                if a == a and a > dbest[d] + 1e-4:
                    dbest[d], dbad[d] = a, 0
                else:
                    dbad[d] += 1
                if args.dstop > 0 and d not in stopped and dbad[d] >= args.dstop:
                    stopped.add(d)
                    log(f'dataset stop: {f} at round {r + 1} (best validation AUC {dbest[d]:.4f}, {args.dstop} evaluations ago); its head is frozen from here')
            hist[-1]['stopped'] = [flags[d] for d in sorted(stopped)]
            if ms > best_s:
                best_s = ms; torch.save(net.state_dict(), os.path.join(args.out, 'best_student.pt'))
            if mt > best_t:
                best_t = mt; torch.save(teacher.state_dict(), os.path.join(args.out, 'best_teacher.pt'))
            log(f'round {r + 1}/{R} lr {lr:g} loss {ml:.4f} val-AUC student {ms:.4f} (best {best_s:.4f}) '
                f'teacher {mt:.4f} (best {best_t:.4f}) train {t_tr / 60:.1f} min eval {t_ev / 60:.1f} min')
            json.dump(hist, open(os.path.join(args.out, 'history.json'), 'w'))
        else:
            log(f'round {r + 1}/{R} lr {lr:g} loss {ml:.4f} train {t_tr / 60:.1f} min')
        if R is None:  # choose the number of rounds from the time budget
            used = time.time() - t0
            reserve = 4 * t_ev + 300
            per = t_tr + t_ev / args.eval_every
            R = int(max(5, min(args.max_rounds, 1 + (args.hours * 3600 - used - reserve) // per)))
            log(f'time budget {args.hours} h -> {R} rounds (about {per / 60:.1f} min per round)')
        r += 1
        if not args.smoke:
            torch.save({'net': net.state_dict(), 'teacher': teacher.state_dict(), 'opt': opt.state_dict(),
                        'round': r, 'best_s': best_s, 'best_t': best_t, 'hist': hist, 'R': R}, last + '.tmp')
            os.replace(last + '.tmp', last)

    # ---- test with the best-validation student and teacher
    res = {}
    for name, model in (('student', net), ('teacher', teacher)):
        p = os.path.join(args.out, f'best_{name}.pt')
        if os.path.exists(p):
            model.load_state_dict(torch.load(p, map_location=dev))
        res[name] = evaluate(model, data, 'test', amp, limit)
    rows = []
    for f in flags:
        pa, pc, ma, mc = BASE[f]
        (sa, sc), (ta, tc) = res['student'][f], res['teacher'][f]
        rows.append({'dataset': f, 'paper_auc': pa, 'paper_acc': pc, 'single_task_auc': ma, 'single_task_acc': mc,
                     'student_auc': round(sa, 5), 'student_acc': round(sc, 5), 'teacher_auc': round(ta, 5),
                     'teacher_acc': round(tc, 5), 'teacher_gain_auc': round(ta - ma, 5), 'teacher_gain_acc': round(tc - mc, 5)})
        log(f'TEST {f:16s} student {sa:.4f}/{sc:.4f} teacher {ta:.4f}/{tc:.4f} single-task {ma:.4f}/{mc:.4f} '
            f'gain {ta - ma:+.4f}/{tc - mc:+.4f}')
    tag = 'smoke_' if args.smoke else ''
    with open(os.path.join(args.out, tag + 'results.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump({'args': vars(args), 'rounds': R, 'best_val_auc_student': best_s, 'best_val_auc_teacher': best_t,
               'hours': (time.time() - t0) / 3600, 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
               'test': res}, open(os.path.join(args.out, tag + 'results.json'), 'w'), indent=1)
    log('mean test AUC  student', round(mean_auc(res['student']), 4), 'teacher', round(mean_auc(res['teacher']), 4),
        'single-task', round(float(np.mean([BASE[f][2] for f in flags])), 4))
    if args.smoke:
        log('SMOKE TEST PASSED - the full run can be started')
    else:
        open(os.path.join(args.out, 'DONE'), 'w').write(time.strftime('%Y-%m-%d %H:%M:%S'))
        log('finished in', round((time.time() - t0) / 3600, 2), 'hours')


if __name__ == '__main__':
    main()
