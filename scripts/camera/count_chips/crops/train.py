"""usage: train.py out.pt epochs lr init|- shard..."""
import sys, time, numpy as np, torch, torch.nn as nn
from model import Net, W
torch.set_num_threads(2); torch.manual_seed(0); rng = np.random.default_rng(int(time.time()))
out, E, lr, init = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; S = sys.argv[5:]
D = [(np.load(s + '_x.npy', mmap_mode='r'), np.load(s + '_y.npy', mmap_mode='r'), np.load(s + '.npz')) for s in S]
D = [(x, y, z['n'], z['b']) for x, y, z in D]; idx = np.concatenate([np.c_[np.full(len(d[2]), i), np.arange(len(d[2]))] for i, d in enumerate(D)])
v = np.load('val3.npz'); VX, VY, VN, VB = np.load('val3_x.npy'), np.load('val3_y.npy'), v['n'], v['b']
net = Net(); ema = Net()
if init != '-': net.load_state_dict(torch.load(init))
ema.load_state_dict(net.state_dict())
BS = 64; steps = int(E * len(idx) / BS); dec = [p for p in net.parameters() if p.ndim > 1]; nod = [p for p in net.parameters() if p.ndim <= 1]
o = torch.optim.AdamW([dict(params=dec, weight_decay=.03), dict(params=nod, weight_decay=0)], lr); sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, steps, pct_start=.12, final_div_factor=100)
w = torch.ones(13); w[0] = .25; w[1] = .3; t = time.time(); print('samples', len(idx), 'steps', steps, flush=True)
def test(m):
    m.eval(); P = []; hit = [0, 0]
    with torch.no_grad():
        for j in range(0, len(VX), 100):
            c, l = m(torch.from_numpy(VX[j:j + 100].transpose(0, 3, 1, 2)).float(), torch.from_numpy(VB[j:j + 100])); P.append(c.argmax(1).numpy() + 1)
            y = torch.from_numpy(VY[j:j + 100]); k = y > 1; hit[0] += (l.argmax(1)[k] == y[k]).sum().item(); hit[1] += k.sum().item()
    q = np.concatenate(P); s = (VN >= 2) & (VN <= 5); return f'exact {(q == VN).mean():.3f} 2-5 {(q == VN)[s].mean():.3f} 6+ {(q == VN)[VN > 5].mean():.3f} within1 {(abs(q.astype(int) - VN) <= 1).mean():.3f} lower-chip px {hit[0] / hit[1]:.3f}'
order = np.concatenate([rng.permutation(len(idx)) for _ in range(int(E) + 1)]); acc = [0, 0, 0]
for k in range(steps):
    net.train(); I = idx[order[k * BS:k * BS + BS]]; I = I[np.lexsort((I[:, 1], I[:, 0]))]
    x = np.stack([D[a][0][i] for a, i in I]); y = np.stack([D[a][1][i] for a, i in I]); n = np.array([D[a][2][i] for a, i in I]); b = np.array([D[a][3][i] for a, i in I])
    x = torch.from_numpy(x.transpose(0, 3, 1, 2)).float(); y = torch.from_numpy(y).long(); n = torch.from_numpy(n).long() - 1; b = torch.from_numpy(b)
    if rng.random() < .5: x, y = x.flip(3), y.flip(2)
    if rng.random() < .5: x = x[:, rng.permutation(3).tolist()]
    if rng.random() < .3: x = torch.clamp(x + torch.randn(len(x), 1, 1, 1) * 12 + torch.randn_like(x) * 3, 0, 255)
    with torch.autocast('cpu', torch.bfloat16): c, l = net(x, b)
    c = c.float(); q = nn.functional.cross_entropy(l, y, weight=w); g = nn.functional.cross_entropy(c, n, label_smoothing=.02); loss = g + 1.5 * q
    o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.); o.step(); sc.step()
    with torch.no_grad():
        d = min(.998, (k + 1) / (k + 10))
        for a, z in zip(ema.state_dict().values(), net.state_dict().values()): a.lerp_(z, 1 - d) if a.is_floating_point() else a.copy_(z)
    acc = [acc[0] + g.item(), acc[1] + q.item(), acc[2] + (c.argmax(1) == n).float().mean().item()]
    if (k + 1) % 100 == 0: print(k + 1, *(round(z / 100, 3) for z in acc), round(time.time() - t), flush=True); acc = [0, 0, 0]
    if (k + 1) % 600 == 0 or k + 1 == steps: print('  VAL', test(ema), flush=True); torch.save(ema.state_dict(), out)
