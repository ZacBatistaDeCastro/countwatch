import torch, torch.nn as nn, math
H, W, RW, STEP, FRONT, LV = 208, 96, 30., 6., 140., 13
def cb(a, b, s=1, k=3, g=1): return nn.Sequential(nn.Conv2d(a, b, k, s, k // 2 if isinstance(k, int) else tuple(q // 2 for q in k), bias=False, groups=g), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
class Res(nn.Module):
    def __init__(s, c, k=3): super().__init__(); s.a = cb(c, c, k=k); s.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
    def forward(s, x): return torch.relu(x + s.b(s.a(x)))
class Net(nn.Module):
    """Crop (BGR 0..255) and half height of the face in rows -> logits of 1..12 chips, and per pixel (half size) which chip from the top."""
    def __init__(s, c=(24, 48, 80, 112)):
        super().__init__(); a, b, d, e = c
        s.register_buffer('col', ((torch.arange(W) - 47.5) / RW).view(1, 1, 1, W)); s.register_buffer('row', torch.arange(H).float().view(1, 1, H, 1))
        s.stem = nn.Sequential(cb(9, a, 2, 5), Res(a))
        s.d1 = nn.Sequential(cb(a, b, 2), Res(b), Res(b)); s.d2 = nn.Sequential(cb(b, d, 2), Res(d), Res(d)); s.d3 = nn.Sequential(cb(d, e, 2), Res(e), Res(e))
        s.l3 = nn.Conv2d(e, d, 1); s.u2 = cb(d, d); s.l2 = nn.Conv2d(d, b, 1); s.u1 = Res(b); s.l1 = nn.Conv2d(b, a, 1); s.u0 = cb(a, a); s.out = nn.Conv2d(a, LV, 1)
        s.p1 = nn.Conv2d(b, 16, 1); s.p3 = nn.Conv2d(e, 24, 1)
        s.head = nn.Sequential(nn.Linear(LV * 2 + 24 * 13 * 6 + 16 * 26, 128), nn.ReLU(inplace=True), nn.Dropout(.15), nn.Linear(128, 12))
    def geom(s, bh):
        bh = bh.view(-1, 1, 1, 1); u = s.col.expand(bh.shape[0], 1, H, W); w = (s.row - (FRONT - bh)) / bh; w = w.expand(-1, 1, H, W)
        q = torch.sqrt(u * u + w * w + 1e-6).clamp(max=2.5); i = (u.abs() < 1).float()
        v = (s.row - (FRONT - bh) - bh * torch.sqrt((1 - u * u).clamp(min=0))) / STEP
        a = i * (v > -1).float()
        return torch.cat([u, w.clamp(-2.5, 2.5), q, (v / 6).clamp(-2, 2), a * torch.sin(2 * math.pi * v), a * torch.cos(2 * math.pi * v)], 1)
    def forward(s, x, bh):
        x = x / 255.; m = x.mean((1, 2, 3), keepdim=True); q = ((x - m) ** 2).mean((1, 2, 3), keepdim=True).sqrt() + .03
        x0 = s.stem(torch.cat([(x - m) / q, s.geom(bh)], 1)); x1 = s.d1(x0); x2 = s.d2(x1); x3 = s.d3(x2)
        up = lambda t: torch.nn.functional.interpolate(t, scale_factor=2., mode='nearest')
        y2 = s.u2(x2 + up(s.l3(x3))); y1 = s.u1(x1 + up(s.l2(y2))); y0 = s.u0(x0 + up(s.l1(y1))); lev = s.out(y0).float()
        p = lev.softmax(1); f = [torch.log(p.sum((2, 3)) / 20 + .02), p.amax((2, 3)), s.p3(x3).flatten(1).float(), s.p1(y1).mean(3).flatten(1).float()[:, :0]]
        rows = torch.nn.functional.avg_pool2d(s.p1(y1), (2, 24)).flatten(1).float(); f[-1] = rows
        return s.head(torch.cat(f, 1)), lev
if __name__ == '__main__':
    import time; torch.set_num_threads(1); n = Net().eval(); print(sum(p.numel() for p in n.parameters()) * 4 / 1e6, 'MB'); x, b = torch.zeros(1, 3, H, W), torch.tensor([50.])
    with torch.no_grad():
        for _ in range(3): n(x, b)
        t = time.time(); [n(x, b) for _ in range(20)]; print((time.time() - t) * 50, 'ms')
    torch.set_num_threads(2); n.train(); x = torch.zeros(64, 3, H, W); b = torch.full((64,), 50.)
    for _ in range(4):
        t = time.time()
        with torch.autocast('cpu', torch.bfloat16): c, l = n(x, b); o = c.sum() + l.sum()
        o.backward(); print('train/s', 64 / (time.time() - t))
