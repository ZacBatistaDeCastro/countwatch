import numpy as np,torch,torch.nn as nn,time,sys
torch.set_num_threads(4); torch.manual_seed(0); rng=np.random.default_rng(0)
ch=torch.channels_last
def cb(a,b,s=(1,1)): return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class Net(nn.Module):
    """Convolutions that keep the height at first, as counting needs it; then one score per number of chips."""
    def __init__(s):
        super().__init__()
        s.f=nn.Sequential(nn.Conv2d(5,24,(5,5),(1,4),2,bias=False),nn.BatchNorm2d(24),nn.ReLU(),cb(24,32),cb(32,48,(1,2)),cb(48,48),cb(48,64,(2,2)),cb(64,64),cb(64,96,(2,1)),cb(96,96))
        s.h=nn.Sequential(nn.Flatten(),nn.Dropout(.2),nn.Linear(96*24*4,96),nn.ReLU(),nn.Linear(96,12))
        r=torch.linspace(-1,1,94)[None,None,:,None].expand(1,1,94,64); c=torch.linspace(-1,1,64)[None,None,None].expand(1,1,94,64); s.register_buffer('pos',torch.cat([r,c],1).clone())
    def forward(s,strip):
        m=strip.mean((2,3),keepdim=True); q=((strip-m)**2).mean((1,2,3),keepdim=True).sqrt()+.03
        x=(strip-m)/q
        return s.h(s.f(torch.cat([x,s.pos.expand(x.shape[0],-1,-1,-1)],1)))
if __name__=='__main__':
    d=np.load('train3.npz'); X=d['x']; N=d['n']; v=np.load('val3.npz'); VX=torch.from_numpy(v['x'].transpose(0,3,1,2)).float()/255; VN=v['n']
    net=Net(); print(sum(p.numel() for p in net.parameters()))
    E=int(sys.argv[1]); B=128; steps=E*(len(X)//B); o=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=.02); sc=torch.optim.lr_scheduler.OneCycleLR(o,1.5e-3,steps,pct_start=.15); t=time.time()
    for e in range(E):
        net.train(); p=rng.permutation(len(X)); L=0
        for k in range(len(X)//B):
            i=np.sort(p[k*B:k*B+B]); x=X[i]
            if rng.random()<.5: x=x[:,:,::-1]
            x=x[...,rng.permutation(3)] if rng.random()<.5 else x
            x=torch.from_numpy(np.ascontiguousarray(x.transpose(0,3,1,2))).float()/255
            l=nn.functional.cross_entropy(net(x),torch.from_numpy(N[i]-1).long(),label_smoothing=.03); o.zero_grad(); l.backward(); o.step(); sc.step(); L+=l.item()
        net.eval()
        with torch.no_grad(): q=torch.cat([net(VX[j:j+250]) for j in range(0,len(VX),250)]).argmax(1).numpy()+1
        s=VN<=4
        print(e,round(L/(k+1),3),'exact',(q==VN).mean().round(3),'within1',(abs(q-VN)<=1).mean().round(3),'n<=4',(q==VN)[s].mean().round(3),round(time.time()-t),flush=True)
        torch.save(net.state_dict(),'net3.pt')
