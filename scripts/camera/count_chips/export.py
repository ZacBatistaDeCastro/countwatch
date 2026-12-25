import torch,sys
from train import Net
n=Net(); n.load_state_dict(torch.load(sys.argv[1])); n.eval()
torch.onnx.export(n,torch.zeros(1,3,94,64),sys.argv[2],input_names=['strip'],output_names=['count'],opset_version=17,dynamo=False)
import onnxruntime as o,numpy as np
v=np.load('val3.npz'); s=o.InferenceSession(sys.argv[2]); x=v['x'][:300]
p=[s.run(None,{'strip':a.transpose(2,0,1)[None].astype('float32')/255})[0][0].argmax()+1 for a in x]; print('onnx exact',(np.array(p)==v['n'][:300]).mean())
