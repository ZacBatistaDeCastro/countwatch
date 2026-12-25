"""usage: export.py weights.pt piles.onnx"""
import sys

import torch
from model import Net

n = Net()
n.load_state_dict(torch.load(sys.argv[1]))
n.eval()
torch.onnx.export(n, (torch.zeros(1, 3, 208, 96), torch.tensor([50.])), sys.argv[2], input_names=['crop', 'half'], output_names=['count', 'levels'], opset_version=17, dynamo=False)
