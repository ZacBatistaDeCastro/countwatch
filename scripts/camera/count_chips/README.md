Trains `countwatch/camera/bets.onnx`, the network that counts the chips in a pile. Every chip is drawn by `synth.py`; no photo or film is used. Needs PyTorch.

```
python synth.py 60000 1000000 train3.npz     # pictures, first seed, file
python synth.py 4000 0 val3.npz
python train.py 12                           # passes over the data. Writes net3.pt
python export.py net3.pt bets.onnx
```

The file here was trained in three rounds, each starting from the one before, so one run will not give exactly the same network.

`crops/` does the same for `countwatch/camera/piles.onnx`, the network that sees the whole pile and marks which pixels belong to which chip:

```
cd crops
python synth.py 60000 1000000 a              # pictures, first seed, name
python synth.py 2000 0 val3
python train.py weights.pt 6 0.002 - a       # file, passes, learning rate, start from (- is nothing), data
python export.py weights.pt piles.onnx
```

It was also trained in several rounds, so one run will not give the same network.
