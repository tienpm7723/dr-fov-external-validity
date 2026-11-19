#!/usr/bin/env python
"""Download pretrained weights and time training/inference throughput per model on CPU."""
import sys, time, json
import torch, timm
torch.set_num_threads(int(sys.argv[1]))
models = sys.argv[2].split(",")
res = {}
for m in models:
    try:
        net = timm.create_model(m, pretrained=True, num_classes=1)
        opt = torch.optim.AdamW(net.parameters(), 1e-4)
        x = torch.randn(32, 3, 224, 224); y = torch.rand(32)
        net.train()
        for i in range(4):
            if i == 1: t = time.time()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x).squeeze(1), y)
            opt.zero_grad(); loss.backward(); opt.step()
        tr = 96 / (time.time() - t)
        net.eval()
        with torch.no_grad():
            net(x); t = time.time(); net(x); net(x); inf = 64 / (time.time() - t)
        ep_min = (2076 / tr + 531 / inf) / 60
        res[m] = dict(params_M=round(sum(p.numel() for p in net.parameters()) / 1e6, 1), train_img_s=round(tr, 1),
                      infer_img_s=round(inf, 1), min_per_epoch=round(ep_min, 1))
    except Exception as e:
        res[m] = dict(error=str(e)[:200])
    print(m, res[m], flush=True)
