import sys, glob, numpy as np
from PIL import Image
files = sorted(glob.glob(sys.argv[1] + '/*.jpg'))[:1000]
for G in (16, 24):
    p = 224 // G; R = G * p
    X = np.stack([np.asarray(Image.open(f).convert('RGB').resize((R, R), Image.BICUBIC), dtype=np.float32) / 255 for f in files])
    t = X.reshape(len(X), G, p, G, p, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, p * p * 3)
    mu = t.mean(0)
    sst = ((t - mu) ** 2).sum()
    pm = t.reshape(-1, p * p, 3).mean(1, keepdims=True)
    sse = ((t.reshape(-1, p * p, 3) - pm) ** 2).sum()
    print(f"grid {G}x{G} ({p}px cells): patch-mean oracle R2 = {1 - sse / sst:.3f}")
