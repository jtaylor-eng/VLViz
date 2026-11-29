import json, sys, collections
from PIL import Image, ImageDraw
d = json.load(open(sys.argv[1]))
imgs = {i['id']: i for i in d['images']}
anns = collections.defaultdict(list)
crowd = collections.defaultdict(list)
for a in d['annotations']:
    if a.get('iscrowd'): crowd[a['image_id']].append(a); continue
    if a['bbox'][2] > 1 and a['bbox'][3] > 1: anns[a['image_id']].append(a)
G = 16
tot = on_own = on_same = on_any = unl = 0
for iid, im in imgs.items():
    W, H = im['width'], im['height']
    A = anns[iid]
    masks = []
    for a in A:
        m = Image.new('L', (W, H), 0); dr = ImageDraw.Draw(m)
        for poly in a['segmentation']:
            if len(poly) >= 6: dr.polygon(poly, fill=1)
        masks.append(m)
    for r in range(G):
        for c in range(G):
            x, y = (c + .5) / G * W, (r + .5) / G * H
            best = None
            for k, a in enumerate(A):
                bx, by, bw, bh = a['bbox']
                if bx <= x <= bx + bw and by <= y <= by + bh and (best is None or bw * bh < A[best]['bbox'][2] * A[best]['bbox'][3]):
                    best = k
            if best is None: unl += 1; continue
            tot += 1
            px = (min(int(x), W - 1), min(int(y), H - 1))
            inside = [masks[k].getpixel(px) for k in range(len(A))]
            on_own += inside[best]
            on_same += any(inside[k] and A[k]['category_id'] == A[best]['category_id'] for k in range(len(A)))
            on_any += any(inside)
print(f"images {len(imgs)}  tokens/grid {G}x{G}")
print(f"labelled tokens {tot}  unlabelled {unl}  frac labelled {tot/(tot+unl):.3f}")
print(f"center on assigned instance mask: {on_own/tot:.3f}")
print(f"center on any mask of assigned class: {on_same/tot:.3f}")
print(f"center on any object mask: {on_any/tot:.3f}")
