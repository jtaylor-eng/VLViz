import json, sys, collections
d = json.load(open(sys.argv[1]))
imgs = {i['id']: i for i in d['images']}
anns = collections.defaultdict(list)
for a in d['annotations']:
    if not a.get('iscrowd') and a['bbox'][2] > 1 and a['bbox'][3] > 1: anns[a['image_id']].append(a)
G = 16
cats = sorted({c['id'] for c in d['categories']}); C = len(cats); ix = {c: i for i, c in enumerate(cats)}
conf = [[0] * C for _ in range(C)]
for iid, im in imgs.items():
    W, H = im['width'], im['height']; A = anns[iid]; labels = []
    for r in range(G):
        for c in range(G):
            x, y = (c + .5) / G * W, (r + .5) / G * H; best = None
            for k, a in enumerate(A):
                bx, by, bw, bh = a['bbox']
                if bx <= x <= bx + bw and by <= y <= by + bh and (best is None or bw * bh < A[best]['bbox'][2] * A[best]['bbox'][3]): best = k
            if best is not None: labels.append(ix[A[best]['category_id']])
    if not labels: continue
    maj = collections.Counter(labels).most_common(1)[0][0]
    for l in labels: conf[l][maj] += 1
tp = [conf[i][i] for i in range(C)]; sup = [sum(conf[i]) for i in range(C)]; pred = [sum(conf[j][i] for j in range(C)) for i in range(C)]
f1 = [2 * tp[i] / (sup[i] + pred[i]) for i in range(C) if sup[i]]
print(f"majority-label-per-image oracle: token acc {sum(tp)/sum(sup):.3f}  macro-F1 {sum(f1)/len(f1):.3f}")
