import os, json
from collections import defaultdict
import pandas as pd

ROOT = r'E:/scenes/val_scenes'
META = r'E:/v1.0-trainval_meta/v1.0-trainval'
MIN_PTS = 5

GROUPS = {
    'two_wheelers': (['bicycle', 'motorcycle'], 3),
    'pedestrian':   (['pedestrian'], 3),
    'heavy':        (['truck', 'bus', 'trailer'], 2),
    'cars':         (['car'], 2),
}

CLASS_MAP = {
    'vehicle.car': 'car', 'vehicle.truck': 'truck',
    'vehicle.bus.bendy': 'bus', 'vehicle.bus.rigid': 'bus',
    'vehicle.trailer': 'trailer', 'vehicle.construction': 'construction_vehicle',
    'human.pedestrian.adult': 'pedestrian', 'human.pedestrian.child': 'pedestrian',
    'human.pedestrian.construction_worker': 'pedestrian',
    'human.pedestrian.police_officer': 'pedestrian',
    'vehicle.motorcycle': 'motorcycle', 'vehicle.bicycle': 'bicycle',
    'movable_object.trafficcone': 'traffic_cone', 'movable_object.barrier': 'barrier',
}
CLASSES = sorted(set(CLASS_MAP.values()))


def load(name):
    return json.load(open(os.path.join(META, name + '.json')))


val_names = {d for d in os.listdir(ROOT) if d.startswith('scene-')}
scenes = {s['token']: s for s in load('scene') if s['name'] in val_names}
sample2scene = {s['token']: s['scene_token'] for s in load('sample') if s['scene_token'] in scenes}
category = {c['token']: c['name'] for c in load('category')}
inst_cls = {i['token']: CLASS_MAP.get(category[i['category_token']]) for i in load('instance')}

n_frames = defaultdict(int)
for sc in sample2scene.values():
    n_frames[sc] += 1

objs = defaultdict(lambda: defaultdict(int))
insts = defaultdict(lambda: defaultdict(set))
for a in load('sample_annotation'):
    sc = sample2scene.get(a['sample_token'])
    cls = inst_cls.get(a['instance_token'])
    if sc is None or cls is None:
        continue
    if a['num_lidar_pts'] + a['num_radar_pts'] < MIN_PTS:
        continue
    objs[sc][cls] += 1
    insts[sc][cls].add(a['instance_token'])

rows = []
for tok, s in scenes.items():
    r = {'scene': s['name'], 'description': s['description'], 'frames': n_frames[tok]}
    for c in CLASSES:
        r[f'{c}_per_frame'] = objs[tok][c] / max(n_frames[tok], 1)
        r[f'{c}_instances'] = len(insts[tok][c])
    rows.append(r)
df = pd.DataFrame(rows).sort_values('scene')
df.to_csv('scene_stats.csv', index=False)

chosen = {}
for group, (cls_list, n) in GROUPS.items():
    df['score'] = sum(df[f'{c}_per_frame'] for c in cls_list)
    cand = df[~df['scene'].isin(chosen)].sort_values('score', ascending=False).head(n)
    for _, r in cand.iterrows():
        chosen[r['scene']] = group
        inst_info = {c: int(r[f'{c}_instances']) for c in cls_list}
        print(f"{group:13s} {r['scene']}  gęstość={r['score']:.1f}/klatkę  "
              f"obiekty={inst_info}  | {r['description']}")

json.dump(chosen, open('selected_scenes.json', 'w'), indent=2)