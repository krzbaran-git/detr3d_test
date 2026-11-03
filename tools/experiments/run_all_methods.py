import os
import json
import random

from config import Config
from Results.ResultBuilder import ResultBuilder

PATH = r'E:/scenes/val_scenes'
RUNS_DIR = r'E:/runs'
N_SCENES = 40
SEED = 42

RUNS = {
    '3d':         dict(matching='3d'),
    '2d':         dict(matching='2d'),
    'bev':        dict(matching='bev'),
    'dist':       dict(matching='dist', dist_order='distance'),
    'dist_score': dict(matching='dist', dist_order='score'),
}

if __name__ == '__main__':
    all_scenes = sorted(d for d in os.listdir(PATH) if d.startswith('scene-'))
    if N_SCENES:
        random.seed(SEED)
        scenes = tuple(sorted(random.sample(all_scenes, N_SCENES)))
    else:
        scenes = tuple(all_scenes)

    os.makedirs(RUNS_DIR, exist_ok=True)
    with open(os.path.join(RUNS_DIR, 'scenes.json'), 'w') as f:
        json.dump(scenes, f, indent=2)

    for name, kw in RUNS.items():
        print(f'=== {name} ({len(scenes)} scen) ===')
        cfg = Config(path=PATH,
                     selected_scenes=scenes,
                     output_dir=os.path.join(RUNS_DIR, name),
                     detr_score_threshold=0.3,
                     adatrack_score_threshold=0.3,
                     visualize=False,
                     **kw)
        ResultBuilder(cfg).build()