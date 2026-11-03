import os
import pickle
import pandas as pd
from tqdm import tqdm

from config import Config
from Scene import Scene
from Results.ResultBuilder import ResultBuilder
from tools.ThresholdAnalysis import ThresholdAnalysis

OUT = r'E:/run_exact'
os.makedirs(OUT, exist_ok=True)

cfg = Config(detr_score_threshold=0.0, adatrack_score_threshold=0.0,
             output_dir=OUT, selected_scenes=[], visualize=False)

FRAMES = os.path.join(OUT, 'frames.pkl')

if os.path.exists(FRAMES):
    with open(FRAMES, 'rb') as f:
        frames = pickle.load(f)
else:
    scene_dirs = sorted(d for d in os.listdir(cfg.path)
                        if os.path.isdir(os.path.join(cfg.path, d))
                        and d.startswith('scene-')
                        and os.path.exists(os.path.join(cfg.path, d, 'results_nusc_detr3d.json'))
                        and os.path.exists(os.path.join(cfg.path, d, 'results_nusc.json')))
    print(len(scene_dirs), 'scen')

    frames = {'DETR': [], 'ADATRACK': []}
    for d in tqdm(scene_dirs, desc='Candidates'):
        sc = Scene(os.path.join(cfg.path, d), cfg, ResultBuilder.CLASS_MAP)
        sc.build_scene()
        frames['DETR']     += sc.frames_for_sweep(sc.detr_data)
        frames['ADATRACK'] += sc.frames_for_sweep(sc.adatrack_data)

    with open(FRAMES, 'wb') as f:
        pickle.dump(frames, f)

ta = ThresholdAnalysis(cfg, ResultBuilder.CLASS_MAP)
sweeps = {k: ta.sweep_exact(v) for k, v in frames.items()}
ta.export(sweeps, os.path.join(OUT, 'THRESHOLDS'))

for k, sw in sweeps.items():
    print(k)
    print(sw[sw.Score_thr.round(2) == 0.5][['Class', 'Sys', 'GT', 'TP', 'Precision', 'Recall', 'F1']].to_string(index=False))