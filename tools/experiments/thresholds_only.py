import os
import pandas as pd
from config import Config
from Results.ResultBuilder import ResultBuilder
from tools.ThresholdAnalysis import ThresholdAnalysis

RUNS = [r'E:\run_no_sys_filter_final_2']

for root in RUNS:
    cfg = Config(path=r'E:/scenes/val_scenes', output_dir=root)
    detr = pd.read_pickle(os.path.join(root, 'paired_detr.pkl'))
    ada = pd.read_pickle(os.path.join(root, 'paired_adatrack.pkl'))
    ta = ThresholdAnalysis(cfg, ResultBuilder.CLASS_MAP)
    sweeps = {'DETR': ta.sweep(detr), 'ADATRACK': ta.sweep(ada)}
    ta.export(sweeps, os.path.join(root, 'THRESHOLDS'))
    print('gotowe:', os.path.join(root, 'THRESHOLDS'))