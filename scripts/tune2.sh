#!/bin/bash
for b in 0.05 0.1; do for l in 0.5 0.8; do
python3 atn_learn.py --mode main --seed0 300 --seeds 8 --learners 60 --ablation --beta $b --ts_v $b --lam $l --out val_b${b}_l${l} >/dev/null 2>&1
done; done
echo done > val2_done.txt
