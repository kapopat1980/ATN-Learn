#!/bin/bash
for cfg in "0.1 0.5" "0.1 0.8" "0.05 0.8" "0.05 0.5"; do set -- $cfg
python3 atn_learn.py --mode main --seed0 400 --seeds 10 --learners 60 --ablation --beta $1 --ts_v $1 --lam $2 --out test_b$1_l$2 >/dev/null 2>&1
done
echo done > test_done.txt
