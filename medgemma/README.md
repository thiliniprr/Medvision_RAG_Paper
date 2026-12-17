# medgemma arm

Self-contained copy of the study code for the **medgemma** retriever. See the
top-level README for setup, data and the full workflow. Quick start:

```bash
MEDVISION_MODELS=medgemma MEDVISION_STAGE1_ONLY=1 bash run_study.sh train medgemma mimic
MEDVISION_MODELS=medgemma MEDVISION_STAGE1_ONLY=1 bash run_study.sh train medgemma roco
python3 eval_grid.py --retriever medgemma --dataset mimic --root .
python3 eval_grid.py --retriever medgemma --dataset roco  --root .
python3 tools/base_retrieval.py --model medgemma --dataset mimic
python3 tools/base_retrieval.py --model medgemma --dataset roco
```
