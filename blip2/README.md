# blip2 arm

Self-contained copy of the study code for the **blip2** retriever. See the
top-level README for setup, data and the full workflow. Quick start:

```bash
MEDVISION_MODELS=blip2 MEDVISION_STAGE1_ONLY=1 bash run_study.sh train blip2 mimic
MEDVISION_MODELS=blip2 MEDVISION_STAGE1_ONLY=1 bash run_study.sh train blip2 roco
python3 eval_grid.py --retriever blip2 --dataset mimic --root .
python3 eval_grid.py --retriever blip2 --dataset roco  --root .
python3 tools/base_retrieval.py --model blip2 --dataset mimic
python3 tools/base_retrieval.py --model blip2 --dataset roco
```
