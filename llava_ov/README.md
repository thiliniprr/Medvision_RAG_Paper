# llava_ov arm

Self-contained copy of the study code for the **llava_ov** retriever. See the
top-level README for setup, data and the full workflow. Quick start:

```bash
MEDVISION_MODELS=llava_ov MEDVISION_STAGE1_ONLY=1 bash run_study.sh train llava_ov mimic
MEDVISION_MODELS=llava_ov MEDVISION_STAGE1_ONLY=1 bash run_study.sh train llava_ov roco
python3 eval_grid.py --retriever llava_ov --dataset mimic --root .
python3 eval_grid.py --retriever llava_ov --dataset roco  --root .
python3 tools/base_retrieval.py --model llava_ov --dataset mimic
python3 tools/base_retrieval.py --model llava_ov --dataset roco
```
