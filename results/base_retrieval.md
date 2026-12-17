# Paired i2t/t2i self-retrieval: base vs fine-tuned encoders

Protocol: 2,500-case seeded test sample per corpus (seed 20261213); chance R@1 = 0.0004.
"Base" = published backbone + untrained seeded projection (the state stage-1 training starts from).

| Retriever | Corpus | Base i2t R@1 | FT i2t R@1 | Base t2i R@1 | FT t2i R@1 |
|---|---|---|---|---|---|
| CLIP | MIMIC-CXR | 0.0004 | 0.0012 | 0.0004 | 0.0008 |
| CLIP | ROCOv2 | 0.0004 | 0.0020 | 0.0000 | 0.0072 |
| BLIP-2 | MIMIC-CXR | 0.0008 | 0.0024 | 0.0000 | 0.0036 |
| BLIP-2 | ROCOv2 | 0.0004 | 0.0944 | 0.0000 | 0.0776 |
| LLaVA-OV | MIMIC-CXR | 0.0004 | 0.0172 | 0.0004 | 0.0116 |
| LLaVA-OV | ROCOv2 | 0.0012 | 0.0708 | 0.0004 | 0.0688 |
| MedGemma | MIMIC-CXR | 0.0000 | 0.1456 | 0.0008 | 0.1320 |
| MedGemma | ROCOv2 | 0.0004 | 0.1268 | 0.0008 | 0.1208 |
