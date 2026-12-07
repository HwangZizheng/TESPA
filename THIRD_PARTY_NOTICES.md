# Third-party notices

This repository bundles or adapts code from the following projects. Their
licenses apply to those components; the MIT license in `LICENSE` covers the
remaining files.

## TR-Rules

- Files: `tespa/_tr_rules/**`
- Source: https://github.com/JasonLee-22/TR-Rules (commit 2a0c4b6f)
- License: MIT, Copyright (c) 2023 JasonLee-22
- The original license text is kept verbatim in `tespa/_tr_rules/LICENSE`.

## INFER

- Files: `tespa/infer_cpp/**`, `tespa/infer_model.py`, `tespa/infer_complex.py`
- Source: https://github.com/JasonLee-22/INFER
- These files adapt the published INFER implementation so that the INFER
  baseline reported in our paper can be reproduced with the same splits and
  evaluation protocol. They are included for research reproducibility only.
  The upstream repository does not currently state a license; please cite the
  INFER paper and contact the original authors before reusing these files in
  another work.

## External models and data (not redistributed here)

- RE-GCN benchmark splits: https://github.com/Lee-zix/RE-GCN
- MESH: https://github.com/Applied-Machine-Learning-Lab/MESH-TKGR
- Llama-2-7B: used locally to export MESH semantic inputs. Model weights are
  not redistributed and remain subject to the Meta Llama 2 license.
- ICEWS and GDELT: public event datasets; see the citations in the paper.
