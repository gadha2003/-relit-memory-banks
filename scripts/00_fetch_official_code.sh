#!/usr/bin/env bash
# Download MVTec's official helper code into third_party/ (gitignored, about 26 KB in total).
# Links found on the MVTec dataset pages on 2026-12-04:
#   MVTec AD 2 page -> "Download code utils" (dataset class, submission checker, runtime/memory snippet)
#   MVTec AD page   -> "Download the evaluation code" (AU-PRO / PRO curve; the MVTec AD 2 README points here)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party/mvtec_ad2_code_utils third_party/mvtec_ad_evaluation
curl -sSfL -o third_party/mvtec_ad2_code_utils/MVTecAD2_public_code_utils.tar.gz \
  https://mvtec-datasets.com/datasets/mvtec_ad2/MVTecAD2_public_code_utils.tar.gz
tar -xzf third_party/mvtec_ad2_code_utils/MVTecAD2_public_code_utils.tar.gz -C third_party/mvtec_ad2_code_utils
curl -sSfL -o third_party/mvtec_ad_evaluation/mvtec_ad_evaluation.tar.xz \
  https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_ad_evaluation.tar.xz
tar -xJf third_party/mvtec_ad_evaluation/mvtec_ad_evaluation.tar.xz -C third_party/mvtec_ad_evaluation
echo "done: third_party/mvtec_ad2_code_utils/MVTecAD2_public_code_utils, third_party/mvtec_ad_evaluation/mvtec_ad_evaluation"
