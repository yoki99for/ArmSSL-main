#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/10] Embedding the ArmSSL watermark..."
python3 train_simclr_armssl.py

echo "[2/10] Verifying EaaS ownership and evaluating kNN accuracy..."
python3 SimCLR/ownership_EaaS.py

echo "[3/10] Fine-tuning the ArmSSL encoder on all four downstream datasets..."
python3 downstream_finetune.py

echo "[4/10] Verifying MLaaS ownership on CIFAR-10..."
python3 SimCLR/ownership_MLaaS.py

echo "[5/10] Evaluating ownership with different numbers of probing pairs..."
for n in 20 50 100 200; do
  echo "  EaaS verification with ${n} pairs..."
  python3 SimCLR/ownership_EaaS.py --num_pairs "${n}" --skip_knn \
    --output_csv "./results_armssl/results_ownership/EaaS_ownership_result_${n}.csv"

  echo "  MLaaS verification with ${n} pairs on all four datasets..."
  python3 SimCLR/ownership_MLaaS.py --datasets cifar10 cinic stl10 gtsrb --num_pairs "${n}" \
    --output_csv "./results_armssl/results_ownership/MLaaS_ownership_result_${n}.csv"
done

echo "[6/10] Running the fine-tuning attack..."
python3 watermark_removal/finetune_attack.py

echo "[7/10] Running the overwriting attack..."
python3 watermark_removal/overwriting_attack.py

echo "[8/10] Running the unlearning attack..."
python3 watermark_removal/unlearning_attack.py

echo "[9/10] Running DECREE on the ArmSSL encoder..."
python3 watermark_detector/decree_detector.py

echo "[10/10] Running MM-BD on the downstream classifiers..."
python3 watermark_detector/mm_bd_detector.py

echo "All ArmSSL experiment commands completed."
