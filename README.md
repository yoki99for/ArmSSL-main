# ArmSSL
This repository provides the implementation for our paper *ArmSSL: Adversarial Robust Black-Box Watermarking for Self-Supervised Learning Pre-trained Encoders*. We train a SimCLR encoder with a ResNet-18 backbone on CIFAR-10, embed a watermark, and verify ownership through either encoder representations (EaaS) or downstream class probabilities (MLaaS).

## Before you start

Run the commands in order from the repository root. Enter the directory once and stay there for all eight steps.

```bash
cd ArmSSL-main
```

Use Bash and Python 3.8.10. We recommend a CUDA-capable GPU for training. The commands below install the package versions used to verify the supplied checkpoints. If your environment already has a compatible GPU build of PyTorch and torchvision, keep that pair.

```bash
pip install -r requirements.txt
```

The scripts use GPU 0 by default. The times below come from a reference run on AutoDL and depend on the hardware. Training and evaluation can overwrite existing checkpoints, logs, and CSVs at the same paths. Use a separate working copy to preserve the reference files.

## 1. Prepare the datasets

```bash
python3 prepare_datasets.py
```

[prepare_datasets.py](prepare_datasets.py) downloads and organizes the four datasets under `./dataset/`. On AutoDL, running from `/root/autodl-tmp/ArmSSL-main/` places them in `/root/autodl-tmp/ArmSSL-main/dataset/`.

| Dataset | Expected location under `dataset/` | Downstream training and evaluation |
| --- | --- | --- |
| CIFAR-10 | `cifar-10-batches-py/` | Random 30% of training data, last 1,000 test images |
| CINIC-10 | `cinic/test/` | Disjoint random subsets of 15,000 and 1,000 images from this split |
| STL-10 | `stl10_binary/` | Full labeled training split, last 1,000 test images |
| GTSRB | `gtsrb/GTSRB/Training/` and `Testing/` | Training images and labeled test images |

To check an existing installation, run `python3 prepare_datasets.py --verify_only`. If the CINIC-10 download fails, supply a local archive with `python3 prepare_datasets.py --datasets cinic --cinic_archive /path/to/CINIC-10.tar.gz`.

## 2. Train the clean encoder

```bash
python3 train_simclr_clean.py
```

[train_simclr_clean.py](train_simclr_clean.py) trains [ResNet-18](SimCLR/model_resnet18.py) with SimCLR for 500 epochs on CIFAR-10. It evaluates weighted k-nearest-neighbor (kNN) accuracy each epoch and saves the checkpoint with the lowest training loss.

| Output | Path |
| --- | --- |
| Clean encoder | `./results_clean/simclr_best_clean_encoder.pth` |
| Training log | `./results_clean/train_simclr_clean.txt` |


## 3. Embed the ArmSSL watermark

```bash
python3 train_simclr_armssl.py
```

[train_simclr_armssl.py](train_simclr_armssl.py) loads the clean encoder from Step 2 and fine-tunes it for 26 epochs. The owner uses 200 **probing pairs** from CIFAR-10 class 0. Each pair contains a normalized image and a copy padded with a two-pixel zero border. The [embedding objective](SimCLR/simclr_utils.py) preserves ordinary image representations while encouraging the two members of each pair to produce dissimilar representations.

| Output | Path |
| --- | --- |
| ArmSSL encoder | `./results_armssl/simclr-armssl-watermark-encoder.pth` |
| Training log | `./results_armssl/train_simclr_armssl.txt` |
| Probing sample indices | `./results_armssl/shadow_dir/shadow_indices.json` |
| Clean and watermarked image pairs | `./results_armssl/shadow_dir/shadow_pairs.pt` |


## 4. Verify ownership in EaaS and MLaaS

### 4.1 EaaS — verify the encoder

```bash
python3 SimCLR/ownership_EaaS.py
```

The [Encoder as a Service verifier](SimCLR/ownership_EaaS.py) checks both encoders from Steps 2 and 3. It measures one minus the absolute cosine similarity between each pair of representations. It also reports kNN accuracy on CIFAR-10.

Check `./results_armssl/results_ownership/EaaS_ownership_result.csv` for two rows. The reference run with 200 pairs produced the following results.


### 4.2 MLaaS — adapt the ArmSSL encoder to downstream tasks

```bash
python3 downstream_finetune.py
```

[downstream_finetune.py](downstream_finetune.py) runs all four tasks sequentially. Each task starts from the same ArmSSL encoder from Step 3 and trains a separate [classifier](SimCLR/model_downstream.py). Checkpoints and per-dataset logs are saved in `./results_armssl/armssl_downstream/`.


```bash
python3 downstream_finetune.py
```

### 4.3 MLaaS — verify the downstream classifiers

The [Machine Learning as a Service verifier](SimCLR/ownership_MLaaS.py) loads the checkpoints from `./results_armssl/armssl_downstream/`. Choose one command according to the tasks completed in Step 4.2.

```bash
# Default verification on CIFAR-10 only
python3 SimCLR/ownership_MLaaS.py

# Full verification on all four downstream tasks
python3 SimCLR/ownership_MLaaS.py
```

Both commands write `./results_armssl/results_ownership/MLaaS_ownership_result.csv`. 

**Interpreting both ownership tests.** Each verifier uses a one-sided, one-sample t-test to assess whether the mean discrepancy exceeds 0.15. A p-value at or below 0.05 yields `WATERMARKED`. The label `CLEAN` means the test did not reject the null hypothesis.

## 5. Vary the number of probing pairs

Use the models from Steps 2–4 to compare ownership verification with **20, 50, 100, and 200 pairs**. Each run takes the first *N* pairs in the saved order. The loop skips repeated kNN evaluation and saves eight separate CSVs in `./results_armssl/results_ownership/`.

```bash
for n in 20 50 100 200; do
  python3 SimCLR/ownership_EaaS.py --num_pairs "${n}" --skip_knn \
    --output_csv "./results_armssl/results_ownership/EaaS_ownership_result_${n}.csv"
  python3 SimCLR/ownership_MLaaS.py --datasets cifar10 cinic stl10 gtsrb --num_pairs "${n}" \
    --output_csv "./results_armssl/results_ownership/MLaaS_ownership_result_${n}.csv"
done
```

## 6. Watermark removal attacks

Run these experiments independently after Step 3. Each script loads the original ArmSSL encoder, applies one removal method, verifies the resulting encoder under EaaS, then trains and verifies four downstream classifiers under MLaaS. These runs include downstream training even if Step 4 has already completed.

```bash
python3 watermark_removal/finetune_attack.py
python3 watermark_removal/overwriting_attack.py
python3 watermark_removal/unlearning_attack.py
```

## 7. Watermark detection attacks

Run [DECREE](watermark_detector/decree_detector.py) on the original ArmSSL encoder from Step 3 and [MM-BD](watermark_detector/mm_bd_detector.py) on the classifiers from Step 4.2. Both detectors operate without the owner's probing pairs.

```bash
# DECREE
python3 watermark_detector/decree_detector.py

# MM-BD
python3 watermark_detector/mm_bd_detector.py
```

Both scripts save logs and CSVs in `results_watermark_detector/`.

| Detector | Required inputs | How to read the result |
| --- | --- | --- |
| DECREE | ArmSSL encoder and `watermark_detector/data/cifar10/test.npz` | In `decree_results.csv`|
| MM-BD | CIFAR-10, CINIC-10, and STL-10 classifiers from Step 4.2 | In `mm_bd_results.csv`. |

DECREE saves an image in `decree_triggers/` when it finds a qualifying trigger. MM-BD saves per-class margin arrays in `mm_bd_margins/`.


Use these commands instead of the two commands above to direct all detector outputs to `./watermark_detector/`.

```bash
python3 watermark_detector/decree_detector.py \
  --output_txt ./watermark_detector/decree_results.txt \
  --output_csv ./watermark_detector/decree_results.csv

python3 watermark_detector/mm_bd_detector.py \
  --output_txt ./watermark_detector/mm_bd_results.txt \
  --output_csv ./watermark_detector/mm_bd_results.csv \
  --save_dir ./watermark_detector/mm_bd_margins
```

</details>


## 8. bash run_armssl.sh

After preparing the datasets and training the clean encoder, you can run all ArmSSL experiments sequentially, including watermark embedding, ownership verification, downstream fine-tuning, watermark removal, and watermark detection, with a single command:

```bash
bash run_armssl.sh
```


## 9. Clean reference experiments

Use the clean encoder from Step 2 as a control. These commands save clean-model results separately so you can compare them with the ArmSSL results from Steps 4 and 7.

### 9.1 Encoder ownership

The EaaS CSV from Step 4.1 already includes the clean encoder. Use its `CLEAN` verdict and kNN accuracy as the reference. No additional encoder training is required.

### 9.2 Downstream accuracy and MLaaS ownership

```bash
python3 downstream_finetune.py \
  --model_path ./results_clean/simclr_best_clean_encoder.pth \
  --output_dir ./results_clean/clean_downstream

python3 SimCLR/ownership_MLaaS.py --datasets cifar10 cinic stl10 gtsrb \
  --model_dir ./results_clean/clean_downstream \
  --output_csv ./results_clean/results_ownership/MLaaS_ownership_result.csv
```

Compare `Final Test Accuracy` in each `<dataset>_finetune.txt` log under `./results_clean/clean_downstream/` and `./results_armssl/armssl_downstream/`. Check the clean MLaaS CSV for false positives. A `WATERMARKED` verdict on a clean classifier counts as a false positive.

### 9.3 Detection on clean models

```bash
python3 watermark_detector/decree_detector.py \
  --encoder_path ./results_clean/simclr_best_clean_encoder.pth \
  --output_txt ./results_watermark_detector/decree_clean_results.txt \
  --output_csv ./results_watermark_detector/decree_clean_results.csv

python3 watermark_detector/mm_bd_detector.py \
  --model_dir ./results_clean/clean_downstream \
  --output_txt ./results_watermark_detector/mm_bd_clean_results.txt \
  --output_csv ./results_watermark_detector/mm_bd_clean_results.csv
```
