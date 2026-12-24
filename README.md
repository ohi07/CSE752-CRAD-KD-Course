# CSE752 | CRAD-KD on CIFAR

Can a MobileNetV2 student recover from a ResNet-34 teacher's errors under class imbalance? This course experiment compares supervised cross-entropy, vanilla distillation, CWTM-KD and CRAD-KD on matched training views. A separate IR50 run removes gradient conflict resolution (GCR).

## Course project

Abdur Rahman Ohi and Avishek Sengupta · BRAC University

[IEEE report](docs/CRAD-KD-IEEE.pdf) · [LaTeX source](docs/CRAD-KD-IEEE.tex) · [A1 landscape poster](docs/CRAD-KD-Poster.pdf)

Across four conditions, CRAD-KD lowered expected calibration error by 2.22 to 10.40 percentage points compared with vanilla KD. Vanilla KD led by 2.51 points in top-1 accuracy at IR50 and 1.95 points at IR100. The study used one seed.

## Windows quick start

Extract CRAD752 beside the existing research folder. Use Python 3.12 x64 with the Windows launcher, a CUDA 12.6 compatible NVIDIA driver, internet and approximately 25 GB free. Keep Windows awake. Give this job exclusive use of the GPU if the deadline is tight. The scripts use a local .venv and download CIFAR through torchvision. No previous weights or datasets are required.

| Launcher | Conditions | Teacher / student epochs | Initial batch | Runs | Epochs |
|---|---|---|---|---|---|
| START.bat | CIFAR-100 IR1, IR50, CIFAR-10 IR1, CIFAR-100 IR100 | 60 / 50 | 128 | 21 | 1,090 |
| SHORT.bat | First three conditions | 30 / 25 | 64 | 16 | 415 |

Choose one launcher. Each plan has independent checkpoints in results/full or results/short. Switching starts a separate experiment. The final IR100 condition extends the original three. Integer rounding gives 450 to 4 images per class at nominal IR100. Only IR50 includes NoGCR. A memory probe can reduce the batch to 32.

## Two-day workflow

1. Start one plan. Check the GPU name, finite losses and results/<plan>/progress.json after five epochs. For 40 training hours the full plan needs an average below 132 seconds per epoch, the short plan below 347 seconds. Epoch times vary by method and dataset. Reserve the remaining eight hours for setup, evaluation and writing.
2. Run PAUSE.bat while training and wait until the window reports a saved checkpoint before shutting down. Relaunch the same plan. An abrupt interruption may repeat the current epoch. Never launch two trainers in this folder.
3. The final report runs automatically. To export completed conditions early, pause first and use REPORT.bat or REPORT_SHORT.bat. Check REPORT.md, results.csv and paper_table.tex. The evidence ZIP in results includes predictions, histories, splits and graphics. Keep the original results folder for weights and recovery.
4. A complete full run has 21 metric rows and 30 distinct figures in both PNG and PDF. Short has 16 rows and 23 figures. For the presentation compare CRAD against the strongest baseline on accuracy, ECE and rare-class recall, then discuss IR50 with and without GCR. Report regressions as well as gains.

Run START.bat --no-cache to trade speed for disk space. For a synthetic pipeline check use START.bat --smoke. Synthetic files stay in smoke_only and must be excluded from findings. To run on CPU with matching CPU torch and torchvision installed, use python run.py --smoke. The real training path requires CUDA.

## Experimental protocol

- Fresh stratified split with 5,000 validation samples and the official 10,000 test samples. A geometric reduction from 450 to 9 images per class in class-ID order creates IR 50. This also reduces total training size. The exact indices are in split.npz. Test examples do not set the temperature or select checkpoints.
- Zero-padded random crop and horizontal flip, a reproducible epoch-specific shuffle and views shared across methods, channels-last GPU tensors and mixed precision. The 32x32 uint8 images are staged on the device to avoid Windows worker startup. SGD momentum 0.9, weight decay 0.0005, cosine decay. Initial LR at batch 64 is 0.05 for teacher and 0.025 for student, scaled by batch/64.
- For every fifth epoch and the final epoch, evaluate validation accuracy and retain the first best model. The teacher temperature and smoothed class competence are fitted on that validation set. In both long-tailed cases the class and instance gate uses running teacher prototypes and accuracy. Temperature is still estimated on validation data.
- CE uses hard targets. Vanilla KD and CWTM use KD weight 0.9 and temperature 4. CWTM weights by relative teacher confidence. CRAD uses KD weight 0.7, standardized logits at temperature 2, DKD coefficients 1 and 4, wrong-peak correction, reliability weights and conflict projection for the last two feature blocks and classifier. NoGCR disables only this projection. See src/losses/crad_kd.py and src/optim/gcr.py.
- The first distilled student saves the frozen teacher outputs in the exact shuffled sample order of each epoch, including features for both long-tailed cases. Later methods use the same seeded views and checkpoint ID. Do not mix cache files, edit transforms midway or swap teacher checkpoints. Resume saves weights, momentum, schedule, scaler, loss buffers and history. Shuffle and augmentation are regenerated by epoch. CUDA kernels may be nondeterministic.
- The console shows a current-run ETA and pooled progress every five epochs. Early estimates are sensitive to the current model and training size. The launcher never cuts epochs or changes the experiment queue to meet a time estimate.

## Reading the outputs
- results/<plan>/results.csv and paper_table.tex contain test metrics for the best validation checkpoints. Teacher rows are raw. temperature.csv in each condition separates raw and scaled teacher metrics. All accuracy, recall, F1, ACE and ECE columns use percentages. NLL uses natural logs. Missing values indicate undefined groups or inapplicable metrics.
- results/<plan>/figures/00_comparison shows the four primary student methods. Darker colors reflect better performance within a metric column. Each metric uses its own scale. Each condition has distribution, examples, learning curves, reliability, recall differences, row-normalized confusion and robustness plots. IR 50 adds the GCR ablation. Use vector PDFs in papers and 400 dpi PNGs for presentations.
- Reliability uses nonempty bins out of 15 equal-width confidence intervals. ECE weights the absolute gaps by sample count. ACE uses 15 equal-count groups. reliability_bins.csv contains support. Class recall groups use >100, 20 to 100, and <20 training examples. The bottom20 metric averages the lowest fifth of class recalls. Per-class results and raw confusion counts are also exported.
- Teacher error recovery is student accuracy conditional on incorrect raw teacher predictions, with a separate >=0.90 confidence subset. Noise robustness uses fixed Gaussian perturbations with SD 0.05, 0.10 and 0.15 on [0,1] pixels before normalization and after clipping. It is a limited stress test.
- Latency is median batch-one forward time over 50 synchronized AMP passes after ten warmups, excluding input transfer. MACs count Conv2d and Linear multiply-accumulates. Peak allocated GPU memory covers the run including cached data. Per-run seconds include testing and cache generation, so compare inference latency for deployment, not cache-dependent training time.
- This is a single-seed short-budget comparison. Avoid significance claims, claims about multiple teacher qualities or general corruption robustness. Only the projection component is ablated. The older 200-epoch results are outside this protocol.

Run CHECK.bat to audit the full run. For the short plan run `.venv\Scripts\python.exe verify.py results/short` from this directory.
