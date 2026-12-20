# OD_Image_Scaling_AdaptiveRes

**Phase 2 item `AdaptiveInference` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| AdaptiveInference | M01 perception.detection | none (inference policy) | inference only | pass | 0.567 (1 seed) |

## Method

The multi-resolution CenterNet (OD_Image_Scaling_MultiRes) runs at 416 px and re-runs an image at 608 px only when it has a confident (>= 0.3) detection smaller than 48 px; reports mAP50, the fraction re-run and the relative compute against always-608.

Paper: Resolution-adaptive inference, e.g. Yang et al., Resolution Adaptive Networks, CVPR 2020 (arXiv:2003.07326)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| p2x_adaptive | 777 | pass | mAP50_FL36_36cls | 0.567 | - -> - | 0.01 | map50_416=0.538, map50_608=0.567, frac_rerun_608=0.914, rel_compute=1.382, peak_vram_gb=0.300 |

S verdict rule (S-infer / S-run): loads, runs on every sample with finite output, and the value is at least the job's minimum (stored in `results/<run>/result.json`); nothing is trained.

## Weights (Release v1.0)

No trained weights for this item; it is applied to the fp32 reference CenterNet released in [OD_Wave1_FL36](https://github.com/Statera-Workshop/OD_Wave1_FL36).

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python p2_extra.py --method adaptive --name p2x_adaptive --epochs 30 --lr 0.0001 --init $P2_ROOT/results/dynscale_ms/model.pth
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
