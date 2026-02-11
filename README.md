# DAVE-DETR

**DAVE-DETR: Transformer-based Detection for Vulnerable Road Users
(VRUs) in Unstructured Traffic**

Official implementation of **DAVE-DETR**, a detector designed for
vulnerable road user detection in dense and unpredictable traffic
environments. DAVE-DETR is introduced alongside the **DAVE (Diverse
Atomic Visual Elements)** dataset.
https://huggingface.co/datasets/XijunWang/DAVE (COCO format)

------------------------------------------------------------------------

 <summary> Highlights</summary>

-   Transformer-based detector with structured query generation and redundancy reduction with class-agnostic NMS to improve proposal diversity and reduce duplicate detections in crowded VRU scenes.
-   Achieves state-of-the-art results on the DAVE benchmark, reaching 0.292 AP50 and 0.712 ARL, outperforming recent DETR-based detectors on vulnerable road user detection.


------------------------------------------------------------------------

## Detection Dataset Format

After downloading dataset, structure as below:

    dave/
     ├── frames/
     └── annotations/
          ├── dave_detection_annotations_train.json
          └── dave_detection_annotations_val.json

------------------------------------------------------------------------

## Installation
``` bash
git clone https://github.com/cyzhang39/Dave-DETR.git
cd Dave-DETR
```

Create environment:
``` bash
conda create -f environment.yml -n dave_detr
conda activate dave_detr
```


------------------------------------------------------------------------

## Training

Edit dataset paths in:

    configs/train_config.py

Then launch training:

``` bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch main.py # 0,1 for two GPUs
```

------------------------------------------------------------------------

## Evaluation

``` bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch test.py \
    --coco-path /path/to/dave \
    --model-config /path/to/model.py \
    --checkpoint /path/to/checkpoint.pth
```

------------------------------------------------------------------------

## Inference

``` bash
python inference.py \
    --image-dir images/ \
    --model-config /path/to/model.py \
    --checkpoint checkpoint.pth \
    --show-dir /outputs/path \
```

------------------------------------------------------------------------

## Benchmark Results
10 epoch on the DAVE dataset

| Method     | AP50 | AP50-95 | APS  | APM  | APL  | ARS  | ARM  | ARL  |
|------------|------|---------|------|------|------|------|------|------|
| DAVE-DETR  | **0.292** | **0.187** | **0.060** | **0.210** | **0.247** | **0.405** | **0.523** | **0.712** |

------------------------------------------------------------------------
