# CoOVD: Continual Open-Vocabulary Object Detection with Novel Concept Injection

NoInDet on [LLMDet](https://github.com/iSEE-Laboratory/LLMDet) Swin-T, with seven sequential tasks from [Novel-114](https://huggingface.co/datasets/zhangyupeng/Novel-114).

## Installation

Run the commands from the repository root on Linux with an NVIDIA GPU. Keep LLMDet in a sibling directory so its bundled `mmdet` and `llava` modules are available.

```bash
git clone https://github.com/iSEE-Laboratory/LLMDet.git ../LLMDet
git -C ../LLMDet checkout 53366243fba758ad3d7a042c0c1457dee91a02b2

conda create -n noindet python=3.11 -y
conda activate noindet
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install mmcv==2.2.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.2.0/index.html
```

## Data and weights

Download [Novel-114.zip](https://huggingface.co/datasets/zhangyupeng/Novel-114/tree/main) and extract it under `data/`. The archive already contains the `Novel-114/` directory. Use the per-task training and validation JSON files. For evaluation, also prepare [COCO 2017 validation images and annotations](https://cocodataset.org/#download).

```bash
mkdir -p data weights/bert-base-uncased
curl -fL https://huggingface.co/datasets/zhangyupeng/Novel-114/resolve/main/Novel-114.zip -o data/Novel-114.zip
unzip -q data/Novel-114.zip -d data
```

Use the official [LLMDet Tiny](https://huggingface.co/fushh7/LLMDet/tree/main) checkpoint and [BERT base uncased](https://huggingface.co/google-bert/bert-base-uncased). The preparation script extracts the detector weights from `tiny.pth`.

```bash
curl -fL https://huggingface.co/fushh7/LLMDet/resolve/main/tiny.pth -o weights/tiny.pth
for file in config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt; do
  curl -fL "https://huggingface.co/google-bert/bert-base-uncased/resolve/main/$file" -o "weights/bert-base-uncased/$file"
done
python prepare.py weights
```

```text
data/
  Novel-114/
    image/
    animals_25_train.json
    animals_25_val.json
    ...  (the other six pairs, including foods_24 and instruments_12)
  coco/
    val2017/
    annotations/instances_val2017.json
weights/
  bert-base-uncased/
  tiny.pth
  detector.pth
```

For existing installations, set `LLMDET_ROOT`, `NOVEL114_ROOT`, `COCO_ROOT`, `BERT_ROOT`, `LLMDET_TINY` or `DETECTOR_INIT` as needed. See [config.py](config.py) for the defaults.

## Common-100

The template [configs/common_100.txt](configs/common_100.txt) ships empty. Populate it once before training.

```bash
python prepare.py common
```

This samples 100 distinct names from the [OpenCLIP ImageNet-1K labels](https://github.com/mlfoundations/open_clip/blob/7d8fd0dac57c45b099a6bbf2190ff2abff9f003a/src/open_clip/zero_shot_metadata.py) and LLMDet's Objects365-v2 labels, excluding Novel-114 names. For offline setup, pass `--imagenet /path/to/zero_shot_metadata.py`. Alternatively, supply 100 distinct names, one per line, via `COMMON_100`. Keep the same file across all stages.

## Training and evaluation

The default settings use the last four BERT layers and the text projector, KPD ratio 0.5, AdamW with learning rate `5e-5`, and 24 epochs per stage. Batch size 2 with 8 accumulation steps gives a nominal effective batch size of 16.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py
CUDA_VISIBLE_DEVICES=0 python evaluate.py
```

Each stage starts from the preceding stage's final checkpoint. Use `python train.py --start N` to continue at the next unstarted stage. Set `WORK_DIR` to keep separate runs. For a final-stage evaluation only, use `python evaluate.py --stage 7`. Evaluation reports AP50:95 and AP50 using standard COCO evaluation without extra NMS.
