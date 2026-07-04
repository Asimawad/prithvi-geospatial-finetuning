# prithvi-geospatial-finetuning

Fine-tuning **Prithvi**, the IBM/NASA geospatial foundation model, for an Earth-
observation segmentation task — mapping **burn scars** from Harmonized Landsat–
Sentinel (HLS) imagery — using IBM's `terratorch` library and PyTorch Lightning.

The problem this addresses: labelled satellite data is scarce and expensive, so
training segmentation models from scratch is hard. A pretrained geospatial
foundation model (Prithvi, a ViT pretrained on HLS) lets you fine-tune a strong
model on a small labelled set. This notebook is my hands-on walk-through of that
workflow.

## Context

I worked through this during the **AI in Climate programme at AIMS South Africa**
(African Institute for Mathematical Sciences), 2025, taught by **Shruti Nath**
and **Neil Hart**, as part of moving my machine-learning background toward AI for
climate and Earth observation.

## What's in here / what's mine

```
notebooks/
  Prithvi_Finetuning.ipynb   # cleaned copy of the fine-tuning walk-through
```

- **`Prithvi_Finetuning.ipynb` — this follows the IBM `terratorch` tutorial**,
  fine-tuning Prithvi on the **HLS Burn Scars** dataset. The workflow (download
  the dataset, build the Prithvi ViT backbone from the `terratorch` registry,
  wrap it in a `SemanticSegmentationTask` with an FCN decoder, and train with a
  PyTorch Lightning `Trainer`) comes from IBM's tutorial and NASA-IMPACT's
  `hls-foundation-os` configuration. What's mine here is the practical experience
  of running it end-to-end and the cleaned, documented version in this repo — not
  the model, the dataset, or the reference training recipe.

> **Honesty note.** Nothing has been fabricated. Notebook outputs were cleared
> during cleaning (this also shrank the file from ~16 MB to a few KB), so any
> figures or metrics you see after running it are produced by your own run. The
> normalisation statistics in the notebook are taken from NASA-IMPACT's public
> `burn_scars` config (referenced inline), not measured by me. Training is set
> to a single epoch as a demo, so it is a workflow demonstration rather than a
> tuned result.

## Methods / tools

- **Foundation model:** Prithvi ViT (`timm_prithvi_vit_100`), pretrained on HLS,
  loaded from the `terratorch` `BACKBONE_REGISTRY`.
- **Framework:** `terratorch` (`GenericNonGeoSegmentationDataModule`,
  `SemanticSegmentationTask`, `EncoderDecoderFactory`, FCN decoder) on top of
  **PyTorch** and **PyTorch Lightning**.
- **Task:** binary semantic segmentation (burn scar vs. background), 6 HLS bands
  (Blue, Green, Red, NIR-narrow, SWIR-1, SWIR-2), cross-entropy + auxiliary head.
- **Data / augmentation:** `rioxarray` for reading GeoTIFFs, `albumentations` for
  crops/transforms, TensorBoard for monitoring.
- **Dataset:** HLS Burn Scars (`ibm-nasa-geospatial/hls_burn_scars`, ~5 GB).

## How to run

This is GPU-heavy and downloads ~5 GB of imagery, so a machine with a CUDA GPU
(or Google Colab, where it originated) is recommended.

```bash
# 1. Environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# terratorch is installed from GitHub main inside the notebook, or directly:
pip install git+https://github.com/IBM/terratorch.git

# 2. Launch the notebook and run the cells top to bottom
jupyter lab notebooks/Prithvi_Finetuning.ipynb
```

The notebook downloads the HLS Burn Scars dataset into `data/HLSBurnScars/` on
first run (this and the training outputs/checkpoints are git-ignored). Training
is capped at one epoch for demonstration; raise `max_epochs` in the `Trainer`
for a real run.

## Acknowledgements / references

- **IBM/NASA Prithvi** geospatial foundation model and the **`terratorch`**
  library: https://github.com/IBM/terratorch
- **HLS Burn Scars** dataset:
  https://huggingface.co/datasets/ibm-nasa-geospatial/hls_burn_scars
- NASA-IMPACT `hls-foundation-os` (source of the band statistics and reference
  config): https://github.com/NASA-IMPACT/hls-foundation-os
- The **AI in Climate programme at AIMS South Africa** and its instructors,
  **Shruti Nath** and **Neil Hart**.

## Why this matters to me

I'm Sudanese, and I've already applied Earth observation to agriculture at home —
Sentinel-2 crop classification and field monitoring in the rain-fed, drought-
exposed El Gezira region. Geospatial foundation models like Prithvi are exactly
the tool I want to bring to bear on climate challenges in **Sudan**: land-cover
and change mapping, drought and burn/flood monitoring, and impact assessment
where labelled data is scarce.
