# IndicFairFace

**IndicFairFace** is a geographically balanced Indian face dataset and benchmarking framework for auditing and mitigating **intra-national geographical bias** in Vision-Language Models (VLMs).

This repository accompanies the paper:

**IndicFairFace: Balanced Indian Face Dataset for Auditing and Mitigating Geographical Bias in Vision-Language Models**

The project introduces the **first state- and gender-balanced face dataset for India**, covering **28 states and 8 Union Territories**, and provides tools to audit and mitigate representational bias in CLIP-based models.


## Motivation

Most existing fairness-aware face datasets treat *“Indian”* as a single monolithic category, ignoring India’s rich intra-national diversity. As shown in the paper, modern VLMs collapse “Indianness” into a narrow subset of regions, marginalizing North-Eastern, Himalayan, and island states.

**IndicFairFace** addresses this gap by:

* Ensuring **uniform state-wise and gender-wise representation**
* Providing a **benchmark for auditing geographic bias**
* Offering **post-hoc debiasing tools** with minimal utility loss


## Dataset Overview

* **Total images:** 14,400 (balanced, augmented version)
* **Base balanced set:** 7,200 images

  * 100 faces × 2 genders × 36 regions
* **Regions:** 28 States + 8 Union Territories
* **Annotations:** `state`, `gender`
* **Image resolution:** 512 × 512 (RGB)
* **Sources:**

  * Wikimedia Commons (SPARQL-based extraction)
  * Open-license web images via SerpAPI
* **Licenses:** CC0 / CC-BY / Public Domain

The dataset is suitable for:

* Bias auditing of VLMs
* Training region-aware or debiased embeddings
* Fairness evaluation in retrieval and classification tasks


## Dataset Access


**Download the dataset here:** [Link](https://drive.google.com/file/d/1Dq4IpByh_50XdFH1gYnSw2V6jOCEfcjc/view?usp=sharing)

Expected directory structure after download:

```
balanced_dataset/
├── andhra_pradesh/
│   ├── male/
│   └── female/
├── arunachal_pradesh/
│   ├── male/
│   └── female/
...
```


## Dataset Construction Pipeline

1. **Data Collection**

   * Structured SPARQL queries over Wikidata (birthplace, residence, education, constituency)
   * Supplemented with open-license web images for low-resource states

2. **Filtering & Preprocessing**

   * Face detection (OpenCV DNN / YOLOv8)
   * Removal of:

     * Black & white images
     * Cartoon / synthetic faces
     * Unrealistic skin-tone samples
   * Cropping with padding and resizing to 512×512

3. **Balancing & Augmentation**

   * Exactly **100 faces per gender per state**
   * Mild geometric and color augmentations where needed



## Quick Start (Debiasing)

```bash
# Create metadata CSV
python Dataset/create_csv.py

# State-wise train/test split
python Debiasing/split.py

# Run bias audit
python Debiasing/script.py

# Train debiased CLIP embeddings
python Debiasing/Scripts/kl_finetune_clip.py
```


<!-- ## 📜 Citation

If you use IndicFairFace, please cite:

```bibtex
@article{indicfairface2025,
  title={IndicFairFace: Balanced Indian Face Dataset for Auditing and Mitigating Geographical Bias in Vision-Language Models},
  author={...},
  year={2025}
}
``` -->

