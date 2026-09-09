# 🩻 Multimodal Vision-Language Models for Fracture Image Captioning

### A Comprehensive Comparative Study on a Clinically Curated Fracture Radiograph Dataset

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![Medical Imaging](https://img.shields.io/badge/Domain-Medical%20Imaging-green)
![Vision Language](https://img.shields.io/badge/Task-Vision--Language%20Captioning-blueviolet)
![X-Ray](https://img.shields.io/badge/Modality-Fracture%20X--ray-lightgrey)
![Dataset](https://img.shields.io/badge/Dataset-710%20Image--Caption%20Pairs-informational)
![Best Model](https://img.shields.io/badge/Best%20Model-BLIP--Base-success)
![BLEU-4](https://img.shields.io/badge/Best%20BLEU--4-0.3529-brightgreen)
![METEOR](https://img.shields.io/badge/Best%20METEOR-0.5297-green)

This repository accompanies the study **“Automated Fracture Image Captioning Using Multimodal Vision-Language Models: A Comprehensive Comparative Study on a Clinically Curated Dataset.”**

The study investigates automated generation of natural-language descriptions from **fracture radiographs** using modern multimodal vision-language architectures.

A clinically curated dataset of **710 fracture X-ray and caption pairs** is used to systematically compare Transformer-based visual encoders, GPT-2 language decoders, and end-to-end vision-language pre-trained models under a unified experimental protocol.

The benchmark evaluates architectures based on:

- 📝 caption generation quality,
- 🧠 visual representation strategy,
- 🔗 vision-language alignment,
- ⚙️ decoder capacity,
- 📊 BLEU, METEOR, ROUGE-L, and CIDEr-like scores,
- 💾 parameter efficiency,
- ⏱️ training efficiency,
- ⚠️ convergence and failure behaviour.

---

# 🔎 Overview

Automated fracture captioning extends beyond conventional fracture detection or classification.

Instead of only predicting:

```text
Fracture Present / Absent
```

the goal is to generate a clinically descriptive natural-language caption from the radiograph.

Conceptually:

```text
Fracture X-Ray
      │
      ▼
Visual Encoder
      │
      ▼
Radiographic Feature Representation
      │
      ▼
Vision–Language Conditioning
      │
      ▼
Language Decoder
      │
      ▼
Generated Fracture Description
```

The generated text may describe information such as:

```text
Fracture Type
Anatomical Location
Displacement
Affected Bone
Radiographic Findings
```

This study focuses specifically on **musculoskeletal fracture radiographs**, a domain that has received considerably less attention than chest X-ray report generation.

---

# ✨ Main Contributions

## 🗂️ 1. Clinically Curated Fracture Captioning Dataset

The study uses a fracture radiograph captioning dataset collected from:

**Ibn Sina Medical College, Dhaka, Bangladesh**

The dataset contains:

```text
710 X-Ray–Caption Pairs
```

The captions were created by domain experts using a structured annotation protocol.

Each record contains:

```text
Radiograph
    +
Free-Text English Caption
```

describing relevant fracture characteristics.

The manuscript describes this as an expert-annotated fracture radiograph captioning dataset from a South Asian tertiary medical institution.

---

## 🧠 2. Multi-Architecture Vision-Language Benchmark

The study investigates a broad range of visual representation paradigms:

- Vision Transformer — ViT
- Swin Transformer
- DeiT
- BEiT
- ConvNeXt
- CLIP-ViT
- BLIP
- GIT
- pretrained ViT-GPT2

These models represent different pre-training and architectural strategies:

```text
Patch-Based Transformers
Hierarchical Transformers
Knowledge-Distilled Transformers
Masked Image Modeling
Modern CNNs
Contrastive Vision-Language Pre-training
Unified Vision-Language Pre-training
```

---

## 🔬 3. Failure-Mode Analysis

The benchmark does not evaluate only successful architectures.

It also investigates models that fail to converge meaningfully.

The manuscript identifies several important failure patterns:

- trivial-solution collapse,
- encoder–decoder capacity mismatch,
- optimization divergence,
- pre-training objective misalignment,
- excessive caption generation,
- insufficient domain adaptation.

This analysis provides practical guidance for designing multimodal systems for small medical imaging datasets.

---

## ⚡ 4. Accuracy–Efficiency Comparison

Model quality is compared together with parameter count and training cost.

The main finding is:

```text
Best Overall Quality
        │
        ▼
    BLIP-Base

Best Parameter Efficiency
        │
        ▼
Swin-Tiny + GPT2-Small
```

This provides separate recommendations for:

```text
Maximum Caption Quality
         vs.
Resource-Constrained Deployment
```

---

# 🗃️ Dataset

The dataset consists of:

```text
710 annotated fracture X-ray–caption pairs
```

Radiographs are stored as:

```text
JPEG / PNG
```

with corresponding free-text English captions.

The annotations describe characteristics such as:

- fracture type,
- anatomical site,
- displacement,
- radiographic observations.

---

# ✂️ Dataset Split

The dataset is divided using:

```text
Training   : 75%
Validation : 10%
Test       : 15%
```

or:

```text
|D_train| : |D_val| : |D_test|
=
0.75 : 0.10 : 0.15
```

The test set is held out from training and used only for final evaluation.

---

# 📊 Exploratory Data Analysis

The study performs exploratory analysis before model development.

Caption-level properties include:

- character length,
- word count,
- vocabulary size,
- vocabulary growth.

Image-level properties include:

- image width,
- image height,
- aspect ratio,
- RGB distributions.

Image statistics were analysed over a stratified sample of:

```text
300 images
```

to limit memory consumption.

The vocabulary-growth behaviour is approximated using:

```text
V(n) ≈ K × n^β
```

with:

```text
0 < β < 1
```

---

# 🧹 Data Augmentation

To reduce overfitting on the relatively small medical dataset, augmentation is applied **on-the-fly** to training images.

Augmented samples are not permanently saved to disk.

The augmentation pipeline includes:

| Augmentation | Setting |
|---|---|
| Horizontal Flip | `p = 0.50` |
| Rotation | `±10°`, `p = 0.40` |
| Brightness / Contrast | `p = 0.40` |
| Gaussian Noise | `p = 0.20` |
| Colour Jitter | `p = 0.20` |
| Coarse Dropout | `p = 0.15` |
| ImageNet Normalization | Always |

Coarse dropout uses:

```text
4 holes
Maximum size = 12 × 12 pixels
```

The ImageNet normalization parameters are:

```text
Mean = (0.485, 0.456, 0.406)

Std  = (0.229, 0.224, 0.225)
```

---

# 🏗️ General Vision-Language Architecture

All encoder–decoder configurations follow a conditional language-generation framework.

```text
Input Fracture X-Ray
        │
        ▼
   Vision Encoder
        │
        ▼
Visual Token Sequence Z
        │
        ▼
Cross-Modal Conditioning
        │
        ▼
Autoregressive Decoder
        │
        ▼
Token-by-Token Generation
        │
        ▼
Fracture Caption
```

The vision encoder maps an image `x` to:

```text
Z = f_enc(x)
```

The decoder generates each token conditioned on:

```text
Visual Representation
        +
Previously Generated Tokens
```

or:

```text
P(y_t | y_<t, Z)
```

Training minimizes token-level negative log-likelihood / cross-entropy.

---

# 👁️ Vision Encoders

## 🔷 Vision Transformer — ViT

ViT divides the input image into:

```text
16 × 16 patches
```

Each patch is converted into an embedding and combined with positional information before being processed by Transformer encoder layers.

The architecture uses multi-head self-attention to capture long-range spatial relationships across the radiograph.

---

## 🪟 Swin Transformer

Swin Transformer uses hierarchical:

```text
Shifted-Window Self-Attention
```

The architecture progressively aggregates local visual information across spatial scales.

This property is particularly relevant to fracture imaging because abnormalities may appear at substantially different spatial scales.

---

## 🎓 DeiT

DeiT introduces a:

```text
Distillation Token
```

during pre-training.

Its visual representations benefit from teacher-guided knowledge distillation.

In this study, DeiT paired with GPT2-Medium becomes the strongest custom encoder–decoder configuration.

---

## 🧩 BEiT

BEiT uses:

```text
Masked Image Modeling
```

during pre-training.

Approximately:

```text
40%
```

of visual tokens are masked during its original pre-training objective.

The study finds that this visual pre-training strategy is less aligned with the downstream autoregressive caption-generation objective than the DeiT representation.

---

## 🖼️ ConvNeXt

ConvNeXt modernizes conventional CNN design using components including:

```text
Large 7 × 7 Depthwise Convolutions
LayerNorm
GELU
Inverted Bottlenecks
```

It provides a convolution-based alternative to pure vision Transformers.

---

## 🔗 CLIP-ViT

CLIP learns image–language alignment through contrastive pre-training.

Its training objective emphasizes:

```text
Global Image–Text Alignment
```

rather than explicit dense caption generation.

The study finds that this difference becomes important when CLIP visual representations are connected to a GPT-2 caption decoder.

---

# 📝 Language Decoders

## GPT-2

Three GPT-2 decoder capacities are considered:

```text
GPT2-Small   ≈ 117M
GPT2-Medium  ≈ 345M
GPT2-Large   ≈ 774M
```

GPT-2 generates captions autoregressively using causal self-attention.

When used with external vision encoders, cross-attention layers allow language generation to condition on visual features.

---

# 🤖 BLIP

BLIP uses a multimodal mixture-of-encoder-decoder architecture.

Its pre-training combines objectives including:

```text
Image–Text Contrastive Learning
            +
Image–Text Matching
            +
Language Modeling
```

This unified visual-language pre-training proves particularly effective for fracture-caption generation.

---

# 🧠 GIT

GIT formulates image-to-text generation as a unified autoregressive task.

Visual tokens are prepended to text tokens:

```text
Image Tokens
     +
Text Tokens
     │
     ▼
Autoregressive Generation
```

without using a separate cross-attention layer.

---

# 🧪 Model Configurations

The methodology table defines the following ten configurations:

| ID | Vision Encoder | Decoder |
|---|---|---|
| M1 | ViT-Base | GPT2-Small |
| M2 | Swin-Tiny | GPT2-Small |
| M3 | DeiT-Base | GPT2-Medium |
| M4 | BEiT-Base | GPT2-Medium |
| M5 | ConvNeXt-Tiny | GPT2-Small |
| M6 | CLIP-ViT | GPT2-Small |
| M7 | ViT-Base | GPT2-Large |
| M8 | ViT-GPT2 Pretrained | GPT2 |
| M9 | BLIP-Base | BLIP Decoder |
| M10 | GIT-Base | GIT Decoder |

---

# ⚠️ Model-Count Note

The current manuscript contains a model-count inconsistency.

The methodology table defines:

```text
10 model configurations
```

including:

```text
ConvNeXt-Tiny + GPT2-Small
```

However, the abstract, results, conclusion, consolidated rankings, and computational-efficiency table describe:

```text
9 evaluated models
```

and ConvNeXt-Tiny does not appear in the final reported nine-model performance/efficiency rankings.

Therefore, this README preserves both statements rather than silently reconciling them.

---

# ⚙️ Training Configuration

All models use a shared training protocol.

| Hyperparameter | Setting |
|---|---|
| Optimizer | AdamW |
| Learning Rate | `3 × 10⁻⁵` |
| Weight Decay | `0.01` |
| Warmup | `10%` |
| Batch Size | `8` |
| Gradient Clipping | `1.0` |
| Epochs | `10` |
| Image Resolution | `224 × 224` |
| Maximum Caption Length | `64 tokens` |
| Precision | FP16 |
| Gradient Checkpointing | Enabled |
| Train / Val / Test | `75 / 10 / 15` |

---

# 📉 Learning-Rate Schedule

Training uses:

```text
Linear Warmup
      │
      ▼
Cosine Annealing
```

The first:

```text
10%
```

of optimization steps are used for learning-rate warmup.

The learning rate then follows cosine decay.

---

# 🧠 Memory-Efficient Training

The experiments use several memory-reduction strategies:

- FP16 mixed precision,
- NVIDIA Automatic Mixed Precision,
- gradient checkpointing,
- CPU caching of best weights,
- GPU memory cleanup between experiments.

The experiments are performed on:

```text
Single NVIDIA GPU
16 GB VRAM
```

---

# 💻 Implementation

The manuscript reports:

```text
Python 3.11
PyTorch 2.x
Hugging Face Transformers
OpenCV
Albumentations
NumPy
CUDA
```

Pre-trained model weights are loaded from the Hugging Face Model Hub.

The random seed is fixed at:

```text
42
```

across:

```text
Python
NumPy
PyTorch
CUDA
```

for reproducibility.

---

# 🔍 Caption Inference

Captions are generated using:

```text
Beam Search
```

with:

```text
Beam Width = 2
```

Generation terminates when:

```text
<EOS>
```

is generated or when the caption reaches:

```text
64 tokens
```

Length normalization is applied to reduce preference for artificially short sequences.

The comparative study evaluates up to:

```text
50 test samples per model
```

because of computational-resource constraints.

---

# 📏 Evaluation Metrics

The benchmark evaluates generated captions using:

- BLEU-1
- BLEU-2
- BLEU-3
- BLEU-4
- METEOR
- ROUGE-L
- CIDEr-like score

---

## 🔵 BLEU

BLEU evaluates n-gram precision between predicted and reference captions.

Increasing from:

```text
BLEU-1
   ↓
BLEU-4
```

makes the matching criterion progressively stricter.

---

## 🟢 METEOR

METEOR incorporates:

```text
Exact Matching
Stem Matching
Synonym Matching
```

and balances precision with recall.

---

## 🟠 ROUGE-L

ROUGE-L evaluates the:

```text
Longest Common Subsequence
```

between generated and reference captions.

---

## 🟣 CIDEr-like

The study uses a computationally efficient CIDEr-like score based on:

```text
TF-IDF Weighted
Cosine Similarity
```

with a vocabulary of up to:

```text
3,000 features
```

---

# 🏆 Best Overall Model — BLIP-Base

BLIP-Base ranks first across all reported primary captioning metrics.

| Metric | BLIP-Base |
|---|---:|
| BLEU-1 | **0.5992** |
| BLEU-4 | **0.3529** |
| METEOR | **0.5297** |
| ROUGE-L | **0.4640** |
| CIDEr-like | **0.5051** |
| Parameters | **247.4M** |

Its mean generated caption length is:

```text
26.8 words
```

compared with the reference-caption mean of:

```text
25.9 words
```

The difference is therefore only:

```text
0.9 words
```

---

# 🥈 Best Custom Encoder–Decoder

The highest-performing manually assembled encoder–decoder is:

**DeiT-Base + GPT2-Medium**

Reported performance:

```text
BLEU-4     : 0.3058
METEOR     : 0.4843
ROUGE-L    : 0.4462
CIDEr-like : 0.4471
```

Parameters:

```text
542.8M
```

Validation loss:

```text
0.5379
```

---

# ⚡ Best Parameter Efficiency

The most parameter-efficient well-performing model is:

**Swin-Tiny + GPT2-Small**

Performance:

```text
BLEU-4 : 0.2691
METEOR : 0.3904
ROUGE-L: 0.3848
```

Parameters:

```text
180.3M
```

Training time:

```text
4.4 minutes
```

BLEU-4 per million parameters:

```text
1.493 × 10⁻³
```

The study therefore identifies Swin-Tiny + GPT2-Small as the preferred option when computational resources are limited.

---

# 📊 Top-5 Model Ranking

| Rank | Model | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr-like | Params |
|---:|---|---:|---:|---:|---:|---:|---:|
| **1** | **BLIP-Base** | **0.5992** | **0.3529** | **0.5297** | **0.4640** | **0.5051** | 247.4M |
| 2 | DeiT-Base + GPT2-Medium | 0.5524 | 0.3058 | 0.4843 | 0.4462 | 0.4471 | 542.8M |
| 3 | Swin-Tiny + GPT2-Small | 0.4875 | 0.2691 | 0.3904 | 0.3848 | 0.3901 | 180.3M |
| 4 | ViT-GPT2 Pretrained | 0.4728 | 0.2355 | 0.4063 | 0.3758 | 0.3857 | 277.8M |
| 5 | ViT-Base + GPT2-Small | 0.4350 | 0.2183 | 0.3532 | 0.3384 | 0.3305 | 239.2M |

---

# ⚡ Computational Efficiency

| Model | Params | BLEU-4 | BLEU-4 / Param | Train Time |
|---|---:|---:|---:|---:|
| **Swin-Tiny + GPT2-Small** | **180.3M** | 0.2691 | **1.493** | **4.4 min** |
| BLIP-Base | 247.4M | **0.3529** | 1.426 | 7.4 min |
| ViT-Base + GPT2-Small | 239.2M | 0.2183 | 0.913 | 6.1 min |
| ViT-GPT2 Pretrained | 277.8M | 0.2355 | 0.848 | 6.4 min |
| DeiT-Base + GPT2-Medium | 542.8M | 0.3058 | 0.563 | 8.6 min |
| BEiT-Base + GPT2-Medium | 542.2M | 0.1826 | 0.337 | 9.5 min |
| CLIP-ViT + GPT2-Small | 240.3M | 0.0030 | 0.012 | 3.1 min |
| GIT-Base | 176.6M | 0.0012 | 0.007 | 3.5 min |
| ViT-Base + GPT2-Large | 1097.6M | 0.0019 | 0.002 | 8.6 min |

---

# ⚠️ Failure-Mode Analysis

A major contribution of this work is the investigation of architectures that fail despite strong pre-training or large parameter counts.

---

## ⚠️ CLIP-ViT + GPT2-Small

CLIP-ViT exhibits a:

```text
Trivial Solution Collapse
```

Reported values:

```text
Validation Loss ≈ 0.0000
BLEU-4          = 0.0030
METEOR          = 0.1248
Caption Length  = 43.1 words
```

The near-zero loss does **not** indicate successful learning.

The generated captions become repetitive or weakly conditioned on detailed radiographic information.

---

## 💥 ViT-Base + GPT2-Large

The largest configuration contains:

```text
1097.6M parameters
```

but obtains:

```text
Validation Loss = 7.3868
BLEU-4          = 0.0019
Caption Length  = 48.5 words
```

The manuscript attributes this behaviour to severe encoder–decoder capacity mismatch under the limited-data training regime.

This illustrates that:

```text
More Parameters ≠ Better Captioning
```

---

## 🧩 BEiT-Base + GPT2-Medium

BEiT achieves:

```text
BLEU-4 = 0.1826
```

despite having almost the same parameter count as the stronger DeiT configuration.

The study attributes this difference to pre-training objective alignment.

BEiT's masked image modeling objective appears less aligned with downstream autoregressive caption generation.

---

## ⚠️ GIT-Base

GIT-Base achieves:

```text
BLEU-4 = 0.0012
```

with:

```text
Validation Loss = 1.0696
```

The paper suggests that the limited fracture dataset provides insufficient fine-tuning signal for adapting GIT's unified image-token/text-token generation strategy to specialized clinical vocabulary.

---

# 📐 Caption-Length Analysis

Reference captions have a mean length of:

```text
25.9 words
```

High-performing models remain close to this value:

| Model | Mean Caption Length |
|---|---:|
| BLIP-Base | 26.8 |
| DeiT-Base + GPT2-Medium | 26.1 |
| Swin-Tiny + GPT2-Small | 26.1 |

Poorly converging models substantially over-generate:

| Model | Mean Caption Length |
|---|---:|
| BEiT-Base + GPT2-Medium | 31.1 |
| GIT-Base | 34.7 |
| CLIP-ViT + GPT2-Small | 43.1 |
| ViT-Base + GPT2-Large | 48.5 |

The study proposes caption-length calibration as a simple diagnostic indicator of poor convergence.

---

# 💡 Key Findings

The comparative study suggests several important observations.

### 1. Vision–Language Pre-training Matters

```text
BLIP-Base
```

substantially outperforms independently assembled encoder–decoder architectures.

---

### 2. Pre-training Alignment Matters More Than Size

```text
BLIP-Base
247.4M Parameters
```

outperforms:

```text
ViT-Base + GPT2-Large
1097.6M Parameters
```

by a very large margin.

---

### 3. Decoder Scaling Must Be Balanced

Simply increasing GPT-2 capacity does not guarantee better performance.

A highly asymmetric encoder–decoder pairing can destabilize training on small medical datasets.

---

### 4. Swin Provides a Strong Efficiency Trade-Off

Swin-Tiny + GPT2-Small provides the highest caption-quality-per-parameter ratio among the reported models.

---

### 5. Small Clinical Datasets Remain Challenging

The dataset contains only:

```text
710 image–caption pairs
```

making architectures requiring extensive downstream adaptation vulnerable to:

```text
Overfitting
Collapse
Poor Visual-Linguistic Alignment
```

---

# 🚧 Limitations

The study identifies several limitations.

## Small Dataset

The dataset contains only 710 image–caption pairs.

## Single-Institution Data

The radiographs originate from a single institution, which may limit generalization across:

- imaging protocols,
- patient populations,
- demographic groups,
- fracture types,
- acquisition conditions.

## Automatic Metrics Only

Evaluation relies on reference-based automatic metrics such as:

```text
BLEU
METEOR
ROUGE-L
CIDEr-like
```

These metrics do not directly establish:

```text
Clinical Correctness
Radiological Completeness
Clinical Safety
```

**Benchmarking multimodal vision-language architectures for automated natural-language description of fracture radiographs under a unified low-resource clinical evaluation setting.**
