# Fast Dictionary Learning for Multidimensional Seismic Noise Attenuation

A comparative study and Python implementation of **K-SVD** and **Sequential Generalized K-Means (SGK)** for attenuating random noise in 2-D and 3-D seismic data.

Developed as part of **ESC-351 (Fundamentals of AI/ML)** at the Department of Earth Sciences, Indian Institute of Technology Roorkee.

---

## Overview

Field seismic recordings are routinely contaminated by random background noise that obscures weak arrivals and degrades downstream subsurface imaging. While fixed transforms (Fourier, wavelet, curvelet) are fast, their preset basis shapes often struggle with steeply dipping or curved geological structures.

**Sparse dictionary learning** solves this by learning custom basis patterns (*atoms*) directly from overlapping patches of the noisy data:
- **K-SVD** learns highly adaptive dictionaries but requires computing a rank-1 Singular Value Decomposition (SVD) for every atom in every iteration—creating a major runtime bottleneck on large 2-D and 3-D datasets.
- **SGK** keeps the exact same sparse coding step (**Orthogonal Matching Pursuit**) but replaces K-SVD's costly SVD atom update with a closed-form weighted average, delivering comparable denoising quality at a fraction of the compute cost.

---

## Methodology & Unified Configuration

To ensure a fair comparison across 2-D and 3-D modalities, all datasets are vectorized into the same patch dimension ($P = 64$) and evaluated under identical hyperparameters:

| Parameter | 3-D Field Benchmarks | 2-D Benchmarks |
| :--- | :--- | :--- |
| **Grid Dimensions** | $64 \times 64 \times 64$ (262,144 voxels) | $256 \times 256$ (65,536 samples) |
| **Patch Size & Stride** | $4 \times 4 \times 4$, stride $(2, 2, 2)$ | $8 \times 8$, stride $(2, 2)$ |
| **Vectorized Patch Length ($P$)** | 64 | 64 |
| **Extracted Patches ($N$)** | 29,791 | 15,625 |
| **Dictionary Size ($K$)** | 144 atoms (initial 2-D DCT, redundancy $2.25\times$) | 144 atoms (initial 2-D DCT, redundancy $2.25\times$) |
| **OMP Sparsity Limit ($T$)** | 6 atoms / patch | 6 atoms / patch |
| **Learning Iterations ($N_{\text{iter}}$)** | 10 (1,440 atom updates per run) | 10 (1,440 atom updates per run) |
| **Thresholding Cutoff** | 90th percentile (retains top 10% coefficients) | 90th percentile (retains top 10% coefficients) |

**Workflow:** Overlapping Patch Extraction $\rightarrow$ DCT Dictionary Initialization $\rightarrow$ Alternating OMP Sparse Coding & Atom Update (K-SVD vs. SGK) $\rightarrow$ 90th-Percentile Hard Thresholding $\rightarrow$ Overlap-Averaged Reconstruction $\rightarrow$ Removed-Noise & Local Similarity Diagnostics.

---

## Benchmark Results

Both algorithms were benchmarked across four datasets spanning 3-D land, 3-D marine, 2-D synthetic, and 2-D fiber-optic Distributed Acoustic Sensing (DAS) recordings:

| Dataset (Modality) | Grid Size | Patches ($N$) | K-SVD Runtime | SGK Runtime | Time Saved | Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Stratton** (3-D Land Field) | $64 \times 64 \times 64$ | 29,791 | 4,219.7 s | 963.7 s | 77.2% | **4.38×** |
| **Mobil AVO Viking Graben L12** (3-D Marine) | $64 \times 64 \times 64$ | 29,791 | 925.1 s | 212.3 s | 77.1% | **4.36×** |
| **Marmousi** (2-D Synthetic, $\sigma = 0.15$) | $256 \times 256$ | 15,625 | 2,265.0 s | 394.0 s | 82.6% | **5.75×** |
| **DAS** (2-D Fiber-Optic, $\sigma = 0.15$) | $256 \times 256$ | 15,625 | 2,107.8 s | 656.4 s | 68.9% | **3.21×** |
| **Aggregate Total** | — | **90,832** | **9,517.6 s (~2.64 h)** | **2,226.4 s (~37.1 min)** | **76.6%** | **4.27×** |

### Key Takeaways
- **Consistent Acceleration:** Eliminating 1,440 sequential rank-1 SVDs per run yields a **3.21× to 5.75× speedup** (4.27× aggregate) without sacrificing visual reconstruction quality.
- **Minimal Signal Leakage:** Removed-noise panels and **Local Signal-and-Noise Similarity** maps confirm clean separation of random noise from coherent stratigraphic reflectors across both 3-D field cubes.
- **Modality-Specific Behavior:** On heavily contaminated 2-D sections ($\sigma = 0.15$), both methods recover buried weak horizons; local similarity diagnostics also reveal vertical channel-coupling variations in DAS data, highlighting where channel-adaptive thresholding can further improve results.

---

## Getting Started

### Repository Structure
```text
Fast-Dictionary-Learning/
├── Dictionary-learning.ipynb   # Core implementation of K-SVD, SGK, OMP, and benchmarking experiments
└── README.md
```

### Running the Notebook
1. Clone the repository:
   ```bash
   git clone https://github.com/DEVYAM07/Fast-Dictionary-Learning.git
   cd Fast-Dictionary-Learning
   ```
2. Install the core Python dependencies:
   ```bash
   pip install numpy scipy matplotlib jupyter
   ```
3. Launch Jupyter Notebook or open `Dictionary-learning.ipynb` directly in VS Code to run the experiments.

---

## References & Acknowledgements

- **Chen, Y. (2020).** *Fast dictionary learning for noise attenuation of multidimensional seismic data.* Geophysical Journal International, 222(3), 1717–1727.
- **Aharon, M., Elad, M., & Bruckstein, A. (2006).** *K-SVD: An algorithm for designing overcomplete dictionaries for sparse representation.* IEEE Transactions on Signal Processing, 54(11), 4311–4322.
- **Sahoo, S. K., & Makur, A. (2013).** *Signal recovery from random measurements via extended orthogonal matching pursuit and sequential generalized K-means.* IEEE Transactions on Signal Processing, 61(24), 6380–6390.
- **Chen, Y., & Fomel, S. (2015).** *Random noise attenuation using local signal-and-noise orthogonalization.* Geophysics, 80(6), WD1–WD9.

Special thanks to **Prof. S. Padhy** (Department of Earth Sciences, IIT Roorkee) for guidance throughout this study.
