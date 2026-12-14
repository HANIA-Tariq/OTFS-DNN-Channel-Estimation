# DNN-Based Fractional Doppler Channel Estimation for OTFS
Reproduced by **Hania Tariq** 

A Python reproduction of

> L. Guo, P. Gu, J. Zou, G. Liu and F. Shu, "DNN-Based Fractional Doppler Channel Estimation for OTFS Modulation," *IEEE Trans. Veh. Technol.*, vol. 72, no. 11, pp. 15062–15067, Nov. 2023, doi: 10.1109/TVT.2023.3280901.

In high-mobility links, such as LEO satellites and UAVs at up to 1000 km/h, the Doppler shift falls between OTFS grid points. Its energy then spreads across the delay-Doppler grid, which makes the channel hard to estimate. The paper trains a small DNN that reads the received pilot and estimates only a few channel parameters per path: gain, delay and fractional Doppler. The full channel matrix is rebuilt from those parameters and passed to an MRC detector.

This repository implements the whole link from scratch in NumPy:
- the zero-padded OTFS system;
- a two-path channel with fractional Doppler;
- the DNN estimator;
- the conventional delay-time pilot estimator, OMP, and the two-pilot and data-aided setups as baselines;
- the delay-time MRC detector of Thaj & Viterbo (*IEEE TVT*, 2020).

It reproduces Figs. 4–7 of the paper, including the OMP, data-aided and two-pilot baselines.

## System parameters

| Parameter | Value | How it is obtained |
|---|---|---|
| Grid size M × N | 64 × 8 | paper |
| Subcarrier spacing, carrier | 15 kHz, 3 GHz | paper |
| Modulation | 4-QAM | paper |
| Max delay tap l_max | 4 | 4 µs ÷ delay resolution 1/(MΔf) = 1.04 µs |
| Max Doppler k_max | 1.48 bins | 2778 Hz at 1000 km/h ÷ Doppler resolution Δf/N = 1875 Hz |
| Guard rows L_ZP | 9 | 2 l_max + 1 (paper) |
| DNN | 80 → 256 → 128 → 14 | inputs 2(l_max+1)N, outputs 2(1+3P) with P = 2 (paper) |
| Training | ReLU, Adam, MSE loss, training SNR 10 dB | paper |

## Results

Each figure shows our curves (lines) and the paper's values (stars of the same colour, read from the paper's figures).

| NMSE (Fig. 4) | BER, two paths (Fig. 5) |
|---|---|
| ![](figures/fig4_nmse.png) | ![](figures/fig5_ber.png) |
| **BER vs speed (Fig. 6)** | **BER, one path (Fig. 7)** |
| ![](figures/fig6_ber_speed.png) | ![](figures/fig7_ber_one_path.png) |

### Comparison with the paper

Paper values are read approximately from its figures. Each cell gives **paper / ours**. `python compare.py` prints every point. "v1" is the first version of this repository (scikit-learn networks, no baselines).

**NMSE, two paths (Fig. 4)**

| Curve | 8 dB | 12 dB | 16 dB |
|---|---|---|---|
| Conventional, Ep/Es = 11 dB | 0.5 / 0.57 | – / 0.23 | 0.08 / 0.096 |
| Conventional, Ep/Es = 20 dB | 0.065 / 0.078 | 0.031 / 0.035 | 0.016 / 0.019 |
| Conventional, Ep/Es = 30 dB | 0.012 / 0.014 | 0.0085 / 0.0099 | 0.0065 / 0.0085 |
| DNN, Ep/Es = 14 dB | 0.015 / **0.032** (v1: 0.042) | 0.0072 / **0.0095** (v1: 0.014) | 0.0049 / **0.0050** (v1: 0.0095) |
| DNN, Ep/Es = 23 dB | 0.005 / 0.0063 | 0.0037 / 0.0017 | 0.003 / 0.0010 |
| DNN, 2 pilots, Ep/Es = 20 dB | 0.005 / 0.0054 | 0.0038 / 0.0017 | 0.0031 / 0.0010 |
| DNN, data-aided, Ep/Es = 30 dB | 0.0105 / 0.0048 | 0.0107 / 0.0039 | 0.0104 / 0.0037 |
| OMP, Ep/Es = 33 dB | 0.0057 / 0.0051 | 0.0048 / 0.0049 | 0.0044 / 0.0048 |
| DNN + LS gains, Ep/Es = 14 dB *(not in paper)* | – / 0.025 | – / 0.0089 | – / 0.0041 |

**BER, one path (Fig. 7)**

| Curve | 8 dB | 10 dB | 12 dB |
|---|---|---|---|
| Perfect CSI | 6.0e-3 / 6.0e-3 | 8.0e-4 / 7.7e-4 | 4.0e-5 / 3.6e-5 |
| Conventional, Ep/Es = 40 dB | 7.0e-3 / 6.7e-3 | 1.2e-3 / 1.0e-3 | 1.4e-4 / 8.5e-5 |
| DNN, Ep/Es = 14 dB | 9.5e-3 / 8.3e-3 | 1.4e-3 / 1.1e-3 | 1.4e-4 / 6.2e-5 |
| DNN, Ep/Es = 23 dB | 7.0e-3 / 6.2e-3 | 1.1e-3 / 8.2e-4 | 8.5e-5 / 4.0e-5 |

**BER, two paths (Fig. 5)**

| Curve | 8 dB | 12 dB | 16 dB |
|---|---|---|---|
| Perfect CSI | 6.8e-3 / 1.3e-2 | 5.0e-4 / 2.5e-4 | 2.5e-5 / 1.0e-6 |
| Conventional, Ep/Es = 30 dB | 8.0e-3 / 1.6e-2 | 7.0e-4 / 5.5e-4 | 6.5e-5 / 1.3e-5 |
| DNN, Ep/Es = 14 dB | 1.0e-2 / 2.3e-2 | 8.5e-4 / 5.4e-4 | 6.5e-5 / 1.0e-6 (v1: 9.1e-5) |
| DNN, Ep/Es = 23 dB | 7.5e-3 / 1.5e-2 | 6.5e-4 / 2.9e-4 | 3.2e-5 / 1.3e-6 |
| OMP, Ep/Es = 33 dB | 8.5e-3 / 1.4e-2 | 9.0e-4 / 4.0e-4 | 6.5e-5 / 5.2e-6 |

BER values near 1e-6 rest on about 10 bit errors (8.8 million bits per point), so they are rough.

**Reproduced**
- **Fig. 7 (one path):** perfect CSI matches to two digits. Every other curve is within 0.75–1.0× of the paper at 8 and 10 dB; at 12 dB ours is up to about 2× lower.
- **Conventional estimator (Fig. 4):** 1.1–1.3× of the paper at every point.
- **OMP (Fig. 4):** 0.9–1.1× of the paper at every point, including the flat error floor caused by the Doppler grid.
- **DNN at Ep/Es = 14 dB (Fig. 4):** matches at 16 dB (1.01×), 1.3× at 12 dB. v1 was 1.9–2.8× off.
- **DNN at Ep/Es = 23 dB and with 2 pilots:** are within 1.3× of the paper at 8 dB and lower (better) above it.
- **One pilot vs two pilots:** same accuracy, as the paper states.
- **Error floor of the 14 dB DNN in Fig. 5 is gone:** 1.0e-6 at 16 dB (v1: 9.1e-5).
- **Paper's main claims:** the DNN reaches the conventional method's accuracy at much lower pilot power; raising the conventional pilot from 30 to 40 dB helps little; one network works at 500 and 1000 km/h (Fig. 6).

**Remaining differences**
1. **DNN at Ep/Es = 14 dB, 8 dB SNR (Fig. 4):** 0.032 vs 0.015 (2.1×). More data and training closed the gap at 12–16 dB but not at 8 dB. The paper does not give its training set size, epochs or learning rate.
2. **Two-path perfect-CSI BER (Fig. 5):** ours is 1.9× higher at 8 dB, matches at 10 dB, and is lower above 12 dB. Every two-path BER curve shares this shift, so they should be compared with our own perfect-CSI curve. We tested 12 channel settings (including 3GPP NTN-TDL-A and NTN-TDL-D from TR 38.811) and 3 detectors (MRC with several iteration settings, soft-decision MRC, LMMSE):
   - The paper's value at 8 dB is within 13 % of the AWGN limit (6.0e-3), the lowest BER any receiver can reach at that SNR.
   - Its value at 16 dB is about 10^5 times above that limit.
   - Numerically, the only channel that gives both is an almost fade-free channel in which a small share of frames (about 5 in 100 000 at 16 dB) fail completely. That points to occasional detector failures in the authors' implementation, which the paper does not describe.
   - No physical channel in our tests produces this, so we kept the channel that keeps Figs. 4 and 7 matching. Our simulator is exact: with one path it matches the theoretical AWGN and Rician BER to within 3 %.
3. **Data-aided DNN (Fig. 4):** same flat shape as the paper, but 2.2–2.8× lower. The paper does not say how the data and pilot powers are shared in the superimposed frame.

### Assumptions (not specified in the paper)
- **Channel:**
  - Two Rayleigh paths, with gains normalised to total power 1 in every frame. With path 2 removed, |h| = 1, which matches the paper's Fig. 7 perfect-CSI curve (4-QAM in AWGN) exactly.
  - Path 1 at delay 0, path 2 at a random delay of 1–4 taps.
  - Doppler of each path uniform in [−k_max, k_max].
  - 20 % of training frames have a single path.
- **Conventional estimator:** the pilot gives the gain of all 5 delay taps at N time instants, with no tap threshold. A natural cubic spline then interpolates across the frame.
- **MRC detector:** 15 iterations, the first 5 without hard decisions; the iterate with the smallest residual is kept.
- **DNN output:** real and imaginary parts of {h1, h2, k1, k2, l1, l2, P}. Delays and P are rounded.
- **DNN pre-processing (added):** each received pilot row is phase-aligned before entering the DNN, and the rotation is undone afterwards. Inputs and targets are standardised.
- **Training:** PyTorch, 5 million frames at SNR 10 dB, 60 epochs, batch 512, Adam with a one-cycle learning rate (peak 2e-3). The two-pilot and data-aided networks use 2 million frames and 40 epochs.
- **Two pilots:** both at delay row l_p, in Doppler columns 4 and 0 (N/2 apart), each at Ep/Es = 20 dB.
- **Data-aided:** 4-QAM data on every grid cell with no guard symbols; the pilot is added on top of the data at (l_p, k_p).
- **OMP:** dictionary of pilot responses for delays 0–4 and Doppler on a 1/8-bin grid; P = 2 atoms; least-squares gains. The 1/8 grid was chosen because it reproduces the paper's OMP NMSE floor.

## How to run

```bash
pip install -r requirements.txt

python -m pytest tests          # sanity checks (~1 s)
python train.py --ep 14         # optional, models/ already has trained networks (~30-60 min each on a laptop CPU)
python train.py --ep 23
python train.py --ep 20 --layout two_pilots --samples 2000000 --epochs 40
python train.py --ep 30 --layout superimposed --samples 2000000 --epochs 40
python evaluate.py --fast       # simulations for Figs. 4-7 (drop --fast for the full run, ~40 min)
python plot.py                  # figures -> figures/
python compare.py               # our values next to the paper's
```

No GPU is needed.

## Repository structure

```
otfs/
  config.py        system parameters
  channel.py       two-path fractional-Doppler channel, channel matrix g[l, q]
  system.py        OTFS transmitter, channel, receiver
  estimators.py    DNN input/output encoding, LS gain refinement, conventional estimator, OMP, NMSE
  dnn.py           the DNN of Fig. 3 (PyTorch)
  detector.py      delay-time MRC detector, bit errors
train.py           dataset generation and DNN training
evaluate.py        NMSE / BER simulations -> results/results.json
plot.py            figures
compare.py         our values next to the paper's (results/paper_values.json)
tests/             simulator sanity checks
models/            trained networks (14 dB, 23 dB, two pilots, data-aided)
results/           simulation results
figures/           reproduced figures
```

## References
1. L. Guo et al., "DNN-Based Fractional Doppler Channel Estimation for OTFS Modulation," *IEEE Trans. Veh. Technol.*, vol. 72, no. 11, pp. 15062–15067, 2023.
2. T. Thaj and E. Viterbo, "Low Complexity Iterative Rake Decision Feedback Equalizer for Zero-Padded OTFS Systems," *IEEE Trans. Veh. Technol.*, vol. 69, no. 12, pp. 15606–15622, 2020.
3. 3GPP TR 38.811, "Study on New Radio (NR) to support non-terrestrial networks."


[def]: https://github.com/HANIA-Tariq