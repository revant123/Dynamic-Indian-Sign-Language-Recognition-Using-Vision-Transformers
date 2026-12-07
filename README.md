# Dynamic Indian Sign Language Recognition Using Vision Transformers

Recognises dynamic, word-level Indian Sign Language (ISL) signs from video and converts them to text. A pretrained **DeiT-Small** Vision Transformer encodes each frame. A lightweight **temporal attention head** then reads the 16 frame embeddings in order to recognise the motion that makes up a word sign. Trained and evaluated on **INCLUDE-50** (IIT Madras / AI4Bharat) on a free Colab T4.

Final-year major project, Department of Computing Technologies, SRM Institute of Science and Technology.
Team: Arin Dhakar, Vishwaroop Singh · Guide: Mrs. R. L. Jasmine

## Pipeline

```
ISL video ─► 16 frames sampled uniformly ─► MediaPipe signer crop, 224×224 ─► DeiT-Small (per frame, 384-d CLS)
          ─► temporal transformer over the 16 embeddings ─► softmax over 50 signs ─► text
```

Two-stage training:

1. **Frame stage**: fine-tune DeiT-Small on single frames, each labelled with its video's sign.
2. **Temporal stage**: freeze the backbone, cache the per-frame embeddings, and train the temporal head on them. This takes minutes.

## Research questions and the experiment that answers each

| Question | Runs (in `notebooks/ISL_ViT_Colab.ipynb`) |
|---|---|
| Does a ViT beat CNNs on ISL frames? | `deit_s` vs `resnet18` vs `signspeak_cnn` |
| Does temporal modelling help over averaging frames? | `temporal_tf` vs `temporal_mean` (and `temporal_gru`) |
| How many frames are needed? | `temporal_tf` (16) vs `temporal_tf_8f` (8) |
| Does the signer crop help? | `deit_s` vs `deit_s_nocrop` |
| Accuracy vs speed for real time | `deit_s` vs `deit_t` |
| How much does a random frame split inflate accuracy? | `deit_s_leaky` (random frames) vs `deit_s` (video split) |
| Does it generalise to people it has never seen? | `deit_s_unseen` (signer-independent split) |
| Where does the model look? | `islvit.explain`: attention rollout + temporal attention |

## Design decisions that keep the evaluation honest

- **Video-level splits, fixed first.** `islvit.data.metadata` assigns train/val/test per *video* before any frame is extracted, so no clip contributes frames to both training and testing. A 10% validation split is carved from the training videos, since INCLUDE has none. The test set is used once, at the end.
- **No horizontal flip.** Flipping swaps the dominant hand and can change a sign's meaning.
- **One crop box per video.** The box is the union of upper-body landmarks over the clip, so the crop doesn't jitter and the temporal head sees hand motion, not camera motion.
- **Train/serve parity in the live demo.** The server buffers the last ~2.5 s of webcam frames and samples 16 *by timestamp*, matching how training clips were sampled. A naive "last 16 frames" window covers only ~0.5 s at 30 fps. Frames sent to the model are never mirrored.
- **Signer IDs.** INCLUDE releases no signer IDs. `islvit.data.signers` clusters faces to propose them, and the proposals are then verified by hand before the unseen-signer test.

## Repository layout

```
src/islvit/
  data/metadata.py        manifest + video-level / signer-level splits
  data/download.py        fetch only the needed INCLUDE videos from Zenodo, one zip at a time
  data/extract_frames.py  uniform sampling, MediaPipe signer crop
  data/datasets.py        frame / clip datasets, augmentation, leaky split for the leakage study
  data/signers.py         semi-automatic signer labelling
  models/                 DeiT / CNN backbones, temporal heads, end-to-end VideoClassifier
  train_frame.py          stage 1 (AMP, checkpoint + resume, early stopping on val)
  extract_features.py     cache frozen embeddings (+ augmented views)
  train_temporal.py       stage 2
  explain.py              attention rollout + temporal attention figures
  collect_results.py      all runs → results.md / .csv / LaTeX table
  realtime.py             time-based buffer, motion gate, stable word emission
  sync.py                 Google Drive backup/restore via rclone (resumable Kaggle runs)
app/                      FastAPI WebSocket server + browser client
notebooks/                Colab notebook that runs every experiment
paper/                    IEEE-format research paper (LaTeX)
tests/                    CPU smoke tests on synthetic videos
```

## Quick start

**Kaggle (training, recommended):**
1. `notebooks/kaggle_1_data_prep.ipynb`: CPU, Internet On, *Save & Run All*. It builds the manifest, downloads the INCLUDE-50 videos and extracts the frames.
2. `notebooks/kaggle_2_train.ipynb`: GPU T4 x2, Internet On, with notebook 1's output added as input. *Save & Run All* trains every model, two at a time.

**Google Drive backup (Kaggle):** checkpoints and results are copied to `My Drive/islvit/` every 5 minutes with rclone. If a session stops, re-running the notebook restores them, skips finished runs and resumes unfinished ones from their last epoch. Setup: run `rclone config create gdrive drive scope=drive` on your laptop, then paste the output of `rclone config show gdrive` into a Kaggle secret named `RCLONE_CONF` (details in `src/islvit/sync.py`).

**Colab (alternative):** `notebooks/ISL_ViT_Colab.ipynb` (saves to Drive directly).

**Local (tests and demo):**

```bash
pip install -e ".[app,dev]"
pytest -q                                      # ~1 min on CPU, no downloads
ISLVIT_FRAME_CKPT=runs/deit_s/best.pt ISLVIT_TEMPORAL_CKPT=runs/deit_s/temporal_tf/best.pt \
  uvicorn app.server:app --port 8000            # open http://localhost:8000
```

## Status

- [x] Data pipeline, models, two-stage training, evaluation, explainability, live server (tested on synthetic data)
- [ ] Run on INCLUDE-50 in Colab
- [ ] Signer labelling and unseen-signer test
- [ ] Fill in the results in `paper/`

## Dataset

A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra, "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition," ACM Multimedia 2020. Data: [zenodo.org/records/4010759](https://zenodo.org/records/4010759). Please follow the dataset's licence terms.
