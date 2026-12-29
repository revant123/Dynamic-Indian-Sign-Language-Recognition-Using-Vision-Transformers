# Dynamic Indian Sign Language Recognition Using Vision Transformers

Recognises dynamic, word-level Indian Sign Language (ISL) signs from video and converts them to text. A pretrained **DeiT-Small** Vision Transformer encodes each frame. A lightweight **temporal attention head** then reads the 16 frame embeddings in order to recognise the motion that makes up a word sign. Trained and evaluated on **INCLUDE-50** (IIT Madras / AI4Bharat) on a free Colab T4.

Final-year major project, Department of Computing Technologies, SRM Institute of Science and Technology.
Team: Arin Dhakar, Vishwaroop Singh · Guide: Mrs. R. L. Jasmine

## Pipeline

Two streams look at the same 16 signer-cropped frames and are fused:

```
                                    ┌─► DeiT-Small per frame ─► temporal transformer ──► log p_vit ─┐
ISL video ─► 16 frames (uniform) ─► │                                                               ├─► w·log p_vit + (1−w)·log p_pose ─► word
             signer crop 224×224    └─► MediaPipe body + 2 hands ─► skeleton transformer ─► log p_pose ┘
```

* **Appearance stream (ViT).** Sees the hands' texture, finger detail and face. Training happens in two stages: fine-tune DeiT-Small on frames, then train a temporal head on the cached frame embeddings.
* **Pose stream (skeleton).** 33 body and 2×21 hand landmarks per frame. Each frame becomes body-relative hand positions (where the hands are) plus wrist-relative hand shapes (what the handshape is), and a 4-layer transformer reads the sequence. It ignores background and lighting, and it runs in real time on a laptop CPU. This is the input type behind the strongest published INCLUDE results (AI4Bharat's OpenHands, and HWGAT).
* **Fusion.** The two streams make different mistakes. Their log-probabilities are mixed with a weight `w` chosen on the validation videos only.

## Website: live camera and video upload

`web/` is a static site that recognises the 50 words from a camera or an uploaded clip. The skeleton model runs inside the browser (MediaPipe + ONNX Runtime Web), so video never leaves the visitor's device. It shows a confidence score, answers before the sign ends when it is sure, and says "Not sure" when it is not. It uses the skeleton stream only, not the DeiT image stream.

Run it locally: `python3 -m http.server -d web 8000`, then open http://localhost:8000.

### Lab-to-outside results

INCLUDE is recorded in one setting. To make the model work elsewhere, training also uses clips from other sources: ISL-Connect (1,599 clips, 40 words, 10 Deaf signers in everyday places), the ISLRTC dictionary (52 clips) and home videos of 4 people (48 clips). Signers in the ISL-Connect and home-video tests are never in training.

| Skeleton model | INCLUDE test (192) | ISL-Connect, 3 new signers (359 clips, 40 words) | BridgeConn dictionary (46 clips, 32 words) | Home videos, 3 new people (36 clips, 3 words) |
|---|---|---|---|---|
| E1 INCLUDE only | 90.1% | – | 23.9% | 30.6% |
| E2 + unfinished, mirrored and turned signs | 90.6% | – | 34.8% | 47.2% |
| E3 + 15% outside clips | 90.6% | – | 39.1% | 100% |
| E4 + pauses cut (average of two seeds; first website) | 93.8% | 59.1% | 41.3% | 97.2% |
| E5 + ISL-Connect, 50% outside clips (average of two seeds) | 92.2% | 92.2% | 54.3% | 100% |
| **E5 + ISL-Connect, 70% outside clips (website)** | **91.1%** | **92.5%** | **54.3%** | **100%** |

The website model was chosen on validation clips (2 other ISL-Connect signers, INCLUDE validation videos and one home-video signer). On the 3 new signers its top 3 guesses contain the right word 98.1% of the time, and it is right on 88.6% after the first half of the sign. Per signer: 90.8%, 93.3%, 93.3%.

**Lighting** (120 clips of the 3 new signers, changed by software, E4 → website): unchanged 59% → 95%, dim 55% → 93%, yellow light 58% → 93%, very dark and noisy 48% → 79%, overexposed 44% → 72%.

**Limits.** ISL-Connect has no clips for 10 words (long, Shoes, T-Shirt, Cell phone, Priest, train ticket, Brother, you (plural), Fall, Death), so those still rest mostly on lab videos. The two dictionaries sometimes use a different regional sign for the same word, and the dictionary test is small. One ISL-Connect test clip is not counted because no raised hands were found in it. Fairness across skin tones has not been measured. INCLUDE has no signer IDs, so its test set may contain people seen in training; two seeds of the same model differ by several points on it. A second home-video set was left out because it showed the same people as the training clips.

Rebuild the ISL-Connect clips with `python -m islvit.data.isl_connect` (about 50 minutes; see the top of that file).

**Outside data:** [ISL-Connect](https://arxiv.org/abs/2612.32802) (CC BY 4.0), [ISLRTC dictionary](https://huggingface.co/datasets/silentone0725/Indian_Sign_Language_Data.gov_Rencoded), [BridgeConn sign dictionary](https://huggingface.co/datasets/bridgeconn/sign-dictionary-isl) (CC BY-SA 4.0), [Indian Dynamic Sign Language dataset](https://www.kaggle.com/datasets/pratikshadewarde/indian-dynamic-sign-language-dataset). The exact clips and splits are in `data/outside.csv`.

## Research questions and the experiment that answers each

| Question | Runs (in `notebooks/ISL_ViT_Colab.ipynb`) |
|---|---|
| How much does fusing appearance and skeleton streams gain? | `fusion` vs `deit_s/temporal_tf` vs `pose_tf` |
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
  data/isl_connect.py     real-world clips from ISL-Connect, read the way the website reads video
  data/signers.py         semi-automatic signer labelling
  models/                 DeiT / CNN backbones, temporal heads, end-to-end VideoClassifier
  train_frame.py          stage 1 (AMP, checkpoint + resume, early stopping on val)
  extract_features.py     cache frozen embeddings (+ augmented views)
  train_temporal.py       stage 2
  explain.py              attention rollout + temporal attention figures
  collect_results.py      all runs → results.md / .csv / LaTeX table
  keypoints.py            MediaPipe body + two-hand landmarks from the cropped frames
  models/pose.py          skeleton features (body-relative positions, hand shapes) + transformer
  train_pose.py           pose stream training
  fuse.py                 validation-tuned late fusion of the two streams
  realtime.py             time-based buffer, live signer crop, pose/ViT/fusion, stable word emission
  bundle.py / demo.py     pack trained models into islvit_model.zip; one-command live demo
  sync.py                 Google Drive backup/restore via rclone (resumable Kaggle runs)
web/                      the website (runs in the browser)
app/                      FastAPI WebSocket server + browser client
notebooks/                Colab notebook that runs every experiment
paper/                    IEEE-format research paper (LaTeX)
tests/                    CPU smoke tests on synthetic videos
```

## Run the project (3 steps)

**1. Prepare data** (once, CPU, already done if `My Drive/islvit/data/` has `frames16.tar`).
On Kaggle, import `notebooks/kaggle_1_data_prep.ipynb`, set Internet On and attach the `RCLONE_CONF` secret, then click *Save & Run All*.

**2. Train the model** (GPU, about 1–2 hours).
Import `notebooks/kaggle_2_train.ipynb` and choose a **GPU T4** accelerator. Set Internet On, attach the `RCLONE_CONF` secret, and click *Save & Run All*.
It trains the skeleton stream, then the ViT stream, then fuses them, and saves **one file**: `islvit_model.zip` (in the Output tab and in `My Drive/islvit/models/`).
If the session stops, run it again: it resumes from Drive and skips finished steps.

**3. Run the live demo** on your laptop:

```bash
git clone https://github.com/revant123/Dynamic-Indian-Sign-Language-Recognition-Using-Vision-Transformers.git
cd Dynamic-Indian-Sign-Language-Recognition-Using-Vision-Transformers
python3 -m venv .venv && source .venv/bin/activate      # Windows: py -m venv .venv, then .venv\Scripts\activate
pip install -e ".[app,crop]"
python -m islvit.demo --models path/to/islvit_model.zip
```

The browser opens at http://127.0.0.1:8000. Allow the camera and click **Start**, then sign with your upper body and hands in view.
`--mode auto` (the default) uses the fast skeleton stream on a CPU and fuses both streams when a GPU is present. You can force `--mode pose`, `--mode vit` or `--mode fusion`.

*Optional:* `notebooks/kaggle_3_experiments.ipynb` runs the baselines and ablations (for a write-up later).

**Google Drive backup.** On your laptop, run `rclone config create gdrive drive scope=drive`. Then put the output of `rclone config show gdrive` into a Kaggle secret named `RCLONE_CONF`.

**Tests:** `pip install -e ".[app,dev]" && pytest -q` (about 1 min on CPU).

## Status

- [x] Data pipeline, models, two-stage training, evaluation, explainability, live server (tested on synthetic data)
- [x] INCLUDE-50 frames extracted on Kaggle (958 videos, all pose-cropped)
- [x] Pose stream + fusion, live signer crop matching training
- [x] One-file model bundle + one-command demo (`python -m islvit.demo`)
- [ ] Train on Kaggle (notebook 2) and try the live demo
- [ ] Signer labelling and unseen-signer test
- [ ] Fill in the results in `paper/`

## Dataset

A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra, "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition," ACM Multimedia 2020. Data: [zenodo.org/records/4010759](https://zenodo.org/records/4010759). Please follow the dataset's licence terms.
