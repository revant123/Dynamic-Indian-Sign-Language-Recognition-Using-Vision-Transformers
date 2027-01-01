# Dynamic Indian Sign Language Recognition Using Vision Transformers

Recognises dynamic, word-level Indian Sign Language (ISL) signs from video and converts them to text. A pretrained **DeiT-Small** Vision Transformer encodes each frame. A lightweight **temporal attention head** then reads the 16 frame embeddings in order to recognise the motion that makes up a word sign. Trained and evaluated on **INCLUDE-50** (IIT Madras / AI4Bharat) on a free Colab T4.

**Live demo: [isl-to-text-tan.vercel.app](https://isl-to-text-tan.vercel.app/?guest#/studio)** (opens as a guest; reads 499 words, A–Z and 0–9 from a camera or video)

**Stack:** Python · PyTorch · Vision Transformer (DeiT) · MediaPipe · OpenCV · ONNX Runtime Web · JavaScript · HTML · CSS · Node.js · PostgreSQL · Vercel · pytest

Final-year major project, Department of Computing Technologie, SRM Institute of Science and Technology.
Team: Revant Shukla , Sujal Pareek · Guide: Navneet Nayan Sir 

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

### Results on INCLUDE-50 (50 signs, 192 test videos)

| Model | Test accuracy | Videos right |
|---|---|---|
| DeiT-Small + temporal transformer | 93.8% | 180 of 192 |
| Skeleton transformer | 93.8% | 180 of 192 |
| **Both fused** (equal weight, chosen on validation videos) | **97.9%** | **188 of 192** |

INCLUDE does not say who is signing, so the same person may appear in training and test videos. Expect lower accuracy on new people. The website uses skeleton models only; its results are [below](#results).

### From lab videos to other recordings

The lab score did not carry over. These are separately trained 50-word skeleton models, so their lab scores differ from the table above.

| 50-word skeleton model | INCLUDE lab videos (192) | BridgeConn sign dictionary (46 clips) |
|---|---|---|
| Trained on lab videos only, first run | 90.1% | 23.9% |
| + augmented clips and everyday videos of new signers | 91.1% | 54.3% |

The dictionary test is small, so single runs vary: retraining the lab-only model five times gave 30–39% on it, not 23.9%. Over three runs each, the average rose from 38.4% to 53.6%.

## Website: words, letters, numbers and sentences

`web/` is a static site that reads Indian Sign Language from a camera or an uploaded clip (up to 1 minute). Everything runs inside the browser (MediaPipe + ONNX Runtime Web), so video never leaves the visitor's device. It uses skeleton models only, not the DeiT image stream.

* **Words:** 499 words. It finds where each sign starts and ends, answers early when it is sure, shows "Not sure" with choices when it is not, and adds nothing when the movement is not a sign it knows.
* **Letters A–Z and numbers 0–9:** separate modes, because 1/I, 2/V and 0/O have the same hand shape in ISL.
* **Sentences:** fixed grammar rules put the signs into English order ("Yesterday, I, market, go" → "I went to the market yesterday."). Long sentences can come out wrong.

* **Practice:** it gives you a sign to make and checks it, hands-free. Practice signs stay out of the sentence.

The site is laid out as a small learning app (Home, Studio, Text to sign, Learn, Practice, Progress). The **Studio** is the recogniser above. **Learn** groups the signs the models know into lessons (`web/content.js`); each sign opens a short video of it. **Text to sign** plays the videos for a word, a letter, a number or a sentence; words without a video are fingerspelled (`web/tosign.js`, `web/signs.js`). **Practice** has a daily challenge, a random sign, a 60-second sprint and a word-order quiz whose answers come from the same sentence rules. **Progress** is worked out from the learner's own camera attempts, kept in the browser's localStorage (`web/store.js`). The first page introduces the site and asks people to sign in or make an account (username and password), or to choose **Try as guest**, which keeps progress in that browser only; the app opens after that, `/?guest#/studio` opens it straight as a guest, and progress follows the account across devices: `web/account.js` sends their practice records to `web/api/account.js`, a Vercel Function that stores them in Postgres. Video is never sent. The function needs a `DATABASE_URL`; without one, the first page is skipped and the app is open to everyone. It makes its own tables. The models load the first time the Studio is opened.

Run it locally: `python3 -m http.server -d web 8000`, then open http://localhost:8000.

### Results

The word model was chosen and its settings tuned on 2 validation signers, then tested on 3 other signers. After a first test of an earlier version, one cutting rule was added and the model was retrained (both decided on validation signers); these are the results of the final version.

| Test (people never seen in training unless noted) | Result |
|---|---|
| 499 words, 3 signers, one sign per clip | 87.4% right, 96.1% in the top 3 |
| INCLUDE lab videos (signers may overlap with training) | 96.9% |
| BridgeConn dictionary (46 clips; often other regional signs) | 54.3% |
| Three signs in a row, hands lowered between them (450 signs) | 80% found; 90% of the words shown are right |
| Three signs in a row, hands kept up (444 signs) | 56% found; 89% of the words shown are right |
| Everyday videos, nobody signing (12 minutes) | 2 made-up words |
| Hand held still, or seen for ¼ second (400 made-up cases) | 0 words shown |
| A real sign started, hand held, then lowered (300) | wrong word 26%, the signer's word 42%, nothing 33% |
| Letters, 1 signer (4,827 letters) | 91.7% |
| Numbers, photos of 4 people | 200 of 200 |

**Lighting** (120 clips, changed by software): unchanged 80%, dim 76%, yellow light 81%, very dark and noisy 65%, overexposed 49%.

**Limits.** With 499 words to choose from, the original 50 words are recognised less often than by the earlier 50-word model (80% against 95% on the same 120 clips). Fast signing without pauses is not supported. Weak letters are X, O, U, M and K; Q and R fail when the tracker sees only one hand. Numbers were tested on photos, not live signing. Regional signs differ, and the model may know only one of them. Fairness across skin tones, Safari and phones has not been measured.

### Reference videos

`web/signs/` holds one short silent clip for every sign, cut from the project's datasets by `python -m islvit.data.reference_clips` (see the top of the file). Words come from the ISLRTC dictionary first, then ISL-Connect, then INCLUDE. Signs differ by region, so the word model checks each clip and one it reads correctly is preferred; `checked` in `signs.json` records this, with the original file of every clip. Numbers come from ISLRTC and letters, slowed down 3 times, from ISL-Fingerspelling (CC BY-NC 4.0, **non-commercial use only**), which was cut from YouTube videos; many of the letter clips show the ISH News logo, and credit for them goes to ISH News. A sign without a clip links to a search of ISLRTC's own YouTube channel.

### Rebuild

`python -m islvit.train_words` and `python -m islvit.train_hands` train the models (see the top of each file), and `python -m islvit.export_web` writes `web/model/`. The exact clips of the earlier 50-word model are in `data/outside.csv`.

**Data:** [ISL-Connect](https://arxiv.org/abs/2612.32802) (CC BY 4.0), INCLUDE (CC BY 4.0), [ISLRTC dictionary](https://huggingface.co/datasets/silentone0725/Indian_Sign_Language_Data.gov_Rencoded), [BridgeConn sign dictionary](https://huggingface.co/datasets/bridgeconn/sign-dictionary-isl) (CC BY-SA 4.0), [Indian Dynamic Sign Language dataset](https://www.kaggle.com/datasets/pratikshadewarde/indian-dynamic-sign-language-dataset), ISL-Fingerspelling by kirandevraj (**CC BY-NC 4.0: non-commercial use only**), Kaggle letter and number photos by prathumarikeri and sarthakhambir (CC BY-SA 4.0) and biswajit002 (MIT), and HMDB51 for everyday movements.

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
  data/reference_clips.py short reference videos for the website (web/signs/)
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
  train_words.py          499-word model for the website, with a "not a sign" answer
  train_hands.py          letter and number models for the website (models/hands.py)
  export_web.py           writes web/model/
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
- [x] Trained on Kaggle: 97.9% fused on the INCLUDE-50 test videos
- [x] 499-word, letter and number models, live in the browser
- [ ] Signer labelling and unseen-signer test
- [ ] Fill in the results in `paper/`

## Dataset

A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra, "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition," ACM Multimedia 2020. Data: [zenodo.org/records/4010759](https://zenodo.org/records/4010759). Please follow the dataset's licence terms.
