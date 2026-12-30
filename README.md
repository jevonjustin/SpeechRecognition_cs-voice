# cs-voice: local voice customer-service assistant

A real-time, voice-driven customer-service demo that runs entirely on a laptop CPU, with no external ASR API.
You speak, a fine-tuned Whisper model transcribes the speech as you talk, a RoBERTa classifier assigns one of 27
customer-support intents, and the app answers with a templated FAQ-style text reply.

Built as the final project for COMP6822001 Speech Recognition (BINUS University).

**Models:** [jevonjustin/SpeechRecognition_cs-voice-models](https://huggingface.co/jevonjustin/SpeechRecognition_cs-voice-models) on the Hugging Face Hub (see [Download the models](#download-the-models)).

![Default view](docs/screenshots/ui_default.png)

With **Details** (or by clicking any intent tag), the UI also shows the model, decoding preset, audio source, confidence
threshold, top-3 intents, and per-turn latency. The conversation sidebar can be resized by dragging its left edge
(double-click to reset):

![Details view](docs/screenshots/ui_details.png)

## Architecture

```
 microphone / browser tab
        │ 16 kHz mono PCM
        ▼
 app.run  (FastAPI + WebSocket UI, venv "eval")                 asr_server  (child process, venv "live")
   ├─ audio source: laptop mic (sounddevice) or browser          WhisperLive (collabora, commit f26bdd5),
   │   (getUserMedia + AudioWorklet)                             adapted: model loaded once, decode presets,
   ├─ streaming_client: client-side endpointing (Silero VAD),   ◄──► turn-boundary control frames
   │   partial and final transcripts per turn                    faster-whisper / CTranslate2, int8 on CPU
   ├─ intent: RoBERTa-base fine-tuned on 27 Bitext intents       model: Whisper base.en fine-tuned on
   │   (rule-based small talk first; confidence threshold 0.8)   FLEURS en_us + AMI IHM (or the original
   └─ replies: templates in app/replies.json                     base.en as a baseline)
```

A turn ends after 0.8 s of silence; the final transcript is the first server message that has processed audio up to
the end of speech (timeout 3.0 s). Below the 0.8 confidence threshold the app gives a generic "please rephrase" reply.

| Folder | Contents |
|---|---|
| `app/` | Backend, UI (`app/static/`), intent classifier wrapper, reply templates, functional test drivers and inputs |
| `asr_server/` | Streaming ASR server built on WhisperLive (installed package is not modified; overrides live here) |
| `streaming_client/` | WebSocket client with endpointing and turn handling |
| `eval_cs/` | Evaluation scripts (offline WER, streaming, intent), the 54-sentence test set `sentences.csv`, pinned environments `env/` |
| `asr_kaggle/` | Kaggle notebooks and their build scripts for ASR data preparation (K1), fine-tuning (K2), CTranslate2 export and evaluation (K3); `_vendor/` holds the original notebook cells they are built from |
| `kaggle_kernel/` | Kaggle notebook and build script for RoBERTa intent fine-tuning |
| `scripts/` | `dedup_split.py` (Bitext deduplication and 80/10/10 split; `splits/MANIFEST.json` records the hashes of the resulting CSVs, which are not included) and `download_models.py` |
| `tests/` | Unit tests and opt-in integration tests |

## Installation (Windows, Python 3.12.4)

Two virtual environments are needed because WhisperLive pins `tokenizers==0.20.3` / `huggingface-hub<1.0`, which
conflicts with the `transformers` version used for RoBERTa. The app runs in the "eval" environment and starts the ASR
server in the "live" environment, both at fixed paths under `eval_cs\`. Exact versions are in `eval_cs/env/`.

```powershell
# backend + intent classifier
py -3.12 -m venv eval_cs\.venv-eval
eval_cs\.venv-eval\Scripts\python.exe -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r eval_cs\env\venv-eval.txt

# streaming ASR server (WhisperLive)
py -3.12 -m venv eval_cs\.venv-live
eval_cs\.venv-live\Scripts\python.exe -m pip install --no-deps -r eval_cs\env\venv-live.txt
```

`requirements.txt` at the root is a separate tooling environment (notebooks, pytest, ruff).

## Download the models

The models are not stored in this repository. They are hosted on the Hugging Face Hub
([`jevonjustin/SpeechRecognition_cs-voice-models`](https://huggingface.co/jevonjustin/SpeechRecognition_cs-voice-models)) and placed under `artifacts/` at the paths the app expects:

```powershell
eval_cs\.venv-eval\Scripts\python.exe scripts\download_models.py
eval_cs\.venv-eval\Scripts\python.exe scripts\download_models.py --verify-only    # re-check hashes later
```

Every file is checked against a sha256 list in the script; a mismatching file is discarded. Options:
`--no-baseline` skips the original-Whisper baseline, `--with-normalizer` adds the Whisper text normalizer used by the
WER scripts in `eval_cs/`, `--with-hf-model` adds the fine-tuned Whisper in Transformers format (fp32 weights, 282 MiB; not
needed by the app).

## Running on the laptop

Run from the repository root. The command starts the ASR server as a child process, starts the backend at
http://127.0.0.1:8765 and opens the browser. The stage shows **Loading assistant…** until the models are ready, then
**Ready when you are**; press **Start conversation** (or **Space**) and speak, use the mute button (or **M**) to pause
the microphone, and press **End conversation** when done. Stop the server with **Ctrl+C** in the terminal (which also
stops the ASR server).

Mute is handled by the server, so it works with the laptop microphone too: muted audio reaches the speech recognizer as
silence. With `--source browser` the tab also stops sending real audio, and a session that stays muted longer than
`--lock-idle-s` (default 180 s) is ended so it does not keep the one-user lock.

A session ends by itself when you say goodbye ("bye", "that's all, thank you") or after `--idle-end-s` seconds without
speech (default 120; muted time counts as no speech). The live app also runs a small **demo dialogue** on top of the
single-turn replies (`app/dialogue/`: `flow.py` conversation steps, `parse.py` spoken numbers and yes/no,
`book.py` config checks, `demo.py` demo orders; texts in the `dialogue` section of `app/replies.json`):

- Order requests (track, invoice, cancel, change the order or the address, refund) follow the same safe steps: Kiko
  asks for the order number (said digit by digit, e.g. "five eight two zero one"), **reads it back** ("I heard ...,
  is that right?") so a misheard number is caught before it is used (after a miss the number can also be typed),
  then **verifies the owner** with the last four digits of the phone number, typed in a box on screen so nobody
  nearby hears them. Demo: the phone always ends in **1234**; three wrong tries hand over to an agent.
  The phone check is needed once per session. Follow-up requests without a number ("cancel it" after tracking) use
  the order being discussed, unless the user says "another order". Without a number Kiko asks once more, then gives
  the general answer.
- Tracking an order shows an order card. There is no order database, so the status and dates are **made up** from
  the order number, and the card says "Demo data".
- Actions that change an order first check its status (a shipped order can't be cancelled, a refund needs a
  delivered order), then Kiko summarizes and asks yes or no (a new delivery address is typed; an address said in the request, such as "change the address to ...", is only offered after verification, with the typing box filled in so a mishearing can be fixed). Only a clear "yes" runs it; "no" or a still unclear
  answer changes nothing. When an action isn't possible but another one is (a refund or item change before shipping),
  Kiko offers it, e.g. "Should I cancel it instead?". Confirmed changes (new address, cancelled) are remembered for
  the rest of the session. An invoice is "sent" to an email address typed in a box. Nothing is really changed or sent
  (demo). Rules and texts: `dialogue` in replies.json.
- Payment problems, complaints, and "contact customer service" get the answer first, then Kiko offers an agent. The
  answer can be said or given with the buttons on screen.
- When the classifier is unsure (below the confidence threshold), Kiko asks "Do you want to ...?" or "Do you want
  to ..., or ...?" with buttons instead of saying it didn't understand. The guesses come from a keyword backup layer
  (`dialogue.clarify.keywords`, longest phrase wins) and/or the model's top guesses (at least
  `dialogue.clarify.min_confidence`). A confident prediction that contradicts a word in the sentence
  (`dialogue.clarify.conflicts`, e.g. "change my email address" predicted as change_shipping_address) is checked the
  same way. The chosen request is handled with the original sentence (an order number in it is kept).
- Asking for a human agent shows a simulated "Connecting to an agent" screen; no agent ever joins, and the texts say so.
- Not understood twice in a row: Kiko lists the topics it can help with; three times: it offers an agent (it never
  connects one without a yes).

`--no-dialogue` turns the demo dialogue off. Text mode (`--text-file`) and the evaluation scripts never use it, so
their results are unchanged.

**Laptop microphone**

```powershell
eval_cs\.venv-eval\Scripts\python.exe -m app.run --model finetuned
eval_cs\.venv-eval\Scripts\python.exe -m app.run --model baseline      # original whisper-base.en for comparison
```

**Browser audio** (`--source browser`): the browser tab captures the microphone (getUserMedia + AudioWorklet,
16 kHz) and streams it to the backend over the WebSocket. This is the mode used when the app is opened from another
device.

```powershell
eval_cs\.venv-eval\Scripts\python.exe -m app.run --model finetuned --source browser
```

Useful options (`--help` lists all): `--device` (microphone index or name), `--input-wav F [F ...]` (replay 16 kHz
mono WAV files instead of the microphone, one file per Start), `--port` / `--asr-port` (default 8765 / 9090),
`--confidence-threshold` (default 0.8), `--idle-end-s` (default 120, 0 = never), `--no-dialogue`, `--save-audio` (saves
session audio to `logs/audio/`; only with the speaker's consent).

Session logs (`logs/sessions/*.jsonl`, `logs/server/*.log`) contain transcripts and replies; treat them as personal
data. Summarize a session with `eval_cs\.venv-eval\Scripts\python.exe -m app.logsummary logs\sessions\<file>.jsonl`.

## Sharing from the laptop with a Cloudflare quick tunnel

Hosting mode (`--hosting`, requires `--source browser`) allows one user at a time, refuses `POST /api/quit`, refuses
`--save-audio`, shows a privacy banner and protects `GET /admin/logs` with a token. A Cloudflare quick tunnel gives a
public `https://<random>.trycloudflare.com` address that forwards to `http://127.0.0.1:8765`; no Cloudflare account,
port forwarding or firewall change is needed. Install once with `winget install --id Cloudflare.cloudflared`.

```powershell
# PowerShell window A: tunnel
cloudflared tunnel --url http://127.0.0.1:8765

# PowerShell window B: app (from the repository root)
$env:ADMIN_TOKEN = & eval_cs\.venv-eval\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
eval_cs\.venv-eval\Scripts\python.exe -m app.run --model finetuned --source browser --hosting `
    --host 127.0.0.1 --port 8765 --no-browser
```

Open the address printed in window A (it answers 502 until the app is ready). Optional log download through the
tunnel, from a window where `$env:ADMIN_TOKEN` is set:

```powershell
curl.exe -f -H "Authorization: Bearer $env:ADMIN_TOKEN" -o logs.zip https://<random>.trycloudflare.com/admin/logs
```

- The address changes every time `cloudflared` starts.
- The laptop must not sleep during a session (plugged in, sleep set to "Never" or
  `powercfg /change standby-timeout-ac 0`, restored afterwards).
- Stop both processes when done (Ctrl+C in window B, then in window A): while the tunnel runs, anyone with the link
  can open the app.
- Privacy: traffic is encrypted to Cloudflare and through the tunnel, but Cloudflare terminates HTTPS on its servers.
  All processing (ASR, intent, replies) happens on the laptop; audio is not saved in hosting mode; request and reply
  text is logged in `logs/`, as the banner states.
- On a phone, open the `https://` address in a regular browser (not an in-app browser) so the microphone is allowed.

Cloud hosting (a Docker image for Hugging Face Spaces and an Azure VM setup) was prepared and tried, but not used:
the laptop plus tunnel was used for testing, so that code is not part of this repository.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest tests\test_streaming_client_turns.py   # no models needed
.venv\Scripts\python.exe -m pytest                                         # test_app_replies.py also needs
                                                                           # artifacts\roberta-base-gpu\label_mapping.json
```

`tests/test_multiturn_integration.py` is opt-in (`RUN_INTEGRATION=1`) and needs the models and your own recordings.

## Known limitations

- Partial transcripts can briefly contain hallucinations or repetition before the next decode corrects them.
- For short utterances (~1.5 s) the first partial may only appear after the utterance ends (WhisperLive needs at
  least 1 s of audio plus decode time).
- Replaying the same file twice can give slightly different final text (window boundaries depend on timing).
- One ASR session at a time; a session lasts at most one hour.
- The intent classifier only knows 27 Bitext intents and was trained on written text, not ASR output.

## Results

Offline test-set results, computed on Kaggle from the kernel outputs (details in the project report).

**ASR word error rate (%), test split** (FLEURS en_us 647 utterances, AMI IHM 12,643 utterances; Whisper English
text normalizer)

| Model | FLEURS | AMI | Combined |
|---|---:|---:|---:|
| whisper-base.en (original, HF) | 8.66 | 30.32 | 27.34 |
| fine-tuned (HF, GPU) | 11.35 | 11.77 | 11.71 |
| fine-tuned, CTranslate2 int8 (CPU), **used by the app** | 11.78 | 12.60 | 12.48 |

Fine-tuning improves meeting speech (AMI) a lot but makes read speech (FLEURS) worse. The int8 export did not pass
its own quality gate: on 200 validation rows its AMI WER drifted 2.29 pp from the HF model (limit 1.0 pp), and 60
rows were flagged by the timestamp diagnostic.

**Intent classification** (Bitext test split, 2,399 rows, RoBERTa-base seed 42): accuracy 0.9987, macro-F1 0.9988.
About 17% of the test rows have a near-duplicate in the training split, so these figures are likely optimistic for
spoken input that has passed through ASR.

**End-to-end results with live speakers**: see report.

## Acknowledgements and licenses

- The original ASR data-preparation and training code (two Colab notebooks) was written by **Erlitna** and is
  published here with permission: verbatim in `asr_kaggle/_vendor/` and in the notebook cells built from it in
  `asr_kaggle/`. The app's WhisperLive-based live ASR setup also started from Erlitna's code.
- **Whisper** (OpenAI), `openai/whisper-base.en`: MIT License.
- **RoBERTa** (Facebook AI), `roberta-base`: MIT License.
- **WhisperLive** (Collabora), commit f26bdd5: MIT License, Copyright (c) 2023 Vineet Suryan, Collabora Ltd.
  `asr_server/server.py` contains code adapted from `whisper_live/server.py`.
- **Silero VAD** (via faster-whisper): MIT License.
- **FLEURS** (`google/fleurs`, en_us) and **AMI Meeting Corpus** (`edinburghcstr/ami`, IHM): CC BY 4.0. Used for ASR
  fine-tuning and evaluation; no audio is included in this repository.
- **Bitext Customer Support Training Dataset** (27K responses sample): CDLA-Sharing-1.0. Used to train the intent
  classifier; `eval_cs/sentences.csv` and `app/functest_inputs/` contain sentences taken from it.
- **DEMAND** noise database: CC BY-SA 3.0. Used for the noisy-condition evaluation; not included in this repository.

The code is released under the MIT License (`LICENSE`). Third-party code, data and model weights keep their own
licenses listed above.
