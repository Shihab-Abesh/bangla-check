# bangla-check

How well does a speech-to-text engine hear **Bangla**? This repo runs an engine on a recording and scores its
transcript against the correct text. It was made to answer one question for our video studio: can a free local model
(Whisper) replace OpenAI's speech-to-text for Bangla videos?

**Answer (29 Nov 2026): yes - one free model beat OpenAI on our test.** The Bengali.AI contest model
(`tugstugi`, Whisper medium trained on Bangla) got **230 of 327 words** exactly right on a real 2-minute Bangla
product video, with 13% of characters wrong; OpenAI got 105 right with 28% wrong. Plain Whisper (even large-v3)
is far behind. One recording only - test more before switching. Details below.

## The test

- **Audio:** the final cut of a client's product video (Job 7): one woman speaking Bangla with English loanwords
  (BSTI, ingredient, skin tone), 1 min 59 s, studio microphone. The audio and the script are client material and are
  **not** in this repo.
- **Reference:** the approved script (327 words), written from an earlier OpenAI transcript and corrected by ear.
  That may favour OpenAI's spelling of loanwords a little; it does not explain an engine skipping whole sentences.
- **Machine:** cloud CPU, 4 cores (Intel Xeon 2.1 GHz), no GPU. Local models ran with faster-whisper, int8.
- **Settings:** language fixed to Bangla, no hint text, beam size 5.

## Results

| Engine | Where it runs | Words returned (of 327) | Words right | CER % | Longest gap (words) | Time |
|---|---|---|---|---|---|---|
| **tugstugi** (Bengali.AI, Whisper medium trained on Bangla) | local CPU | 303 | **230** | **13.0** | 9 | 342 s |
| BuzzASR Bengali (Whisper large-v3 retrained on Bangla) | local CPU | 308 | 139 | 25.3 | 62 | 264 s |
| OpenAI `gpt-4o-transcribe` (whole file) | cloud | 340 | 105 | 27.9 | 13 | 10 s |
| BanglaASR (Whisper small trained on Bangla) | local CPU | 185 | 59 | 55.7 | 109 | 414 s |
| Whisper large-v3 (full model) | local CPU | 131 | 58 | 68.8 | 99 | 310 s |
| Whisper large-v3-turbo | local CPU | 93 | 18 | 78.5 | 126 | 52 s |
| Whisper small | local CPU | 110 | 0 | 99.9 | 327 | 278 s |

- **Words right:** words in the right order and spelled exactly as in the script.
- **CER:** characters wrong (spaces and punctuation removed). Lower is better.
- **Longest gap:** the longest run of script words with nothing right in it. A large number means the engine skipped
  or garbled a long part of the speech.

What the numbers mean:
- **tugstugi** heard almost everything and spelled most words the way the script does, loanwords included
  (অলরেডি, ড্যামেজ, ইউজ). Its worst miss was 9 words: "এরকম একটা হেলদি ওয়েতে বিএসটিআই অ্যাপ্রুভড" came out as
  "বিএসটি অ্যাপ্রাউড". It takes about 3 times the audio length on 4 CPU cores (6 minutes for 2 minutes).
- **BuzzASR** spells better than OpenAI but garbled one long stretch (the "Glow Industry… Made in Thailand" part).
- **OpenAI** heard all of the speech but misspelled much of it when given the whole file (যূস for ইউজ, ডামেজ).
  In short clips its spelling is better but it dropped 4 whole sentences (a separate run: 167 words right,
  CER 41.7).
- **Plain Whisper** (small, turbo, large-v3) is not usable for Bangla: it skips long parts, and small writes Telugu
  letters and English.

**A setting that matters:** the Bangla-trained models hear at most 30 s at a time, so `bangla_check.py` cuts the
audio at pauses into pieces of at most 15 s and lets each answer run to Whisper's full length (440 tokens). A Bangla
word is several tokens; with 25 s pieces and a 220-token cap, tugstugi lost the ends of pieces and scored only
199 words right (CER 24.9), and BuzzASR 119 (CER 32.5). Those first runs are not in the table.

The reference was written from an earlier OpenAI transcript and corrected by ear. That may favour OpenAI's spelling
a little - and tugstugi still won by a wide margin.

Scores as data: `results/job7-scores.json`. whisper-small used the speech filter (`vad_filter=True`); every other
engine ran with the settings in `bangla_check.py`.

## Run it yourself

```bash
pip install -r requirements.txt
python bangla_check.py run --engine whisper-large-v3 --audio your.mp3 --out results/
python bangla_check.py run --engine openai --audio your.mp3 --out results/      # needs OPENAI_API_KEY
python bangla_check.py score --reference your-script.txt --out results/
```

Engines: `tugstugi-medium`, `buzzasr-bengali`, `whisper-large-v3`, `whisper-large-v3-turbo`, `whisper-small`, `banglaasr`, `openai`.

**Models are not stored in this repo.** Whisper large-v3 is one 3.1 GB file; GitHub refuses files over 100 MB, and
its large-file storage (Git LFS) caps a file at 2 GB on Free and Pro plans. `bangla_check.py` downloads each model
from Hugging Face at a pinned version (`REVISIONS`), so every run tests exactly the same weights.

Each large model needs about 3.5 GB of free disk and 4-7 GB of RAM (tugstugi and BuzzASR are 3.1 GB downloads).
A GPU makes the local models many times faster.

## Limits of this test

One recording, one speaker, one topic. A different voice, a noisier room or a model fine-tuned on more Bangla data
could score differently - run `bangla_check.py` on your own recordings before deciding.
