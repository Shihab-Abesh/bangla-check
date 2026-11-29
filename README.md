# bangla-check

How well does a speech-to-text engine hear **Bangla**? This repo runs an engine on a recording and scores its
transcript against the correct text. It was made to answer one question for our video studio: can a free local model
(Whisper) replace OpenAI's speech-to-text for Bangla videos?

**Answer (29 Nov 2026): no.** On a real 2-minute Bangla product video, the best local model got 59 of 327 words
exactly right and missed long parts of the speech; OpenAI got 105 right and missed no part. Details below.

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
| OpenAI `gpt-4o-transcribe` | cloud | 340 | 105 | 27.9 | 13 | 10 s |
| BanglaASR (Whisper small trained for Bangla) | local CPU | 185 | 59 | 55.7 | 109 | 414 s |
| **Whisper large-v3 (full model)** | local CPU | 131 | 58 | 68.8 | 99 | 310 s |
| Whisper large-v3-turbo | local CPU | 93 | 18 | 78.5 | 126 | 52 s |
| Whisper small | local CPU | 110 | 0 | 99.9 | 327 | 278 s |

- **Words right:** words in the right order and spelled exactly as in the script.
- **CER:** characters wrong (spaces and punctuation removed). Lower is better.
- **Longest gap:** the longest run of script words with nothing right in it. A large number means the engine skipped
  or garbled a long part of the speech.

What the numbers mean:
- **Whisper large-v3** wrote only 131 words for 327 spoken. It skipped about 100 words in one stretch, and many of
  the words it did write were misspelled (যোস for ইউজ, ডামেজ for ড্যামেজ, পিকাস for বিকজ). It took 5 minutes for
  2 minutes of audio on 4 cores.
- **BanglaASR** did a little better than large-v3 but still lost a third of the speech and took 7 minutes.
- **Whisper small** wrote Telugu letters and English sentences: unusable for Bangla.
- **OpenAI** heard all of the speech. Its spelling is often wrong when it hears a whole 2-minute file at once (that is
  why it gets only 105 words exactly right); in short clips its spelling is much better but it can drop a sentence,
  so the studio runs two OpenAI models and checks the result against the script.

Scores as data: `results/job7-scores.json`. Earlier runs in the same table: whisper-small used the speech filter
(`vad_filter=True`); every other engine ran with the settings in `bangla_check.py`.

## Run it yourself

```bash
pip install -r requirements.txt
python bangla_check.py run --engine whisper-large-v3 --audio your.mp3 --out results/
python bangla_check.py run --engine openai --audio your.mp3 --out results/      # needs OPENAI_API_KEY
python bangla_check.py score --reference your-script.txt --out results/
```

Engines: `whisper-large-v3`, `whisper-large-v3-turbo`, `whisper-small`, `banglaasr`, `openai`.

**Models are not stored in this repo.** Whisper large-v3 is one 3.1 GB file; GitHub refuses files over 100 MB, and
its large-file storage (Git LFS) caps a file at 2 GB on Free and Pro plans. `bangla_check.py` downloads each model
from Hugging Face at a pinned version (`REVISIONS`), so every run tests exactly the same weights.

Needs about 3.5 GB of free disk for large-v3 and about 4 GB of RAM. A GPU makes the local models much faster, but
speed was not the problem: accuracy was.

## Limits of this test

One recording, one speaker, one topic. A different voice, a noisier room or a model fine-tuned on more Bangla data
could score differently - run `bangla_check.py` on your own recordings before deciding.
