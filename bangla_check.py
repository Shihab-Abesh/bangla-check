"""bangla-check: how well does a speech-to-text engine hear Bangla?

Runs one engine on an audio file and scores its transcript against a correct reference text.

    python bangla_check.py run   --engine whisper-large-v3 --audio talk.mp3 --out results/
    python bangla_check.py run   --engine openai           --audio talk.mp3 --out results/   # needs OPENAI_API_KEY
    python bangla_check.py score --reference reference.txt --out results/                   # table of every run

Engines: whisper-large-v3, whisper-large-v3-turbo, whisper-small (faster-whisper, CPU, int8),
         banglaasr (Whisper small fine-tuned for Bangla, transformers),
         buzzasr-bengali (Whisper large-v3 retrained on Bangla only), tugstugi-medium (Bengali.AI contest model,
         Whisper medium) - these two hear the audio in speech pieces of at most 15 s cut at pauses,
         openai (gpt-4o-transcribe, whole file).
Models are downloaded from Hugging Face at a pinned version (REVISIONS) - they are never stored in this repo.

Scores (reference vs transcript, after removing punctuation):
  words returned   how many words the engine wrote (far below the reference = it skipped speech)
  words right      words in the same order as the reference, spelled exactly the same
  CER %            characters wrong (spaces removed), lower is better
  longest gap      the longest run of reference words with nothing right in it (a big number = speech skipped)
"""
import argparse
import difflib
import json
import os
import time
import unicodedata
from pathlib import Path

# exact model versions on Hugging Face, so a re-run tests the same weights
REVISIONS = {
    "Systran/faster-whisper-large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    "mobiuslabsgmbh/faster-whisper-large-v3-turbo": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
    "Systran/faster-whisper-small": "536b0662742c02347bc0e980a01041f333bce120",
    "bangla-speech-processing/BanglaASR": "89c3a1b9585be48d9527cd8964c150fe2eebdbaa",
    "BuzzASR/bengali": "79f1010fece241070161a9b72ea644f70e71a070",
    "bengaliAI/tugstugi_bengaliai-asr_whisper-medium": "da605cc1bd2f60a18d8e440e977ddfa921a88e63",
}
# Bangla-trained Whisper models run with transformers on speech pieces (they hear at most 30 s at a time)
HF_WHISPER = {
    # settings from the model card; the Bangla/transcribe prompt is built into its generation config
    "buzzasr-bengali": {"repo": "BuzzASR/bengali",
                        "gen": {"num_beams": 1, "no_repeat_ngram_size": 3, "repetition_penalty": 1.2}, "prompt": None},
    # empty model card: standard Whisper start tokens for Bangla transcription
    "tugstugi-medium": {"repo": "bengaliAI/tugstugi_bengaliai-asr_whisper-medium", "gen": {"num_beams": 4},
                        "prompt": ["<|startoftranscript|>", "<|bn|>", "<|transcribe|>", "<|notimestamps|>"]},
}
WHISPER = {
    "whisper-large-v3": "Systran/faster-whisper-large-v3",
    "whisper-large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "whisper-small": "Systran/faster-whisper-small",
}


def words(text: str) -> list[str]:
    """Letters, Bangla vowel signs (Unicode category M - not matched by regex \\w) and digits; everything else splits."""
    text = unicodedata.normalize("NFC", text)
    return "".join(ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in text).split()


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def speech_pieces(audio: str, max_s: float = 15.0):
    """The recording cut at pauses into speech pieces of at most max_s seconds (16 kHz mono float arrays)."""
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    wav = decode_audio(audio, sampling_rate=16000)
    ts = get_speech_timestamps(wav, VadOptions(threshold=0.35, min_silence_duration_ms=300, speech_pad_ms=200,
                                               max_speech_duration_s=max_s))
    return [wav[t["start"]:t["end"]] for t in ts]


def transcribe(engine: str, audio: str, threads: int) -> str:
    if engine in HF_WHISPER:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        torch.set_num_threads(threads)
        cfg = HF_WHISPER[engine]
        path = snapshot_download(cfg["repo"], revision=REVISIONS[cfg["repo"]])
        proc = WhisperProcessor.from_pretrained(path)
        model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float32).eval()
        extra = {}
        if cfg["prompt"]:
            ids = proc.tokenizer.convert_tokens_to_ids(cfg["prompt"])
            if proc.tokenizer.unk_token_id in ids:
                raise SystemExit(f"{engine}: its tokenizer lacks one of {cfg['prompt']}")
            extra["decoder_input_ids"] = torch.tensor([ids])
        out = []
        for piece in speech_pieces(audio):
            feats = proc(piece, sampling_rate=16000, return_tensors="pt").input_features
            with torch.inference_mode():
                # Whisper answers at most 448 tokens; a Bangla word is several tokens, so never cap below that
                ids = model.generate(feats, max_new_tokens=440, **cfg["gen"], **extra)
            out.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
        return " ".join(out)
    if engine in WHISPER:
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        repo = WHISPER[engine]
        path = snapshot_download(repo, revision=REVISIONS[repo])
        model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=threads)
        segs, _ = model.transcribe(audio, language="bn", beam_size=5, vad_filter=False,
                                   condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs)
    if engine == "banglaasr":
        import torch
        from transformers import pipeline

        torch.set_num_threads(threads)
        repo = "bangla-speech-processing/BanglaASR"
        asr = pipeline("automatic-speech-recognition", model=repo, revision=REVISIONS[repo], device="cpu",
                       chunk_length_s=30, stride_length_s=5)
        return asr(audio, generate_kwargs={"language": "bengali", "task": "transcribe"})["text"]
    if engine == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY") or os.environ.get("Chat_API_KEY"))
        with open(audio, "rb") as f:
            return client.audio.transcriptions.create(model="gpt-4o-transcribe", file=f, language="bn").text
    raise SystemExit(f"unknown engine {engine}")


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    text = transcribe(a.engine, a.audio, a.threads)
    secs = round(time.time() - t0, 1)
    (out / f"{a.engine}.txt").write_text(text, encoding="utf-8")
    json.dump({"engine": a.engine, "seconds": secs, "threads": a.threads, "audio": Path(a.audio).name},
              open(out / f"{a.engine}.json", "w"))
    print(f"{a.engine}: {secs:.0f} s, {len(words(text))} words")


def score(ref_text: str, hyp_text: str) -> dict:
    ref, hyp = words(ref_text), words(hyp_text)
    rc, hc = "".join(ref), "".join(hyp)
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    blocks = sm.get_matching_blocks()
    gap, pos = 0, 0
    for b in blocks:                       # reference words between two matched blocks were not heard right
        gap, pos = max(gap, b.a - pos), b.a + b.size
    return {"ref_words": len(ref), "words": len(hyp), "right": sum(b.size for b in blocks),
            "cer": round(100 * edit_distance(rc, hc) / max(1, len(rc)), 1), "gap": gap}


def cmd_score(a):
    ref = Path(a.reference).read_text(encoding="utf-8")
    rows = []
    for f in sorted(Path(a.out).glob("*.txt")):
        meta = json.load(open(f.with_suffix(".json")))
        rows.append({"engine": f.stem, "seconds": meta["seconds"], **score(ref, f.read_text(encoding="utf-8"))})
    rows.sort(key=lambda r: r["cer"])
    n = rows[0]["ref_words"] if rows else 0
    lines = [f"| Engine | Words returned (of {n}) | Words right | CER % | Longest gap (words) | Time |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['engine']} | {r['words']} | {r['right']} | {r['cer']} | {r['gap']} | {r['seconds']:.0f} s |"
              for r in rows]
    table = "\n".join(lines)
    print(table)
    json.dump(rows, open(Path(a.out) / "scores.json", "w"), indent=1)
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engine", required=True, choices=[*WHISPER, *HF_WHISPER, "banglaasr", "openai"])
    r.add_argument("--audio", required=True)
    r.add_argument("--out", default="results")
    r.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    s = sub.add_parser("score")
    s.add_argument("--reference", required=True)
    s.add_argument("--out", default="results")
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_score(a)


if __name__ == "__main__":
    main()
