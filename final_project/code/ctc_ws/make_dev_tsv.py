"""is21-style reference TSV for LibriSpeech dev sets (uid, text, rare words of the utterance, []), so that dev-clean/dev-other can be
scored with the official score.py exactly like the test sets. Rare = in is21 all_rare_words.txt (same rule as the is21 test refs)."""
import json, sys
from pathlib import Path
work = Path(sys.argv[1]); d = work / "is21"
rare = {w.strip().lower() for w in open(d / "all_rare_words.txt", encoding="utf8") if w.strip()}
for sub in ("dev-clean", "dev-other"):
    lines = []
    for tr in sorted((work / "LibriSpeech" / sub).glob("*/*/*.trans.txt")):
        for l in open(tr, encoding="utf8"):
            uid, text = l.strip().split(" ", 1); text = text.lower()
            lines.append(f"{uid}\t{text}\t{json.dumps(sorted({w for w in text.split() if w in rare}))}\t[]\n")
    (d / f"{sub}.biasing_100.tsv").write_text("".join(lines), encoding="utf8"); print(sub, len(lines))
