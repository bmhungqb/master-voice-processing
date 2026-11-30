import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import io
    import json
    import sys
    from pathlib import Path

    import httpx
    import marimo as mo

    return Path, httpx, io, json, mo, sys


@app.cell(hide_code=True)
def _(Path, json, sys):
    # The Gradio app (final_project/code/demo/demo_all.py) runs on this sandbox at localhost:7860;
    # these cells are a front-end for it: same presets, same engines, results rendered here.
    DEMO_URL = "http://127.0.0.1:7860"
    presets = json.loads(Path("/work/demo/presets.json").read_text(encoding="utf8"))
    context_list = Path("/work/demo/biasing_list.txt").read_text(encoding="utf8")
    sys.path.insert(0, "/work/code/demo")
    import demo_all  # only for the result-card CSS

    card_css = demo_all.CSS
    return DEMO_URL, card_css, context_list, presets


@app.cell(hide_code=True)
def _(mo, presets):
    case_pick = mo.ui.dropdown(
        options={p["label"]: i for i, p in enumerate(presets)}, value=presets[0]["label"], label="Demo case"
    )
    tau = mo.ui.slider(0.0, 0.5, step=0.01, value=0.03, label="CTC-WS+VR threshold τ (dev: 0.03)", show_value=True)
    gamma = mo.ui.slider(0.0, 1.0, step=0.01, value=0.9, label="CopyNE copy threshold γ (paper: 0.90)", show_value=True)
    run_all = mo.ui.run_button(label="▶ Run all three methods", kind="success")
    return case_pick, gamma, run_all, tau


@app.cell(hide_code=True)
def _(Path, case_pick, context_list, gamma, io, mo, presets, run_all, tau):
    case = presets[case_pick.value]


    def _clip(title, path, text):
        return mo.vstack([mo.md(f"#### {title}"), mo.audio(src=io.BytesIO(Path(path).read_bytes())), mo.md(text)])


    _en, _zh = case["en"], case["zh"]
    _same = _en["audio"] == _zh["audio"]
    mo.vstack(
        [
            mo.md(
                "## Contextual biasing for ASR: **CopyNE** · **CTC-WS** · **CTC-WS+VR (ours)**\n"
                "Real inference on this sandbox's GPU. CTC-WS and CTC-WS+VR always get exactly the same audio and the same "
                f"{len(context_list.split()):,}-word context list."
            ),
            case_pick,
            mo.md(f"### {case['label']}\n{case['note']}"),
            mo.hstack(
                [
                    _clip(
                        "🇬🇧 English input → CTC-WS / CTC-WS+VR",
                        _en["audio"],
                        f"**Reference:** {_en['ref']}  \n**Rare words:** {', '.join(_en['rare'])}",
                    ),
                    _clip(
                        "Input → CopyNE" + (" (the same file)" if _same else " 🇨🇳 (Mandarin)"),
                        _zh["audio"],
                        f"**Reference:** {_zh['gold'] or '— (English audio, Mandarin-only model)'}  \n"
                        f"**Entity dictionary:** {_zh['dict'].replace(chr(10), ', ')}"
                        + (" + full test_ne.vocab (1,186)" if _zh["full"] else ""),
                    ),
                ],
                widths="equal",
                gap=2,
            ),
            mo.hstack([tau, gamma], justify="start", gap=3),
            run_all,
        ]
    )
    return (case,)


@app.cell(hide_code=True)
def _(
    DEMO_URL,
    Path,
    card_css,
    case,
    context_list,
    gamma,
    httpx,
    json,
    mo,
    run_all,
    tau,
):
    mo.stop(not run_all.value, mo.md("_Press **▶ Run all three methods** to run inference on the GPU._"))


    def _file(path):
        """upload a local clip to the Gradio app (API inputs must be uploaded files) and return its FileData."""
        with open(path, "rb") as fh:
            _up = httpx.post(f"{DEMO_URL}/gradio_api/upload", files={"files": (Path(path).name, fh)}, timeout=60)
        _up.raise_for_status()
        return {"path": _up.json()[0], "orig_name": Path(path).name, "meta": {"_type": "gradio.FileData"}}


    _en, _zh = case["en"], case["zh"]
    _data = [_file(_en["audio"]), _en["ref"], ", ".join(_en["rare"]), context_list, tau.value,
             _file(_zh["audio"]), _zh["gold"], _zh["dict"], _zh["full"], gamma.value]
    _event = httpx.post(f"{DEMO_URL}/gradio_api/call/run_all", json={"data": _data}, timeout=30).json()["event_id"]
    results, _kind = None, None
    with httpx.stream("GET", f"{DEMO_URL}/gradio_api/call/run_all/{_event}", timeout=300) as _stream:
        for _line in _stream.iter_lines():
            if _line.startswith("event:"):
                _kind = _line[6:].strip()
            elif _line.startswith("data:") and _kind == "complete":
                results = json.loads(_line[5:])
                break
            elif _line.startswith("data:") and _kind == "error":
                raise RuntimeError(f"demo app error: {_line[5:]}")
    _e1, _e2, _e3, _table, _z1, _z2, _z3 = results
    mo.vstack(
        [
            mo.Html(f"<style>{card_css}</style>"),
            mo.md("#### English: greedy CTC → CTC-WS → CTC-WS+VR (ours)"),
            mo.hstack([mo.Html(x) for x in (_e1, _e2, _e3)], widths="equal", gap=1),
            mo.accordion({"Inside CTC-WS+VR: every spotter candidate, its verifier probability and the decision": mo.Html(_table)},
                         lazy=False),
            mo.md("#### CopyNE: CTC greedy → attention (+dict) → CopyNE"),
            mo.hstack([mo.Html(x) for x in (_z1, _z2, _z3)], widths="equal", gap=1),
        ]
    )
    return


@app.cell(hide_code=True)
def _(Path, mo):
    mo.vstack(
        [
            mo.md("### 🎬 Recorded demo video (3:26, all four cases, with the audio of every clip)"),
            mo.video(src=Path(mo.notebook_dir()) / "public" / "demo.mp4", controls=True, width="100%"),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
