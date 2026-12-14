# MusicAI

MusicAI is a local system that learns the **style** of one or more creators whose material you are authorized to use, then generates **new, original music** in one style or a weighted mix of styles. Everything runs offline on your own computer.

> **Principle:** Train only on material you own or are licensed or contracted to use. Every creator requires a recorded rights confirmation before training is enabled. The project trains a style adapter, not songs: it does not copy or output source recordings. Check the rights attached to your training material before publishing generated results.

## Start

### First local installation

Clone the project, install Python 3.10–3.12, and start it from its own folder:

```text
git clone https://github.com/tyskman11/musicai.git
cd musicai
python start.py setup --core
python start.py
```

The local Web UI opens at `http://127.0.0.1:8790`. `--core` installs the base application; run `python start.py setup` without that option to install the optional local ML stack.

The clone contains source code and configuration only. It contains no creator media, training data, generated tracks, model weights, database files, credentials, or API keys. All source media, models, caches, and generated files stay on the user's own computer.

### Optional local AI stack

For analysis, training, and generation, choose local model files and hardware appropriate to the machine. A NVIDIA GPU is recommended for practical model training. The application remains local-first: downloading an optional model requires an explicit configuration choice and does not use the author's services or storage.

```text
python start.py            # starts the Web UI on http://127.0.0.1:8790
python start.py doctor     # checks the environment
python start.py setup      # creates or updates the environment
python start.py version    # shows the installed version and change history
```

The change history is in [CHANGELOG.md](CHANGELOG.md). Diagnostic events are written to `logs/diagnostics.log` alongside the regular logs.

`start.py` uses only the Python standard library to bootstrap the project. It uses only MusicAI's own `.venv`, portable Python, FFmpeg, caches, temporary files, and base-model directory under `runtime/`; no neighbouring project is read or reused.

## Workflow

1. Create one subfolder per creator in `input/` and add audio or video files. Video files are analysed through their audio track.
2. Run the resumable analysis job to calculate tempo, key, brightness, dynamics, onset density, bass share, and energy curves, then create a creator style profile.
3. Record the rights basis and train the style. MusicAI fine-tunes a MusicGen decoder through a LoRA adapter and saves checkpoints after every epoch.
4. Mix up to three styles with normalized weights (shares below 10 % are dropped), describe the desired result, optionally set a tempo, and generate audio. Tracks are planned in whole bars as sections (intro, build-up, drop, breakdown, outro), each with its own prompt and level curve, and joined through continuations that start and end on bar boundaries. The first segment is time-stretched to the target tempo when two measurements agree. After rendering, the job log reports tempo, dynamic range and energy variation so results can be compared with the source songs.
5. Create up to four versions of one request at once (different seeds) and keep the best.
6. Check a trained adapter with `python start.py evaluate <creator>` (or **Adapter prüfen**): it compares the loss on training clips with and without the adapter.

CLI examples:

```text
python start.py analyze <creator>
python start.py rights <creator> "own recordings"
python start.py train <creator>
python start.py generate --style alice=70 --style bob=30 --prompt "soft piano" --seconds 90 --bpm 128
python start.py evaluate alice
```

## How it works

| Stage | Implementation |
|---|---|
| Features | FFmpeg and NumPy STFT analysis for tempo, key, spectral features, dynamics, and energy |
| Profile | Duration-weighted creator averages; mixed styles use weighted averages |
| Training | Configurable MusicGen model, EnCodec excerpts, and rank-16 LoRA adapters on decoder attention and feed-forward layers |
| Mixing | Linear combination of adapter deltas without runtime overhead |
| Generation | MusicGen generation with classifier-free guidance and continuation prompts |

## Limits

- Generating on a CPU is impractical with `musicgen-large` (measured on the NAS: roughly 4–17 minutes per second of audio). Use a machine with an NVIDIA GPU.
- MusicGen produces mono 32 kHz music and does not generate lyric vocals. `musicgen-small` is best treated as a sketching model; the shipped `config.yaml` selects `musicgen-large`, which needs 4-bit quantisation (`bitsandbytes`) on a 6 GB GPU.
- An interrupted training resumes after the last completed epoch when data, base model, rank and epoch count are unchanged.
- A 6 GB GPU is generally not sufficient for practical `medium` or `large` model training.
- Small training sets mainly teach timbre, instrumentation, and tempo/key tendencies rather than complete song structure.
- Feature extraction is an estimate and may be less reliable for ambient music, dense mixes, or frequent meter changes.
- Style mixing is linear, so very different styles can produce softer or less distinct results.
- Training and generation use only the GPU capacity available to MusicAI. Other programs on the computer can still contend for hardware resources, but MusicAI has no software dependency on them.

## Data and security

- Source files are never modified. Removing a creator removes database records only; adapters require an explicit separate action.
- The server binds to `127.0.0.1` and validates `Host` and `Origin` headers.
- Linked creator folders must lie inside `paths.nas_root`. Without that setting, the default is the network share the project lives on (on Linux: `/volumeN/<share>`), never the whole file system. The API rejects oversized or malformed JSON.
- The optional "explain with local LLM" action in the job diagnosis sends the end of a failed job's log only to `llm.base_url` (default `http://127.0.0.1:11435`), and only when you click it.
- Setup verifies the SHA-256 checksum of downloaded portable Python and ffmpeg before unpacking them.
- Paths in `config.yaml` are project-relative, so the project can be moved as a folder.

## Layout

```text
config.yaml                    paths, model, training, generation, and ports
start.py                       launcher
input/<creator>/               source music (never modified)
models/<creator>/adapter/      trained style adapter
data/                          local database and generated tracks
src/musicai/                   analysis, profile, pipeline, LoRA, generation, application, Web UI, CLI, and jobs
src/musicai/static/            single-page Web UI without a build step
tests/                         pytest suite
```
