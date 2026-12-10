# AGENTS.md — Fizgig fork (O:\Fizgig)

Distilled from the Claude Code session transcript
(`C:\Users\marduk191\.claude\projects\O--Fizgig\2e87b4c8-f0d8-454f-a1bc-095fbc35422c.jsonl`,
2026-07-28 → 2026-11-22, ~400 session resumes) plus the project memory files under
`C:\Users\marduk191\.claude\projects\O--Fizgig\memory\`. Last upstream state: **v9.9.5**
(`f5fec2bb`), merge commit `b6a985a8`, branch tip `246db851`, pushed 2026-12-10.
torch 2.15.0+cu134, pillow 13.0.0.

## Learned User Preferences

- Fix an in-scope problem in the same turn instead of reporting it and asking "want me to?"; flagging without acting has drawn sharp corrections repeatedly.
- When an upstream merge bumps a pin in `requirements.txt`, upgrade the venv to match and re-verify as part of the merge rather than leaving the install as an instruction for the user.
- Don't leave out the user's local changes from commits — "stop leaving out shit, i made the changes and want the fucking commits."
- No PRs. The user declined one explicitly; fork updates go straight to the branch.
- Verify by running, not reasoning: "it should work" is not acceptable evidence. Measured claims over plausible ones.
- Terse output, no preamble. Commits and code stay normal prose.

## What this repo is

- A fork of **shootthesound/Fizgig** — a LoRA / fine-tune trainer. "Fizgig 8" is a **web app**
  (entry point `fizgig.py`, server in `src/fizgig/web/server.py`); the old Tk GUI
  (`lora_trainer_gui.py`), `launch.pyw` and classic launchers are deleted.
- User files live in `user_data/` (prefs, models, dataset TOML), migrated once on first
  Fizgig 8 start (`user_data.migrate()` at import). The user's real tree was migrated
  2026-10-18.
- **Remotes:** `origin` = `shootthesound/Fizgig` (read-only upstream), `fork` =
  `marduk191/Fizgig`. All fork work is on branch **`gpu-select-and-caption-encoding`**;
  fork `master` is a plain mirror of upstream.

## Past decisions (chronological)

1. **2026-07-28 — branch purpose.** Two features: (a) select which GPU to use on
   multi-GPU setups, on the Preferences page; (b) caption encoding — Krea 2 cache prep
   crashed with `UnicodeDecodeError: 'utf-8' ... byte 0x92` on a cp1252 caption file.
2. **2026-07-28 — forking.** "fork this and upload commits" → `marduk191/Fizgig`.
   "don't do a PR" → the standing merge routine (below) with no PR ever.
3. **2026-07-28 — Windows CUDA fragmentation.** Default allocator retries 9×, worst step
   84 ms on a fragmentation repro (~5% headroom). Fork sets `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`
   on Windows (0 retries, 3.8 ms). `expandable_segments` was rejected on Windows by torch 2.10;
   as of torch 2.15 Windows honours it, but the fork **keeps cudaMallocAsync** (re-measured
   2026-11-08, both work, switch needs a real training A/B). Rejected alternatives, measured:
   `max_split_size_mb` (~20× slower), `garbage_collection_threshold:0.8` (nothing),
   `roundup_power2_divisions:16` (retries 9→5 only). Opt out: `FIZGIG_NO_EXPANDABLE=1`.
4. **2026-08-14 — keep the test suite.** Upstream deleted all of `tests/` and gitignored it.
   The user chose to **keep them tracked on this fork** — they are the only assertion
   coverage for verifying upstream merges and have already caught real regressions.
   The fork's `.gitignore` deliberately omits the `tests/` entry with a comment saying so.
   When upstream deletes `tests/` again, git silently removes any fork test it never edited —
   after every merge, compare `git ls-tree HEAD tests/` against the index and restore
   (9 of 23 went that way on 2026-09-17).
5. **Adoption rule.** Upstream keeps adopting, relocating, or deleting what the fork patches.
   When that happens: take upstream's version as the base, port only what's still missing.
   When a patched file is deleted, `git log origin/master --diff-filter=D -- <file>` finds
   where its job went; re-place the patch there. Caption reading was retired this way on
   2026-11-22 (see below).
6. **2026-10-05/06 — continual-learning.** A stop-hook mines this transcript into CLAUDE.md /
   memory (`O:\Fizgig\.claude\continual-learning-index.json`). CLAUDE.md is git-ignored
   (.gitignore line 2) on purpose; AGENTS.md is the tracked reference.
7. **2026-10-15 — Fizgig 8 merge.** 482-commit merge; the web app replaced the Tk GUI.
   Real regressions found and fixed in-scope: the user's GPU pin would silently die
   (gpu_index migration lived in the deleted GUI); the unpinned wrong-card bug (NVML 0 =
   3060 vs CUDA 0 = 5090) in 3 places; cp1252 caption crash in the web Captions tab.
8. **2026-11-22 — v9.8.5 merge.** 346 commits, five conflicts, all resolved; upstream
   adopted the fork's caption fix in full (`dataset/caption_file.py`), so the fork's
   `caption_text.py` was deleted. Two merge bugs fixed before commit: a module-level
   `@torch.no_grad()` decorator in the optimizer settings file crashed the torch-free
   server import (fork has a lazy `_no_grad`); the new Open-window file picker mangled
   the fork's LoRA picker start-folder list.
9. **2026-12-10 — v9.9.5 merge.** 73 commits, zero conflicts. Headline: Ideogram 4.6
   training support. One real regression found and fixed in-scope: `checks/memsim.py`'s
   `simulated_card` capped the real card's per-process memory fraction at `REAL_CAP`
   (0.05%) and never restored it, so every test after a simulated block inherited a
   ~16 MB card — `test_native_gqa` died with "16.29 MiB allowed". Fixed by capturing and
   restoring the fraction (marked `[fork]`); full `checks/` went 1329/1 → 1330/0.

## Completed features (fork work still carried, all marked `[fork]`)

- **GPU selection (the branch's namesake).** UUID in `CUDA_VISIBLE_DEVICES`
  (order-independent); legacy `gpu_index` → `cuda_device` migration in
  `user_data._repoint_prefs`; `server._unpinned_gpu_uuid()` makes the unpinned case use
  CUDA device 0 (the 5090), not NVML index 0 — used in `_chosen_gpu` and
  `_poll_stats_loop`; `gpu_env` drops a stale pin, judging only rows that have a uuid
  (the ROCm synthetic "AMD GPU" row has none). With `helper_local_gpu` set (second Fizgig
  on the other GPU), the fork pins by uuid the card `helpers.local_gpus()` kept back,
  instead of upstream's bare "0".
- **Windows `cudaMallocAsync`** in `fizgig.py` and `src/fizgig/families/train.py`, above
  `import torch`, guarded by `"torch" not in sys.modules` (setting it after torch loads
  asserts internally).
- **Torch-free server import.** `training/optimizers.py` and `utils/image.py` import torch
  inside `create_optimizer` / `preprocess_image`, not at top level (top-level import cost
  2.0 s vs 0.48 s server startup). Upstream keeps re-adding module-level torch use there;
  grep for any top-level `torch.` in those two files, not just `import torch`.
- **LoRA picker candidates.** `loraStart`/`refStart` in app.js return lists; `browse()` and
  the native-window branch of `pick()` send repeated `path=`; `server._browse` and
  `_native_pick` resolve them through `Handler._first_folder` (called via the class so
  stand-ins work), opening the first folder that exists.
- **Startup reporter** in `fizgig.py`: under pythonw, a message box plus
  `user_data/launch_error.log`; replaces upstream's reporter that died with `launch.pyw`.
- **`run_fizgig_console.bat` / `.sh`** run `fizgig.py`; must stay separate files because
  the updater restores the shipped launchers.
- **Simulated-card fraction restore** in `checks/memsim.py` `[fork]`: `simulated_card`
  caps the real card at `REAL_CAP` (0.05%) for the simulated launch, then restores the
  previous per-process memory fraction on exit. Without the restore, any real-CUDA test
  running after a simulated block inherits a ~16 MB card and OOMs on the first allocation.
- **Fork test suite:** 25 files, **568 checks** (2026-12-10; grew with upstream's
  surfaces — compare counts every merge), ~5× upstream's deleted
  harness. `test_gpu_env` covers the fork's GPU logic; `test_caption_text` pins upstream's
  caption module. Run: `PYTHONPATH=src ./venv/Scripts/python.exe tests/test_*.py`.

## Big upstream features now on this branch (context, not fork work)

- **Frankenstein mode in Studio** — blends MiniMax H3 Image + H3 video block-by-block
  (int8 ConvRot basis blending, AdaLN refit per timestep table), per-block 0-1 sliders,
  ✨Motion presets, "Save blend as a new base" (21 GB write with progress), block-swap
  compatible, runs 16-32 GB cards.
- **Studio:** render queue with primary-LoRA swap without reload; two-tab model/LoRA
  ownership; no-LoRA renders (base model alone); H3 Image sizes up to 12288 wide;
  H3 Image loads on a 16 GB card (32 blocks streamed); full H3 Image fine-tune at 5e-5.
- **AMD/ROCm:** MIOpen database path fixes (Windows + Linux), `FIZGIG_MIOPEN=0` escape
  hatch, wide-attention VAE decode fix for big-head VAEs.
- **Simulated-GPU check harness** (`checks/simgpu.py`, memsim) — card memory of a real
  launch on CPU; per-family launch checks on simulated 16/24 GB cards
  (`FIZGIG_MEMSIM=1`, needs CUDA torch, skipped in CI).
- **Captioning:** any-encoding caption reading (fork-origin, now upstream's
  `dataset/caption_file.py`), Qwen3-VL + JoyCaption registry, offline tokenizers
  (Anima/ACE-Step/SDXL from HF cache).
- **Ideogram 4.6** — training adapter in every preset (slider preset 5e-5), base-model
  picker, block-only LoRA, unbatched preview conditioning; MOSS-Image presets; measured
  compile/memory figures; 8 GB text encoder quantised as the normal path.
- **Misc:** text-encoder unload frees VRAM (collector + cache return), GGUF/non-safetensors
  refused by first eight bytes, Vimoo Glyph-ByT5 re-download from Glyph-SDXL-v2.

## The merge routine ("pull and merge the latest upstream commits and update fork")

1. `git fetch origin`; merge `origin/master` into `gpu-select-and-caption-encoding`.
2. Resolve conflicts per the adoption rule; update retargeted fork tests.
3. Verify (all must run on the finished tree):
   - Fork suite: `PYTHONPATH=src ./venv/Scripts/python.exe tests/test_*.py` — count PASS,
     FAIL/Traceback **and** non-zero exit codes (a crash at import prints zero FAIL lines).
     Compare the total check count against the last merge — a test that crashes at import
     hides all its checks (v9.6.3 dropped 516 → 469 this way).
   - Upstream `checks/` (pytest, not in the venv): `pip install --target <scratch>/pytestlib
     pytest`, then `sys.path.append(<that dir>)` (APPEND — the target dir bundles an older
     `packaging`) and `pytest.main(['checks'])`. 1330 tests as of v9.9.5, ~12 min.
   - Smoke test from a **scratch copy** (`git ls-files -co --exclude-standard -z | tar
     --null -T - -cf - | tar -xf - -C <scratch>`), started with the real venv as
     `fizgig.py --web --port 7911`; the API needs `X-Fizgig-Token` from the page's
     `<meta name="fizgig-token">`. Check both GPUs listed, prefs, and that
     `_unpinned_gpu_uuid()` gives the 5090. Stop the server by command line afterwards.
   - Real caching only when caching code changed and the 5090 is idle:
     `src/fizgig/families/cache.py --family krea2 --stage latents|text --dataset_config
     <toml> --model <path>`, TOML pointed at an empty scratch cache dir. Run it with
     `PYTHONPATH=O:/Fizgig/src ./venv/Scripts/python.exe` from the repo root and
     `--device cuda:0` (the 5090 — CUDA order is the opposite of NVML's). The cache
     files are named `<stem>_<h>x<w>_krea2drv.safetensors` (latents) and
     `<stem>_krea2drv_te.safetensors` (text) — count them by those suffixes, not by a
     `latent` prefix. v9.9.5 changed the caching path (krea2 native GQA, `keep` masks,
     the compile boundary, dataset prep), so the real run is required, not optional.
     Verified 2026-12-10 on the 5090: 40/40 latents + 40/40 text caches written.
4. Commit, then push **both** `fork/gpu-select-and-caption-encoding` and
   `origin/master:refs/heads/master` (no PR), verify with `gh api`.

Pitfalls learned the hard way:
- **Never `git stash` (even with a pathspec) while a merge is in progress** — it reset a
  merge-added file out of the index. Back files up to scratch and copy back instead.
- After staging, check `git status` for `??` files — new fork files get left out.
- `O:\Fizgig` as cwd makes `fizgig.py` shadow the `fizgig` package (and runs
  `user_data.migrate()` on import, which moves the user's real files). Probes and tests
  run from a scratch cwd with `PYTHONPATH=O:/Fizgig/src`; tests insert only `REPO/src`,
  never `REPO`. Importing web modules creates an empty `user_data/` — `rmdir` it after.
- The venv's `python.exe` is a launcher; the real interpreter is its child (Python312) —
  inspect that one.
- Machine: RTX 3060 (12 GB) + RTX 5090 (32 GB). **NVML and CUDA enumerate them in
  OPPOSITE order** (NVML 0 = 3060, CUDA 0 = 5090). Never assume NVML index == CUDA index;
  verify by printing `torch.cuda.get_device_name(0)`.
- User runs ComfyUI on the 5090 (port 8188) and LM Studio on the 3060; check
  `nvidia-smi` before loading big models.

## Open TODOs / known issues

- **Uncommitted local (intentional, left out of the commits):** user deleted
  `output_loras/.gitkeep` (shows `D` in git status), plus untracked
  `output_loras - Shortcut.lnk`, `Launch Fizgig.bat - Shortcut.lnk` and `.claude/`.
- **3 of 28 simulated-GPU family launch checks fail on a simulated 16 GB card**
  (`minimax-16` and `minimax_image-16` OOM in Text Encoder Caching at 13.96/14.11 GB;
  `qwen_image21-16` OOMs in Training, moving the model back to the card after a preview
  render, at 14.05/14.11 GB) — all near-misses on the simulated 14.11 GB card; needs a
  real 16 GB card to confirm; measured 2026-12-10 (`FIZGIG_MEMSIM=1`, 62 min run).
- **Upstream `checks/` is skipped in CI** (needs CUDA torch) — the fork's `tests/` is
  what actually gates merges here.
- No TODO/FIXME markers in `src/` as of 2026-12-10.
