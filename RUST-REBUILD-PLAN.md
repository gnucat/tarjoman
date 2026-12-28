# Tarjoman — Rust Rebuild Plan

Rebuild the Python/PyQt6 codebase (~17.4k LOC source, ~13.7k LOC tests) in Rust,
**excluding the Aether/Psiphon "secure connection" tunnel subsystem**
(the thing `scripts/fetch_aether.py` fetches and `tunnel.py` runs).

**Rebranded to Tarjoman** after M3: the crates are `tarjoman-core` /
`tarjoman-app` / `tarjoman-cli`, the binary is `tarjoman`, `APP_NAME` is
`tarjoman` (so the config folder is `%APPDATA%\tarjoman\` and
`~/.config/tarjoman/`), and the env vars are `TARJOMAN_*` — with
`KAMAN_CONFIG_DIR` still honoured as a fallback. **The Python tree was
rebranded too** (see §9.5): `kaman_core.py` → `tarjoman_core.py`,
`kaman-ai-translator.iss` → `tarjoman.iss`, every `KAMAN_*` var → `TARJOMAN_*`,
and the prose in every doc. Six groups of names are deliberate hold-outs
(the sibling app `Kamand`, the author and repo slug, the published installer's
file name, `CHANGELOG.md`'s history, and the repo root directory) — listed in
§9.5. Two data-compatibility costs of the rename are recorded in D4 and §9.3.

Status: **M1–M4 done; M5 in progress — CI, the installer script, the
config-folder decision and the docs sweep are done, and the Python-tree
retirement is decided (gated on the integration-script port).**
`tarjoman-core` is ~95% ported (20
top-level modules + the `engines` and `extract` slices, 28 files, 27,692 LOC,
405 tests green). `tarjoman-app` is the full iced shell — all eight M3 slices,
60 tests. **`tarjoman-cli` is done** — the headless whole-book runner, the
Phase-1 gate, 16 tests. The **iced spike is done and passed**: `tarjoman-app`
renders Persian with full Arabic contextual shaping and bidi (6.0 MB stripped
release binary), so D1 is a verified choice and not just an elimination (§4,
§5). Decisions D1–D7 are **resolved**; the open questions in §8 are answered.
What remains is M5 (§5): the first CI run's verdict on the `cfg(windows)`
code, and the Python-tree retirement.

---

## 1. Scope

### 1.1 What gets ported

| Python | LOC | Role | Rust target |
|---|---|---|---|
| `tarjoman_core.py` | 6,233 | Qt-free core: config, DPAPI secrets, i18n message tables, 12 directions/prompts, chunking, context control, structure analysis, engines (Gemini / OpenAI-compatible / Anthropic), QC pipeline, output cleanup, page pipeline, PDF/EPUB extraction, glossary, JobStore, book export | `crates/tarjoman-core` (lib) |
| `translator_app_v3.py` | 6,344 | PyQt6 shell: main window, settings dialog (4 tabs), batch dialog, workers (QThread), theme/RTL, crash guard, cursor contract, connection pill, export UI | `crates/tarjoman-app` (bin) |
| `tests/*.py` | ~13,700 | ~50 standalone `check()`-style test scripts (no pytest) | `cargo test` (unit + integration) |
| docs / README / CHANGELOG / .iss / icon | — | User docs, installer, icon | Adapted (drop tunnel sections) |

### 1.2 What gets excluded (the Aether tunnel subsystem)

| Dropped | LOC | Why |
|---|---|---|
| `tunnel.py` | 3,308 | Aether process lifecycle, port ladder, Windows Job Object, monitor, geo probing, proxy resolution |
| `psiphon_servers.py` | 325 | Signed Psiphon server list (bootstrap for the tunnel) |
| `updater.py` | 576 | Both update engines are tunnel cores (Aether + Psiphon list) |
| `local_router.py` | 503 | Exists only to route 9Router through the tunnel ("Tunnel for localhost") |
| `scripts/fetch_aether.py` | 136 | Fetches the Aether core into `vendor/` |
| `vendor/` (Aether + Psiphon binaries) | — | Gitignored; no longer needed |
| Tunnel-specific tests | ~5,000 | `test_tunnel_340/3418`, `test_tunnel_access_358`, `test_tunnel_flags_359`, `test_tunnel_ladder_350`, `test_tunnel_ui_340`, `test_stale_aether_3610`, `test_local_router_3417`, `test_updater_3419`, `test_job_object_3611`, `fake_aether.py` |
| Tunnel UI/settings/strings | — | Settings "Secure connection" group, connection pill, monitor thread, mid-book tunnel rebuild (3.6.18), secure key-page browser window, tunnel strings in fa/en/ar |
| Tunnel-adjacent tests (prune, don't drop whole) | ~3,000 | `test_browser_key_341`, `test_pill_*`, `test_identity_fallback_single_3510`, `test_3618`, `test_close_368`, `test_key_page_3511`, `test_settings_353/354/357`, `test_testconn_*` — keep the non-tunnel assertions |

**Net ported source: ~12.6k LOC** (core + shell). Net dropped: ~4.85k LOC source + ~5k LOC tests.

Note the ported Rust is *larger* than the Python it replaces (27.5k vs 6.2k for the
core alone) — that is expected, not bloat. Python's dynamic typing, dict-key
stringly-typed access and `**kwargs` defaults collapse into explicit types,
`Option`, enums and real function signatures, and every one of those carries a
doc comment and tests.

### 1.3 What replaces the tunnel's job

- **Direct connection** to the provider, full stop.
- `reqwest` honors system/env proxies (`HTTPS_PROXY`) natively — the app already
  supported a manual proxy field for Gemini and a system-proxy fallback, so the
  engine-level `proxy_url` parameter stays. The tunnel was only ever a *source*
  of a proxy URL; removing it leaves the knob intact for a future re-add.
- Route badge (Direct / Secure / Connecting…) → static or removed.
- "Get key" opens the provider page in the **normal browser** (no secure window,
  no dedicated profile).
- No mid-book tunnel rebuild; a dropped connection is just a transient error
  (the existing retry/split-section paths already cover it).

---

## 2. Target architecture

Keep the existing **core / shell split** — `tarjoman_core.py` is already Qt-free,
which is exactly the seam that makes this rebuild tractable.

```
tarjoman/
├── .github/workflows/ci.yml     CI — fmt/clippy/test/release (ubuntu+windows)
├── RUST-REBUILD-PLAN.md        this file
├── tarjoman_core.py             Python tree — stays until parity (§5, M5)
├── translator_app_v3.py
├── tarjoman.iss
└── rust/                       Cargo workspace (D6)
    ├── Cargo.toml              [workspace] members = [core, app] (cli at M4)
    ├── scripts/
    │   ├── gen_ui_strings.py    233  generates tarjoman-app's UI string table
    │   └── mkpdf.py              81  dependency-free fixture PDF (screenshot book)
    ├── docs/                   iced-spike.png, m3-shell-{rtl,ltr}.png,
    │                           m3-langbar-{rtl,ltr}.png, m3-book-{rtl,ltr}.png,
    │                           m3-worker-{rtl,ltr}.png, m3-batch-{rtl,ltr}.png,
    │                           m3-settings-{ltr,rtl}.png, m3-testconn-{ltr,rtl}.png
    └── crates/
        ├── tarjoman-core/         (lib — NO GUI deps; 27,729 LOC, 405 tests)
        │   └── src/
        │       ├── lib.rs               19 `pub mod` + re-exports
        │       ├── types.rs       284  Lang, QualityMode, PageRoute
        │       ├── error.rs       160  Message/Quota/Transient/Cancelled
        │       ├── i18n.rs        740  fa/en/ar tables, msg(), msg_fmt()
        │       ├── secrets.rs     280  DPAPI FFI + b64 + fallback log
        │       ├── config.rs   1,502  Paths, Config, Profiles, migration
        │       ├── jobs.rs        697  JobStore
        │       ├── chunking.rs    286  pack_units/split_long_unit/rolling_context
        │       ├── directions.rs 1,287 12 directions + prompt builders
        │       ├── cleanup.rs   2,594  ZWNJ, markdown strip, FSI/PDI, response→output
        │       ├── page.rs        710  text-layer health, repeated lines, routing
        │       ├── qc.rs        1,977  suspicious paragraphs, review passes
        │       ├── glossary.rs    642  candidates, prompt block, AI pass
        │       ├── verify.rs      728  digits, numbers multiset, verification
        │       ├── structure.rs 1,093  analyze_structure, prompt block, AI pass
        │       ├── context.rs   1,000  BookContext, structure cleaning,
        │       │                    structure_shape (pub — the AI pass reads it)
        │       ├── jsonutil.rs    501  parse_json_response and friends
        │       ├── export.rs      859  TXT (BOM) / Markdown / HTML
        │       ├── extract/
        │       │   ├── mod.rs   1,239  3.6.13 layout engine + classification
        │       │   ├── pdf.rs     869  mupdf edge, table markdown, page_jpeg_at
        │       │   │                    (+ impl PageImage — the HTML export)
        │       │   └── epub.rs  2,090  _XhtmlBlocks, native XHTML
        │       ├── _regexprobe.rs 105  regex-vs-re facts (§9)
        │       ├── engines/        ← M1, done
        │       │   ├── mod.rs   1,427  object-safe Engine trait, EngineBase,
        │       │   │              make_engine, retry/timeout helpers, url host
        │       │   ├── openai_compat.rs 2,451  3.5.8 probe, SSE stream,
        │       │   │              model discovery, connection test
        │       │   ├── gemini.rs      985  hand-rolled REST, vision,
        │       │   │              indicator assets
        │       │   ├── anthropic.rs   675  beta headers, cost estimation
        │       │   └── cost.rs        446  page cost model, base64 image sizes
        │       └── translate.rs  2,059  ← M2, done — the page pipeline:
        │                              PageInput, PageRequest, PagePipeline,
        │                              Shared/SharedRef, PageHooks, PageStats
        ├── tarjoman-app/              ← M3, slices 1–8 done — the app
        │   ├── src/main.rs   3,452  App/Message/update: window chrome, theme,
        │   │                    RTL, UI i18n, rfd pick, page turn, the worker
        │   │                    thread and its event stream, cancel, status hide,
        │   │                    the batch state machine and its messages, the
        │   │                    settings dialog's messages and its save/reset,
        │   │                    the connection test, the AI structure pass, the
        │   │                    three save-menu handlers, and the crash guard's
        │   │                    shell-side catch (update, view, workers)
        │   ├── src/crash.rs   222  the crash guard: crash.log in the config
        │   │                    folder, the panic hook, the payload reader
        │   ├── src/book.rs   1,458  Book/PageJob: open, structure, navigation,
        │   │                    per-page translate worker, WorkerEvent and
        │   │                    WorkerHandles, stats, review, structure cache,
        │   │                    ai_structure_sample, location_retry, PageAction
        │   ├── src/batch.rs    897  the batch worker: BatchState/BatchParams,
        │   │                    BatchJob::gather, BatchEvent, pause/resume/
        │   │                    cancel, quota and delay guards (BatchWorker)
        │   ├── src/settings.rs 1,129 the settings dialog: SettingsTab, the
        │   │                    three panes, provider stash/reload, the
        │   │                    Anthropic gateway memory, template editors,
        │   │                    the Test/Cancel connection button
        │   ├── src/save_menu.rs 355 the btn_save dropdown: a custom menu-button
        │   │                    widget (Tooltip's delegation pattern) over
        │   │                    iced's overlay::menu, with a backdrop that
        │   │                    closes it on any press or Escape
        │   ├── src/dialogs.rs  543  the modals: the whole-book form, the
        │   │                    Anthropic cost question and the QMessageBox
        │   │                    notice (QDialog port), plus the shared
        │   │                    overlay/panel helpers
        │   ├── src/view.rs     653  the bars + workspace, page image/text and
        │   │                    translation panels, status and progress bars,
        │   │                    the modal Stack, the save menu button (init_ui)
        │   ├── src/strings.rs  832  GENERATED — edit the generator, not this
        │   └── assets/fonts/        Vazirmatn Regular + Bold (OFL), bundled
        └── tarjoman-cli/              ← M4, src/ is EMPTY
```

**Concurrency model (locked):** `tarjoman-core` stays **synchronous** — blocking
`reqwest`, std threads. The GUI owns worker threads. Parallel sections are capped
at `config::MAX_PARALLEL_REQUESTS` (3) by the caller, mirroring Python's
`BoundedSemaphore(3)`. No async runtime, no tokio. This keeps the core 100%
headless-testable and makes the GUI framework the only thing that changes with D1.

---

## 3. Dependency mapping (Python → Rust)

Decisions below are what was **actually built**, not what was proposed.

| Python | Rust | Notes |
|---|---|---|
| PyQt6 | **iced 0.14** | D1. See §4. |
| PyMuPDF (`pymupdf`) | `mupdf` 0.8 | Same underlying MuPDF C lib, so span-level extraction (the 3.6.13 rejoin logic) ports closely. Compiles MuPDF's C — slow first build, then cached. |
| Pillow | `image` 0.15 | JPEG/PNG only, default-features off. |
| `google-genai` SDK | `reqwest` + hand-rolled Gemini REST | Makes all three engines uniform. **M1.** |
| `urllib` / `http.client` | `reqwest` 0.13 (blocking, json) | System + `HTTPS_PROXY` proxies replace the tunnel's plumbing. |
| pydantic | `serde` / `serde_json` | Config validation is hand-written (`validate_config`), not derived. |
| DPAPI (ctypes) | **raw `extern "system"` FFI** to crypt32/kernel32 | No `windows` crate. `cfg(windows)` means the Linux build never touches it; base64 fallback is what tests exercise. |
| `zipfile` + `ElementTree`/`HTMLParser` | `zip` 9 + `roxmltree` 0.21 | EPUB native XHTML. `_XhtmlBlocks` is a streaming tokenizer, not a DOM — ported as one. |
| `ThreadPoolExecutor` | `std::thread::scope` + semaphore | Max 3 parallel requests. |
| `threading` / QThread | worker threads + channels | GUI-specific (M3). |
| `json`/`re`/`base64`/`hashlib`/`tempfile`/`time` | `serde_json`/`regex`/`base64`/`sha1`/`tempfile`/`std::time` | `sha1`, not `sha2` — the job filename digest must match the Python one or existing `jobs/` files orphan. |
| `collections.Counter` | `HashMap` / `BTreeMap` | |
| `html` escape | hand-rolled | The `html_escape` crate was dropped; escaping lives in `export.rs`. |

`chrono` is present for the RFC-3339 timestamps in `encrypt_fallback.log`, and is
`cfg(windows)`-only — the fallback log is written by the DPAPI path alone.
Likewise `tempfile` is a dev-dependency only.

---

## 4. Decisions — resolved

**D1 — GUI framework: `iced` 0.14.** Not a spike outcome; an elimination:

- **Tauri** — ruled out by the build environment, not taste: `webkit2gtk-4.1`,
  `libsoup-3.0` and `javascriptcoregtk-4.1` are absent, so it cannot build here.
- **egui** — ruled out on the top requirement: `fontdue` does no Arabic
  *contextual shaping*, so a Persian-first UI renders isolated glyphs.
- **iced** — `cosmic-text`/`rustybuzz` gives Arabic/Persian contextual shaping
  **and bidi**, which is the #1 requirement (§7.1). Cost: a thinner widget set,
  so tabs and dialogs are hand-built.

Two facts about where that shaping actually lives, recorded because the dependency
graph misleads:

- `cosmic-text` (and the `rustybuzz` it drives) is a dependency of
  `iced_graphics` / `iced_tiny_skia` — **not** of `iced_core`. `iced_core`'s own
  text-adjacent dep, `lilt`, is *animation* ("interruptable, transition based
  animations"), not shaping. Do not read it as the text engine.
- `iced_core` ships `basic-shaping` and `advanced-shaping` features, so 0.14 can
  do **less** shaping than it is capable of unless the right one is enabled.

Feature set, given the Linux/Mac/Windows + lightweight requirement: **`default-
features = false`** plus `["tiny-skia", "advanced-shaping", "x11", "wayland"]`.
0.14's `default` pulls *both* renderers and both Unix backends, and `wgpu` is the
heavy one (Vulkan + Metal + DX12 + OpenGL + WebGPU) and the usual source of
blank-window reports. `tiny-skia` is the light renderer that still covers all
three platforms. The executor is a three-way choice (`thread-pool` | `tokio` |
`smol`) — take **`thread-pool`**, since §2 mandates a synchronous core with no
async runtime. Environment check for the three targets: `gtk+-3.0`, `x11`,
`wayland`, `fontconfig` and `freetype2` are present; `webkit2gtk-4.1` is not
(which is what rules Tauri out). Only `x86_64-unknown-linux-gnu` is installed
here, so the Mac and Windows legs are untested until M5.

**The spike ran, and it passed.** `crates/tarjoman-app` is a real window now
(`src/main.rs`, 81 LOC; screenshot in `rust/docs/iced-spike.png`): a Persian
paragraph plus a mixed-script line, with a button toggling `Shaping::Advanced`
against `Shaping::Basic` so the difference is visible on screen rather than
inferred. On Linux/X11 with `tiny-skia`: contextual forms connect, lam-alef
joins, ZWNJ gaps hold, word-final forms appear, and the bidi line keeps its
LTR islands (`with Latin iced-0.14`, the digit runs) in logical order while the
paragraph itself runs RTL. Release binary: **6.0 MB stripped** (`lto`,
`codegen-units = 1`) — the "lightweight" requirement, quantified.

Three facts the spike cost, recorded so M3 does not rediscover them:

- **iced 0.14 does not consult system fonts.** The global `FontSystem`
  (`iced_graphics::text::font_system`) starts from `Iced-Icons` alone (plus
  Fira Sans under the `fira-sans` feature), so an Arabic-script UI renders
  tofu unless the app *bundles* its font: `Application::font(bytes)` loads it
  and `.default_font(Font::with_name("Vazirmatn"))` selects it. Vazirmatn
  (OFL) is bundled in `crates/tarjoman-app/assets/fonts/` — one answer for all
  three platforms, where the installed fonts differ.
- **`Shaping` is not at iced's root** (E0432): it lives in
  `iced_core::widget::text` and is reachable as `iced::widget::text::Shaping`.
  Same for `LineHeight`, which `.line_height(1.8)` accepts via `From<f32>`.
- **The 0.14 entry point is `iced::application(boot, update, view)`** with a
  builder (`.title()`, `.font()`, `.default_font()`, `.window()`, `.run()`),
  not the 0.12 `Application` trait plus `iced::Program`. `boot` is any
  `Fn() -> State`; `update` and `view` are plain fns.

What the spike does *not* settle: paragraph **alignment** still defaults to
left, and the default theme is light — RTL layout and theming are M3's work,
not the renderer's.

**D2 — 9Router / `local_router`: dropped** with the tunnel.
**D3 — Updater: dropped** with the tunnel.
**D4 — Data compatibility: yes.** Read the existing
`%APPDATA%\kaman-ai-translator\config.json` + `jobs/`; match the stored
`dpapi:` / `b64:` prefixes so a Python-written key decrypts here. `config.json`
is set aside as `.corrupt.bak` rather than lost when unparseable.
*Rebranded since:* `APP_NAME` is now `tarjoman`, so the config folder moved to
`%APPDATA%\tarjoman\` and a Python-written config is no longer picked up
automatically — `TARJOMAN_CONFIG_DIR` (or the still-honoured
`KAMAN_CONFIG_DIR`) points the app at the old folder. The DPAPI entropy also
changed (`tarjoman|dpapi|v3`), so a Windows key the Python app encrypted no
longer decrypts; the base64 path is unaffected.
**D5 — Platform: Windows-only target**, but it must build and test on Linux now,
so DPAPI is `cfg(windows)` and the base64 path is what CI exercises.
**D6 — Repo placement: `rust/` workspace inside this repo.** The Python tree
stays until parity (§5, M5).
**D7 — Version: `3.7.0`**, continuing the Python line.

---

## 5. Roadmap & status

### Phase 1 — Core port — **~95% done**

| # | Slice | Status |
|---|---|---|
| 1 | `types` `error` `i18n` `config` + `secrets` (DPAPI) `jobs` `chunking` `directions` | ✅ done |
| 2 | `structure` `context` `jsonutil` `extract/{mod,pdf,epub}` | ✅ done |
| 3 | `cleanup` `page` `qc` `glossary` `verify` | ✅ done |
| 4 | `export` | ✅ done |
| 5 | `engines` + `make_engine` + parallel cap | ✅ done |
| 6 | `translate_page` — the page pipeline | ✅ **M2 done** |
| — | Port the ~30 Qt-free `tests/*.py` scripts | 🔶 partial (405 `#[test]` run on Linux, 408 declared; integration scripts pending) |

**M4 (the CLI) closes the Phase-1 gate** — the whole-book run with no GUI exists
and is tested — so the only Phase-1 work left is the integration-script port.

The core is functionally complete: every module of `tarjoman_core.py` has a Rust
equivalent and the whole suite is green. What is left inside Phase 1 is the
test-script port, and outside it M5 (M3 and M4 are done).

### Remaining milestones

**M1 — `engines/`. ✅ Done.** `mod.rs` (object-safe `Engine` trait + `EngineBase` +
`make_engine`, 1,427 lines), `openai_compat.rs` (2,451), `gemini.rs` (985),
`anthropic.rs` (675), `cost.rs` (446). Python L2763–3895 (~1,130 lines): three REST
engines, model discovery, SSE streaming, retry/backoff, cost estimation,
`ensure_indicator_assets`. The Gemini SDK is hand-rolled REST, so all three engines
share one transport, one retry policy and one cancellation contract.

Two contract notes that the tests now pin down (both cost a debugging cycle —
see §9.4 lesson 6):

- The 3.5.8 loopback probe (`loopback_is_listening`) is a bare TCP connect that
  sends nothing, so it is a *probe*, not a request. The scripted-server fixture
  recognises it and does not hand it a canned reply — otherwise the first
  scripted reply is spent on the probe and every later assertion is off by one.
- "Nothing is listening" is exercised against **port 1**, not against an
  ephemeral port that was bound and dropped: a dropped port can be re-grabbed by
  a concurrently-running test's own fixture.

**M2 — `translate_page`. ✅ Done.** Python L4045–4282 → `translate.rs`, 2,059
lines, 21 tests. This is the orchestration core that glues M1 and everything
above it together: extraction, the 3-way route decision, chunking, the rolling
context, the process-wide request cap, quota-stop, the transient split-and-retry
ladder, verification and the review passes.

Four contract notes the tests now pin down, each of which cost a debugging cycle:

- **One `PagePipeline` per page, not one per branch.** Python created the
  `stats` dict, `quota_stop`, `stats_lock` and the 480s `deadline` once at the
  top of `translate_page`, and every chunk — the recursive ones included —
  shared them. Building the pipeline three times, once per route branch, gave
  three deadlines, three request counts and a quota flag nothing could see.
  The shape now is `PagePipeline` (owns the `&mut Engine`, so `generate`'s
  `&mut self` is satisfied without a lock) plus `Shared`/`SharedRef` behind an
  `Arc<Mutex<_>>` for everything the chunks share.
- **`PageStats::requests` has two writers, and both are load-bearing.**
  `SharedRef::note_request_absolute` is the engine's own `on_request` callback
  (Python's `engine.on_request = _on_request`), installed by `translate_page`;
  `SharedRef::note_request` is Python's `finally` fallback for an engine that
  never moved its counter. The real engines exercise the first, a fake in the
  tests exercises the second, and `request_counts_cover_this_page_only` /
  `an_engine_that_does_not_count_still_charges_the_page` keep both honest.
- **`PageHooks::on_requests` is owned; the other three are borrowed.** It is
  called from inside `generate`, through the `Arc` the page's state lives
  behind, so it must outlive the borrow that set it. That is also why `Shared`
  carries no `Debug` derive: `Box<dyn FnMut>` has none.
- **The QC counters are accumulated on a local and merged back.**
  `review_pass` / `agreement_repair_pass` take `&mut QcStats` while their
  `generate` closure re-locks `Shared`, so the live struct cannot be handed
  over; `SharedRef::qc_snapshot` + `merge_qc` is the port of Python mutating
  the `stats` dict in place. Cloning into a local and dropping it was a silent
  no-op until `the_qc_counters_reach_the_page_stats` caught it.

What M1 leaves it to consume, so it is written against a known surface:

- `Engine` is object-safe; `make_engine` builds one from a `Config` profile and
  hands back a `Box<dyn Engine>`. `as_any` is the `isinstance` substitute for
  reading a provider-specific knob (Anthropic's cost estimate, Gemini's model
  list) without naming the type.
- `generate(prompt, system, image_png, json_mode, on_delta) -> Result<String>`.
  `system` is the *effective* prompt (direction + quality block already folded
  in — §9.2). `on_delta` receives the **accumulated** reply, throttled, not one
  incremental piece.
- `RunStats` already exists in `engines/mod.rs` as the shape `translate_page`
  builds and the engine reads `requests` off.
- Cancellation is cooperative: `EngineBase::check_cancel` runs *before* a prompt
  is recorded, so a cancelled engine never starts a request. `test()` propagates
  `Error::Cancelled` rather than reporting a failed connection.
- Parallelism is the caller's job — the crate is synchronous (§2).

**M2.5 — the iced spike. ✅ Done.** The question §7.1 leaves open is answered:
0.14's `cosmic-text` **does** Arabic/Persian contextual shaping and bidi on this
toolchain, verified visually on Linux/X11 (`rust/docs/iced-spike.png`). The API
traps, the bundled-font decision and the release-binary size live in §4 D1.
`tarjoman-app` is no longer empty: an 81-LOC window plus two Vazirmatn faces.
That spike window has since been replaced by the M3 slice-1 shell (§5); the
findings above are what the shell is built on.

**M3 — `tarjoman-app` (iced GUI).** `translator_app_v3.py`, 6,344 lines. **The
weakest testability area** (§6). **All eight slices are done.** Slice order,
and where each stands:

| # | Slice | Status |
|---|---|---|
| 1 | Shell — window chrome, theme, RTL, UI i18n | ✅ **done** |
| 2 | Main window — page view, navigation, panels | ✅ **done** |
| 3 | Worker lifecycle — busy lock, status, progress, cancel | ✅ **done** |
| 4 | Batch dialog + batch worker (pause/resume/cancel) | ✅ **done** |
| 5 | Settings dialog (3 tabs) + provider switching | ✅ **done** |
| 6 | Connection test, cost dialog, quota guard, fallback | ✅ **done** |
| 7 | Export UI, reviewed marks | ✅ **done** |
| 8 | Worker lifecycle, crash guard, close semantics | ✅ **done** |

**Slice 1 — done.** `tarjoman-app` now holds `main.rs` (272), `view.rs` (274) and
the generated `strings.rs` (790), plus `rust/scripts/gen_ui_strings.py` (187)
which produces that table from Python's `STRINGS`, minus the tunnel keys (§1.2).
What is ported: the header / nav / language / review bars and the source–
translation workspace, in `ModernTranslatorApp.init_ui`'s order, with Python's
`QFrame#bar` bands reproduced as hairline-divided rows rather than cards;
`Config::theme` (explicit or `system`, tracked through `iced::system::theme`);
RTL by mirroring each row by hand, because iced has no layout direction;
`ui_lang` for fa/en/ar including Python's `S()` fallback and `num()` digit
localisation; the bundled Vazirmatn face as the single font source; and an
`rfd` file pick (native dialog on all three platforms) wired to `lbl_file`.
The double lock of `on_src_changed`/`on_tgt_changed` is ported and tested.

Verified on screen in three configurations (`rust/docs/m3-shell-rtl.png`,
`m3-shell-ltr.png`, `m3-langbar-rtl.png`, `m3-langbar-ltr.png`): default fa →
RTL mirrored, Persian-Indic digits, light; `ui_lang=en, theme=dark,
direction=fa2en` → LTR, ASCII digits, dark, page column left; `ui_lang=ar,
theme=light, direction=en2ar` → RTL, Arabic-Indic digits, Arabic strings.

**Slice 2 — done.** `tarjoman-app` gained `book.rs` (672): `Book` (owns a
`PdfDoc`, the page cursor, the `JobStore`, structure and stats), `PageJob` +
`page_translation` (the worker: re-opens the document on its own thread because
`mupdf::Document` is not `Send` — the Rust analogue of Python's `view_doc`), and
`sample_book`, the dependency-free fixture used by every app-level test. `main.rs`
(711) grew the message set and a `blocking()` helper that runs work on a thread
and maps a dropped sender to `Noop` for a window closed mid-task. `view.rs`
(419) renders the real panels: the page image via `iced::widget::image` (the
`image` feature), the source text (right-aligned when RTL), and the translation
panel, with every button locked per `setEnabled` semantics.

What is ported: opening a book from the `rfd` pick (or `TARJOMAN_OPEN`, the env
seed used for screenshots), the page image / source-text toggle, page
navigation with bound checks, translating the current page into the panel with
`translate::translate_page`, storing it per page in the `JobStore`, the copy
button, the reviewed mark (refused without a translation, and persisted), and
the translated/reviewed stats line. `PdfDoc` now implements `context::BookSource`,
closing the last core gap slice 2 needed; `engines/mod.rs` gained the
`Box<E>` / `&mut E` blanket `Engine` impls so `translate_page` can accept
`make_engine`'s `Box<dyn Engine>`.

Verified on screen in two configurations (`rust/docs/m3-book-ltr.png`,
`m3-book-rtl.png`): a 6-page book opened, page 1 of 6 with Next enabled and
Previous/Copy/Save locked, the page image rendering real content, the stats
line, and the RTL run mirroring the workspace with the translation column
first. The `TARJOMAN_OPEN` seed is untested on purpose — it reads process-global
env, which the parallel runner makes racy (§9.4 lesson 12).

**Slice 3 — done.** `book.rs` (840) gained `WorkerEvent` (`Status` / `Partial` /
`Done`), `WorkerHandles` — the channel half, the shared `Arc<AtomicBool>` cancel
flag and the shared request counter — and
`page_translation(job, Option<&WorkerHandles>)`, which wires the four
`PageHooks` that Python's `SinglePageWorker` closed over its own signals.
`main.rs` (986) gained the `App::cancel` / `App::status_epoch` fields, the
`WorkerEvent` / `CancelTranslation` / `HideStatus` messages, a worker thread in
`translate_current_page` feeding `Task::run(rx, Message::WorkerEvent)`, and
`on_page_translated` / `on_page_failed` / `on_page_cancelled` / `hide_after`.
`view.rs` (561) gained `status_bar` and `progress_row`, the `accent_color` /
`track_color` / `combo_style` helpers, and a `mirror_row` helper that `hbar` and
the progress row now share.

What is ported: `set_busy` (L5671) locking every control Python disables while a
worker runs — nav, both combos, translate, batch, save, view-source, reviewed and
copy; the status bar with its cancel button and the 6s auto-hide; the
indeterminate progress row; partial streaming into the panel through
`PageHooks::on_partial`; cooperative cancel through `should_continue`; and the
done / failed / cancelled endings, each with its own status line. The combo lock
is enforced in `update` as well as drawn, because iced's `pick_list` has no
disabled state (§9.4 lesson 17).

Verified on screen in two configurations (`rust/docs/m3-worker-ltr.png`,
`m3-worker-rtl.png`): a worker parked on a black-hole proxy so the busy state is
still on screen when the shot is taken — locked bars, the accent status line,
the progress row and a live Cancel button, mirrored in the RTL run. `TARJOMAN_TRANSLATE`
is the seed that starts the first translation alongside `TARJOMAN_OPEN` (§9.4
lesson 14).

One bug this slice fixed in **already-committed** code: `nav()` passed `copy_live`
where `actionable` wants `locked`, so Copy was enabled exactly when it should have
been dark. The condition is now derived from the job (`Book::has_translation`)
rather than from the panel text, which is what `refresh_current_page` (L5590)
consults — and that fixes `chk_reviewed` too, since Python disables both in the
same `else` branch. See §9.4 lesson 18.

**Slice 4 — done.** `tarjoman-app` gained `batch.rs` (871) and `dialogs.rs`
(509). `batch.rs` is the `BatchWorker` port: `BatchState` — the run's handles,
the params a quota stop keeps for a relaunch, `paused`, live-follow, the
started/done page lists, the last `(done, total)` fraction, the open dialog and
the owed cost question — with `controls_visible` / `pause_label` as its two
derived views; `BatchParams` and `PendingBatch`; `BatchJob::gather`, which
copies what the thread needs and **overwrites** the config's request delay with
the run's (L2340); `BatchEvent` (Status / PageStarted / PageDone / Paused /
Quota / Finished / Failed); `BatchHandles` — the channel, the cancel flag and
the request counter — and `run_batch` / `one_page`, which wire the same four
`PageHooks` the single-page worker closes over its own signals, save each page
**before** delivering it (L2493), carry the rolling context tail across pages,
and run the QC pass only in fast mode (L2449). `dialogs.rs` is the two
`QDialog`s: the whole-book form (the range radio, from/to fields that clamp and
then sort the reversed pair the way L4219 does, the structure / QC checkboxes,
the 0–30s delay) and the Anthropic cost question, whose body the shell
pre-renders because `anthropic_cost_body` takes six placeholders.

`main.rs` (1,785) gained `App::batch` / `App::nav_locked` and the fourteen
batch messages; `refresh()` became a thin wrapper over
`refresh_page(keep_output)` so a batch page landing must not clear the panel;
`turn_page` stops live-follow the moment the user turns a page themselves
(L5630); `launch_pending` resolves params from the pending run or, failing
that, the kept ones — which is what makes a quota-stop relaunch work; and the
`on_batch_*` handlers mirror Python's, including `on_batch_page_done`'s
`sep\ntext\n\n` append. `view.rs` (633) grew the pause button (labelled from
`pause_label`), the batch branch of Cancel, the determinate progress bar from
`batch.progress`, and the nav lock while a run is up. `book.rs` (1,053) gained
the structure enrichment the form's checkbox drives: `ensure_structure` now
samples the real per-page dicts instead of the document alone, and `enrich`
cleans headings and the TOC against one shape.

The modal is the one place the port changes shape rather than copies it: iced
has no `QDialog::exec`, so `view()` stacks the dialog over the window in a
`Stack` and the overlay *is* the modality — `opaque` swallows every click, and
`nav_locked` is the model-side half of the same lock. Because an in-stack
overlay has no window-manager edge, the scrim dims the window behind and the
panel carries a shadow; a Qt dialog gets both for free from the WM.

Verified on screen in two configurations (`rust/docs/m3-batch-ltr.png`,
`m3-batch-rtl.png`): the form up over a dimmed window in both directions, the
range locked to the whole book with the from/to fields dark, and the RTL run
mirroring the workspace under the same modal. `TARJOMAN_BATCH` is the seed that
raises the dialog at boot alongside `TARJOMAN_OPEN` (§9.4 lesson 14). The suite is
now 36 app tests: nine in `batch.rs`, five in `dialogs.rs`, one in `book.rs`
(the structure cache), and six shell-level ones covering the form→pending
transition, the pause relabel and resume, the quota relaunch, the finished-run
idle, live-follow stopping on a page turn, and the appended page output.

Two things slice 1 deliberately left open, both recorded in §9.3: the
paper-and-ink palette is only partly ported, and `btn_save`'s three-item menu
has no iced `dropdown` equivalent yet.

**Slice 5 — done.** `tarjoman-app` gained `settings.rs` (1,115): the settings
window, the port of `SettingsDialog` (L2640). `SettingsTab {General, Keys,
Advanced}`; `SettingsDialog` carries the form (`cfg`, the masked key, the
dialog's own status line, the reset confirmation, the three advanced
groups' open/closed state) plus the two template editors as `TextEditor`s and
the Anthropic gateway memory. Five newtypes (`ProviderChoice`, `ThemeChoice`,
`UiLangChoice`, `QualityChoice`, `AnthropicBaseChoice`) make each `pick_list`
option draw as a localized label while the `Message` carries the raw value —
the same carry-the-value-over-re-deriving rule lesson 10 established; the
option type never appears in a message.

**Three tabs, not four.** Python's fourth tab — *connection* — drove the Aether
tunnel subsystem, which §1.2 drops. Without the tunnel there is nothing for it
to configure, so its only job (open the provider's key page) moved onto the
keys tab as a button, behind `_update_get_key_visibility`'s rule (L3476): the
OpenAI button appears only once a key-page URL has been typed.

**Provider switching is state, not a widget callback.** `_on_provider_changed`
(L3405) stashes the typed values into the outgoing engine's profile, reloads
the incoming engine's, re-stamps the Gemini endpoint version and re-labels
every field. iced's `pick_list` hands the selection back as a `Message`, so
that dance lives in `SettingsDialog::set_provider` and the view only draws the
current `Config`; `config::switch_provider` does the stash/reload itself. The
Anthropic *base-mode* memory — a custom gateway the user typed, kept across a
switch to "default" and back (L3440) — is `SettingsDialog::anthropic_custom_url`,
re-seeded on every landing on Anthropic exactly where Python re-seeded it, and
`apply_anthropic_base_mode` (L3817) points the field at the direct endpoint or
the remembered gateway. The field's enabled state is the view's job
(`on_input_maybe`), driven off the mode.

**`config.rs` gained `key_page_url_for` / `is_valid_key_page_url`** (L1123):
the `KEY_PAGE_URLS` table plus the rule that https to any host counts and http
only to a local test target. The OpenAI entry is the *editable* profile field
(the flat `key_url` as the legacy fallback) rather than a fixed table entry.

**The structure template editors** are `TextEditor`s (L3070-3104) inside the
structure section, seeded from `book.structure()`'s `headings`/`labels` arrays
and merged back into the stored structure on save — into the object, not over
it, because the job also keeps `toc`, `ai_summary`, `glossary`, `names` and the
candidate list that this dialog does not edit. They are enabled only when a
book is open, which in iced means *attaching the `on_action` only then*: a
0.14 `TextEditor` with no callback is inert, so the lock needs no disabled
state. `SettingsDialog::template_seed` / `structure_lines` are the two
seams, both unit-tested.

**`main.rs` (2,445) gained 27 `Message::Settings*` variants** — the opener plus
26 that carry a value — and their arms, `App::settings`, and eight free
functions: `open_settings` (L5205's seeding — load, seed the template, open),
`save_settings` (L3966), `apply_saved_config` (L5259 — a language change
rebuilds every string and refreshes), `reset_settings` (L3893), `get_key`,
`open_data_folder`, `open_in_browser` (the platform opener — `open` /
`explorer` / `xdg-open`, where Qt's `QDesktopServices` ended up calling on X11
and Wayland) and `seed_settings` (the `TARJOMAN_SETTINGS` boot seed).

**Seventeen fields are managed; the rest of `config.json` is not.** A save
re-reads the config from disk and overwrites only the seventeen the dialog
owns, so the direction, the temperature and the chunk sizes a GUI run cannot
reach survive a settings save — the trap lesson 9 recorded, closed at the
source. Reset is the same contract read the other way: `reset_settings`
(`Config::reset_settings`) keeps the keys, the server addresses and the engine
profiles, and the dialog **stays open**, re-opened from the fresh config with
its own status line saying so — Python did not close it either.

**The validation redirect.** Both `translate_current_page` and
`open_batch_dialog` validate *before* opening (§9.3): with no key there is
nothing to run, so the settings dialog opens instead of a form whose start
could only fail, and the shell's status line carries the validation message.
This is why `batch_app`'s test fixture now sets an `api_key` and saves — the
default config fails validation.

`dialogs.rs`'s `overlay` now checks `app.settings` **first** — it is the thing
the user opened last and the one the validation paths redirect to — and three
helpers (`section`, `primary_button`, `dialog_panel`) went `pub(crate)` so the
settings panel reuses the dialog chrome rather than re-declaring it.
`view.rs`'s modal condition and `mirror_row` likewise. `gen_ui_strings.py`
gained an `EXTRA` table for the two strings the Rust side needs that Python
never put in `STRINGS` (it passed them inline to `QMessageBox`'s standard
buttons): `reset_yes` / `reset_no` in fa/en/ar, regenerating `strings.rs` (796).

Verified on screen in two configurations (`rust/docs/m3-settings-ltr.png`,
`m3-settings-rtl.png`): the General tab up over a dimmed workspace in light and
in dark — the engine / model / quality / structure sections with the Gemini
model default, the three structure checkboxes, the seeded template editor, and
the three tab buttons with the active one accented. Both shots are cropped to
the dialog, so the workspace behind is only partly visible. `TARJOMAN_SETTINGS`
is the seed that raises it at boot alongside `TARJOMAN_OPEN` (§9.4 lesson 14).
The suite is now **43 app tests**: five in `main.rs` covering the open/seeding,
the provider stash and the Anthropic gateway memory, the save's
managed/unmanaged split and the template merge, the reset, and both validation
redirects — plus two in `settings.rs` (the template seed and the editor's line
trimming).

**Slice 6 — done.** Three things the earlier slices had deferred, all of them
*Python had them and the port did not yet*: the settings dialog's connection
test, the model-driven deep structure pass, and the batch run's `QMessageBox`
notices. `main.rs` (2,966) grew `App::test` / `App::ai_structure` /
`App::message`, six messages and their arms, and seven free functions.

**The connection test is the button, not a dialog.** `btn_test` (L3177) lives in
the settings dialog's own button row (`settings.rs`'s `button_row`, L521) and
*becomes* Cancel while a test runs (L3930) — the label is derived from
`app.test`'s `done` flag, so there is one button and two states rather than a
test button and a cancel button. `start_test_connection` validates the **live
form** (`dialog.collect()`, L3936) before spending a request and puts a problem
on the *dialog's* status line, not the shell's; only then does it build a
`TestState` (the shared cancel + done `AtomicBool`s) and hand the work to
`blocking`. `Engine::test()` has existed since M1 and its contract is what makes
this cheap: `Ok(out)` → `Ok((true, test_ok))`, `Err(Cancelled)` propagates, any
other `Err` → `Ok((false, detail))`. So the worker's only `Err` branch is
`Cancelled`, and the failure text the dialog shows is the engine's own.

**The elapsed ticker is a sleeping thread.** Python ran an `ApiTestWorker`
(QThread, L2075) *and* a 500 ms `_test_elapsed_timer` (L3943) writing
`testing_elapsed` into the dialog. iced has neither threads nor timers (§9.4
lesson 8/17), so the worker is `blocking` and the ticker is a thread that sleeps
a second at a time and pushes elapsed seconds over an unbounded channel into
`Task::run(rx, Message::TestElapsed)`. It stops the moment `done` is set, and
when its sender drops the stream ends — so a finished test leaves no thread
behind. `TEST_TIMEOUT_S` is 120 (L2072): Python's poll loop gave up at that many
seconds, and here the engine's `should_continue` does the same, so the cap is
the engine's rather than a loop's.

**The deep AI structure pass is wired, not written.** `tarjoman_core::structure::
ai_structure_pass` and `AiStructure` have been in the core since Phase 1; what
was missing was the app's `start_ai_structure_pass` (L5494). Its five guards are
Python's (L5495) — no pass while one is in flight, no book, an invalid config, a
job already marked `ai`, nothing to analyse — and the sample it shows the model
is `Book::ai_structure_sample` (L5510): the title/author line, the TOC, and
`min(8, total_pages)` pages, capped at `AI_STRUCTURE_MAX_CHARS` (12,000,
tarjoman_core.py L2648). Python ran it after opening a book (L5473/L5492) and
before a batch run (L5900); both call sites are here — `open_book`'s `Opened::
Book` arm and `start_batch`, the latter gated on the form's structure box *and*
`config.structure_ai`.

**Two seams make the pass type-check.** `structure_shape` went `pub` in
`tarjoman-core`'s `context.rs` so the app can read the job's stored `Value` into the
typed `StructureShape` the pass merges *into* — the job stores a `Value`, the
pass takes a shape. And `book::structure_to_value` went `pub(crate)` for the
reverse direction. Neither round-trips every key: the shape carries `toc`,
`headings`, `labels`, `ai_summary`, `glossary` and `names`, and the caller
inserts `ai` itself, because `AiStructure`'s flag is the app's bookkeeping rather
than the shape's. `on_ai_structure_done` (L5527) stores the result against **the
job it came from**, matched by path — Python's anti-template-leak rule, so a
pass that finishes after the user opened another book still lands on the right
job — and writes the job out when that book is not open, exactly as Python did.
No `refresh()`: Python did not call one.

**`location_retry` is now shared, and it is a real retry.** `book.rs` (1,434)
gained `location_retry` (L1523's `_call_with_location_retry`, the *location*
half only) plus `PageAction`, the named `&mut dyn FnMut(&mut Box<dyn Engine>) ->
Result<T, Error>` alias the three call sites hand over. Python's retry was only
interesting because the tunnel existed — it forced a fresh route, so the second
attempt left from somewhere else. With the tunnel gone (D2) the "fresh route"
is the *same* config: `make_engine(_, None)`, a new connection rather than a
different one. It is kept anyway because the **engine** still matters — a
half-open socket, a stale TLS session, a spent retry budget — and the check costs
nothing when it does not apply. `MAX_TUNNEL_RECOVERIES` (3) has no counterpart:
nothing here can tell a dead tunnel from an ordinary failure, so the count is 1.
The single-page worker, the batch run and the AI pass all route through it.

**The batch notices are message boxes.** `dialogs.rs` (543) gained `MessageBox`
(`title` + `body`, `Debug + Clone` because `Message` must be) and `message_panel`
— the `QMessageBox` stand-in with a single OK button — and `overlay`'s precedence
is now **message > settings > cost > batch**, most-recent-report first.
`on_batch_quota` / `on_batch_finished` / `on_batch_failed` (L6022/L6027/L6032)
each raise one *in addition to* whatever they already did, so the quota line
still lands in the output panel and the finished run still arms the status bar's
6s hide; the modal is the centrality Python's had. `view.rs`'s modal guard grew
`app.message.is_some()` to match. `ok_btn` is the one string Python never put in
`STRINGS` (Qt supplied a standard button), so `gen_ui_strings.py`'s `EXTRA` table
— which already carried `reset_yes`/`reset_no` — gained it in fa/en/ar.

**`strings::grouped` is Python's `f"{n:,}"`, and nothing else.** The cost
estimate's token counts are formatted with `:,` (L5866) and deliberately *not*
passed through `num()`, so a fa UI reads `1,234,567` tokens beside Persian page
numbers. `grouped` is generated into `strings.rs` next to `num` and keeps the
digits and the comma ASCII whatever the UI language is; `cost_body` now uses it
for the token counts while the page numbers stay `num`.

Verified on screen in two configurations (`rust/docs/m3-testconn-ltr.png`,
`m3-testconn-rtl.png`): the settings dialog over a dimmed workspace in light and
in dark, with the connection test's result on the dialog's own status line — the
❌ and the Gemini rejection message — and the button back to `تست اتصال`. The
seed is `TARJOMAN_SETTINGS` alongside `TARJOMAN_OPEN` (§9.4 lesson 14); the test's
failure is the *real* one, because the fixture's key is not a live Gemini key.
The suite is now **49 app tests**: six new — three in `main.rs` (the test
button's validation branch, the AI pass marking its job and skipping a marked
book, the quota notice being dismissible) and three in `book.rs` (the 8-page
sample cap, `structure_auto` gating the local analysis, and
`location_retry` running the action once and again only on that error) — plus
one in `tarjoman-core`'s `context.rs` (`structure_shape` reading the six fields and
tolerating junk). Core is **405**.

**Slice 7 — done.** The export UI, and the last of the three save actions. Two
pieces, only one of which needed building: `tarjoman-app` gained `save_menu.rs`
(355), and `main.rs` (3,310) grew `App::save_menu`, two messages and their arms,
and eight free functions. `view.rs` (653) replaced the `btn_save` placeholder
with the menu button. `extract/pdf.rs` (869) gained `page_jpeg_at` and the
`impl PageImage for PdfDoc`, and `book.rs` (1,458) the test that exercises it.

**The reviewed marks were already done.** The slice's second half — `chk_reviewed`,
`Message::Reviewed`, the `rev=` stats counter — landed in slice 2 and is verified
in place (`Book::is_reviewed`/`set_reviewed`, the stats line). Nothing was built
for it here; it is recorded as done so the slice's scope is honest.

**`btn_save` is a custom widget, because iced has no menu button.** Python's is
a `QPushButton` with a three-item `QMenu` (L4710): save the current page as
TXT, the whole book as Markdown, the whole book as self-contained HTML. iced
0.14's `overlay::menu` is the option list the `pick_list` draws with, but there
is no button-with-popup, so `save_menu.rs` builds one — modelled on `iced_widget`'s
own `Tooltip`, delegating the content (the button) through `tree.children[0]`
and raising the menu as an overlay. The menu is `overlay::menu` itself, so its
look follows the theme's extended palette in both colour schemes; its width is
fixed at 280px because the renderer measures no paragraphs and the three labels
are bounded strings in all three UI languages (§9.4 lesson 33).

**Closing is a backdrop, and the capture order is what makes it a toggle.** A
transparent full-window `Overlay` sits *under* the menu (`index() = 0.0`, and a
`Group` updates children in index order): any press inside the window, or
Escape, publishes `SaveMenuToggle` and *captures* the event. Because iced
updates overlays before the widget tree and a captured event never reaches it,
a press on the button itself is taken by the backdrop and the button never sees
it — so its release arm publishes nothing and the menu toggles exactly once
instead of open-then-straight-closed. A press on a menu item fires both the
backdrop's close and the menu's select (toggle, then run), which is the right
net effect. `App::save_menu` is the model-side flag; `QMenu` hiding itself on
activation is `app.save_menu = false` at the top of the select arm.

**Two concrete types, on purpose.** The widget is concrete over `crate::Message`
because it *constructs* the toggle and select messages — a generic `Message`
could not name their variants (the first compile error this slice hit). And it
is concrete over `iced::Renderer` (tiny-skia) because the menu's `.font()` needs
`iced_core::Font: Into<<Renderer as text::Renderer>::Font>`, unprovable for an
arbitrary renderer, and the content `Element` is tied to the default renderer
anyway. `iced` hides the core traits behind its `widget` module, so the workspace
gained an `iced_core = "0.14"` dependency — the same crate version `iced`
resolves to, so every type unifies (§9.4 lesson 33). The menu's style class also
has to live in the widget's `State`, not a local: the overlay the menu returns
borrows it, and a local is dropped before the runtime is done (§9.4 lesson 34).

**The three handlers are Python's, guards first.** `save_current_page`
(L6079), `save_book_markdown` (L6110) and `save_book_html` (L6136) each run
their guard — the page export wants a translated current page (`save_first_page`),
the whole-book exports want at least one stored page (`save_none`) — then the
busy check, and only then the `rfd` dialog. Each handler is *split* so the write
half (`write_page` / `write_markdown` / `write_html`) is testable without `rfd`
blocking on a user (§9.4 lesson 35): the guard and the owned copies out of
`app.book` happen first, the dialog second, the export and its `QMessageBox`
notice third. The HTML handler keeps Python's one asymmetry — its `save_none`
guard carries `save_title` while its busy and error boxes carry `html_title`.
`_source_name` is `Book::label()` (the file's own name) and `_translation_active`
is `handles.is_some() && !is_paused()` — defensive only, since `btn_save` is
disabled during any busy.

**The HTML export needed a core seam.** `export_html` takes a `doc:
&impl PageImage`, and `PageImage` has had a `NoImages` stand-in since Phase 1;
what was missing was a real document. `extract/pdf.rs` gained `page_jpeg_at`
(rendering a page at `RENDER_SCALE = 1.3` to JPEG) and `impl PageImage for
PdfDoc`, so the app's `book.doc` satisfies the trait and the single-file HTML
book carries its page images. `book.rs`'s
`sample_pages_render_to_jpegs_for_the_html_export` is the first test to drive it.

Verified on screen is **deferred** to the live-app pass (§5, the screenshot
negotiation of lesson 32) — the menu's look and the backdrop's close are the
one things a unit test cannot see. The suite is now **54 app tests**: four new,
all in `main.rs` (the toggle with and without a book, the three guards firing
before the dialog, and the three writers writing their files and raising the
right-titled notice) — plus the `book.rs` JPEG test above. Core is unchanged at
**405**.

**Slice 8 — done.** The crash guard, the worker's panic path, and close
semantics — the last M3 slice. `tarjoman-app` gained `crash.rs` (222); `main.rs`
(3,452) grew `catch_slot`, `guarded_view`, `WorkerOutcome` /
`single_worker_done`, the two worker bodies' `catch_unwind`, and the six new
tests' worth of guard wiring; `Cargo.toml` gained `chrono` (workspace, already
resolved for the core's Windows secrets log, so no new crate in the tree).

**One hook replaces Python's four.** Python's guard (`translator_app_v3.py`
L88-164) installed three hooks — `sys.excepthook` for slot errors, a
`threading.excepthook` for worker errors and a Qt message handler — each
appending a timestamped line to `crash.log`, plus `faulthandler` for what a
hook cannot catch. Rust's `std::panic::set_hook` runs *on the thread that
panicked*, so one hook covers slot and worker panics alike, and
`std::thread::current().name()` tells them apart the way Python's two hooks
did. There is no Qt message handler to port: iced emits no Qt-style warnings.
`crash::install(&Paths::default_paths())` is the first statement of `main()`,
so a panic in `boot` or the first frame still leaves a trace.

**The log needs no lock, and no traceback.** Python serialized open-then-write
with `_CRASH_LOG_LOCK`; here the whole `"{stamp} {text}\n"` line is built and
written by a single `write_all` under `O_APPEND`, so two threads cannot
interleave inside it. `PanicHookInfo` carries no traceback, so the source
`file:line` is appended instead — and `PanicHookInfo::location()` returns an
`Option`, so a panic raised without a position writes the shorter form
(§9.4 lesson 37). The payload is downcast to `&str`/`String` because
`panic!("…")`, `unwrap` and slice indexing all panic with one; anything else
reads as `"panic"`.

**The real gap the slice closed: a worker that panics went silent.** PyQt's
`QThread.finished` fired on an exception too, so the busy lock always lifted.
A Rust worker thread that panics never sends its terminal event, so `app.busy`
would stay set and the UI would be stranded locked forever. Both worker bodies
now wrap their work in `catch_unwind` and report anyway: the single-page worker
maps the payload through `single_worker_done` into a `Done(Err(...))` whose
message *is* the panic text, and the batch worker sends a `Failed(...)` with the
same. `crash` has already logged the full location by then, so the panel carries
the readable half. The shell's `update` and view are guarded the same way —
`catch_slot` returns `Task::none()` and `guarded_view` paints empty text — so an
unwinding slot returns to the event loop instead of ending it.

**Close is instant by construction, and that is the whole answer.** Python's
`closeEvent` (L4336-4416) cancelled the workers, waited a bounded 0.6s,
detached the settings dialog, moved still-running workers into
`_DETACHED_WORKERS` with `setParent(None)` and a `deleteLater` on `finished`,
and *then* quit — "close always works and is fast", because a `QThread`
destroyed while running was a `qFatal`. In Rust the window closing ends the
runtime, `run()` returns and `main` returns, so a detached
`std::thread::spawn` thread is killed mid-flight and there is nothing to wait
for or detach. What *does* have to hold is the reporting half: a worker still
running when the receiver is gone sends into a dropped channel without
panicking — `WorkerHandles::send` is `let _ = self.tx.unbounded_send(event)`
and `blocking()` maps a dropped sender to `Message::Noop`. That is the Rust
shape of the detach, and it is what `a_worker_reporting_after_the_receiver_
dropped_is_quiet` pins.

The suite is now **60 app tests**: six new, three in `crash.rs` (the log
appends timestamped lines and creates its folder, the hook logs a caught panic
with its payload and location, and `reason` reads the payload types a Rust
panic actually carries) and three in `main.rs` (the unwinding slot is caught,
the panicking worker still reports its failure, and the late report is quiet).
Core is unchanged at **405**.

**M4 — `tarjoman-cli`. ✅ Done.** The headless batch runner for tests/CI, and
the Phase-1 gate: whole-book translation with no GUI, no windowing and no iced.
New crate `crates/tarjoman-cli` — a **binary**, `[[bin]] name = "tarjoman-cli"`,
depending only on `tarjoman-core` + `serde_json` (dev: `tempfile`). No `clap`, no
`iced`: the option list is a `while let` loop, and the translation loop is a
`for` over `store.missing_pages`.

| File | LOC | Role |
|---|---|---|
| `src/main.rs` | 723 | `main` → `run`, `open_book`, the page loop, `translate_one`, `location_retry`, `write_exports`, `list_directions`, 16 tests |
| `src/args.rs` | 376 | the hand-rolled parser, `Args` / `Usage`, and 6 tests |
| `src/report.rs` | 67 | the plain-stdout progress report |

**Why the loop is reimplemented rather than imported.** `tarjoman-app`'s twin
lives in `crates/tarjoman-app/src/batch.rs`, and that crate is a **binary**
(`[[bin]]` only, no lib target), so nothing in it is importable. Its loop also
reports through an iced channel into a `BatchState` the shell draws. Adding a
lib target to the GUI crate would drag iced into the CLI's build for two
functions — so the loop is written against the same core primitives
(`PdfDoc`, `JobStore`, `make_engine`, `translate_page`) and the two share the
*rules*, not the code. Those rules, all mirrored from `BatchWorker.run`
(L2460) and `_one_page` (L2389):

- **One page at a time, in order** (3.6.18, the owner's rule). The next page
  starts only once the current one is translated, **saved** and reported, so
  the rolling context comes from the page before it — never from the start.
- **Saved before reported.** `store.set` / `set_context_tail` / `save` all run
  before the page is announced, so a run that dies on the next page leaves the
  finished page on disk and a re-run resumes from there.
- **One engine for the whole run** (3.6.18): the fallback model, the retry
  budget and the connection are per-run, and rebuilding per page would throw
  the keep-alive away.
- **The location retry** (L2429): a `gemini_location` failure rebuilds the
  engine once and retries the page. Note the closure is `FnMut`, not `Fn` —
  `translate_one`'s page closure mutates `pdf_page`, so the action parameter
  has to be `impl FnMut`.
- **The QC pass runs only in fast mode** (L2449): maximum mode already reviewed
  inside `translate_page`, and a third request would cost more than it saves.

What it deliberately does *not* do: pause/resume (three control flags with no
user here), a cost estimate, a progress bar, a dialog. Structure analysis runs
only on `--structure` or `config.structure_auto`, and a **stored** analysis is
used as-is rather than re-analysed — re-analysing would spend a request on a
book the GUI already did.

**The exit-code contract.** `0` finished (including "nothing to do"), `1`
a failure, `2` a quota stop. The three are distinct so a CI job can tell "ran
out of quota, rerun later" from "broke"; the quota branch is
`report.quota` + `ExitCode::from(2)`, and every other `Err` from `run` becomes
`eprintln!` + `FAILURE` in `main`.

**Output is plain and language-neutral.** Page numbers and counts on stdout,
never localized prose: the core's i18n table carries engine and error messages
(the `wk_*` status strings live in the GUI's generated `strings.rs`), and a tool
run from CI should not depend on the UI language for its own reports. Errors
keep their localized message, because that is the message the user would have
seen in the GUI. `Report::new` stores the book's name and page count and prints
nothing; `header`/`start`/`chunk`/`page`/`quota`/`done` each print one line.

**The CLI's own `structure_to_value`.** `book::structure_to_value` in the GUI is
`pub(crate)`, and `analyze_structure` returns a `LocalStructure` whose
`to_shape()` gives a `StructureShape` — not the job file's `Value`. Rather than
widen the GUI's visibility for one caller, the CLI has a ~10-line `json!` copy
of it. That is a real duplication, recorded in §9.3; it buys the CLI an
independent build and a job file whose keys match the GUI's either way.

**`file_no_pages` moved into core i18n.** The key existed only in the app's
generated `strings.rs`; `open_book` needs it to report a zero-page document.
It is now a real core message in fa/en/ar — appended to the end of `FA` and
`MESSAGE_KEYS` (the contract is `MESSAGE_KEYS == FA keys *in order*`), inserted
alphabetically in `AR`, and added to `REQUIRED_KEYS`.

**The parser's rules** (all in `args.rs`, all tested): every option also accepts
`--option=value`; **an empty value is not an override** (`--model ""` is a
forgotten value, so `apply_overrides` skips it and the stored config wins);
`--quality` and `--direction` are **validated at parse time**, not at use — a
typo'd mode that silently became `max` would cost a whole book; `--` ends the
options so a book named `-weird.pdf` is reachable; and `--list-directions` is
the one invocation that runs **without** a book, so a script can discover the 12
keys without inventing a file. `apply_overrides` touches only what it names, and
the CLI never writes the config file back — it is run-local only.

**`Args::parse` takes `IntoIterator<Item = String>`, not an `Iterator`.** This is
a deliberate shape: `main` passes `std::env::args().skip(1)` (a `Skip`), the
tests pass a `vec!` or `[&str].map(str::to_string)` (an `array::IntoIter`).
Had the signature been `Iterator`, every test would have needed a
`.collect::<Vec<String>>()` to match, and `main`'s call would have been the
only honest one. It also needed `#[derive(Debug)]` on `Args` and `Usage`,
because `.expect("parse")` on a `Result<Args, Usage>` requires `Usage: Debug`.

**Fixture tests, not argument tests.** The first 14 tests all parse arguments and
resolve ranges — no PDF is ever opened, so `open_book`'s page count and name
fallback, and the `--structure` local-analysis path, were unreachable. Two
tests close that with a hand-written 2-page PDF: `open_book` counts the pages
and takes the file name, and `--structure` produces a non-empty prompt block
that contains `BOOK STRUCTURE CONTEXT` and is cached into the job file for the
next run. The bytes mirror `tarjoman-app`'s `book::sample_book` (which mirrors
`scripts/mkpdf.py::build`) — **the xref is what makes MuPDF read the content
streams**; without it the catalog and page tree still parse, so `page_count()`
is right but every page renders blank and extracts empty text. Copied rather
than added as a dependency, and it is what finally puts `tempfile` to work in
this crate (its dev-dep had been warning `unused_dependency`).

The suite is **16 CLI tests**: 6 in `args.rs`, 8 in `main.rs` over the parser
helpers, and the 2 fixture ones. Core is **405**, the app **60** — all green,
`cargo clippy -p tarjoman-cli --all-targets` clean.

**M5 — Packaging, CI, docs, parity.** In progress; four of five items done.

- ✅ **`tarjoman.iss` adapted to the Rust binary.** It now points at
  `rust\target\release\tarjoman.exe`, `MyAppExeName` is `tarjoman.exe`,
  `MyAppVersion` is `3.7.0` (the workspace version), the output is
  `installer-output\tarjoman-<version>-setup.exe`, and the four
  `vendor\…` `Source:` lines plus the whole Aether/Psiphon `[Code]`
  block are gone. **The AppId is kept** (`{{5B4612D3-…}`) so existing
  installs upgrade in place — recorded in the file's header comment,
  which is the warning this block carried. `OutputDir` is now the
  repo-relative `installer-output` instead of the old build machine's
  `E:\translator-build\…`.
- ✅ **Config-folder decision: document, don't copy.** Nothing migrates
  on its own (§9.3), and the pre-rename folder is the only orphan
  (§9.5), so the migration path is documented rather than scripted:
  copy `…\kaman-ai-translator\` into `…\tarjoman\` once, or set
  `TARJOMAN_CONFIG_DIR` (the older `KAMAN_CONFIG_DIR` is still
  honoured) at the old folder. Written into the README's Install
  section and `docs/Getting-Started.md`.
- ✅ **CI exists:** `.github/workflows/ci.yml` — one job matrixed over
  `ubuntu-latest` and `windows-latest`, each running `cargo fmt
  --all --check`, `cargo clippy --workspace --all-targets`,
  `cargo test --workspace`, `cargo build --release` (working
  directory `rust/`), and uploading the release binary as an artifact.
  The Linux job installs the only system deps the tree needs (libclang
  for mupdf-sys/bindgen, fontconfig/freetype for font-kit; iced needs
  none — tiny-skia is CPU-only and the x11/wayland backends dlopen at
  runtime). The **installer is deliberately not in CI yet**: ISCC is
  not on a GitHub runner by default, and the `.iss` staging
  (`E:\translator-build\dist\…`) is gone, so an Inno job can be added
  once a release is cut (a `Maxim-Lobanov/inno-setup-action`-style
  step is the usual route). The `windows-latest` leg is also the first
  time the `cfg(windows)` code — DPAPI FFI, `secrets::append_line`,
  `chrono` — is compiled anywhere (§9.3); its verdict is pending the
  first push.
- ✅ **Docs swept.** README (tunnel hook and section rewritten around
  system/env proxies and the Settings proxy field, three-platform
  requirements, `cargo` build instructions, the 165 MB figure and the
  four-tabs claim corrected, the license paragraph rewritten for the
  crates), THIRD_PARTY_NOTICES.md (Aether/Psiphon/PattN/PyQt6/PyMuPDF/
  Pillow/google-genai/Pydantic/Python/PyInstaller notices dropped; a
  Rust-crate table added from `cargo metadata`, the MuPDF AGPL-3.0
  full text kept, the Vazirmatn OFL notice added — 1,437 → 729
  lines), CHANGELOG `## Unreleased` (M4/M5 entries; the rename bullet's
  installer-name hold-out retired), CONTRIBUTING.md, SECURITY.md and
  all five `docs/*.md` pages. The six deliberate hold-outs of §9.5
  (Kamand, author/repo slug, CHANGELOG history, repo root) are
  untouched.
- 🔶 **Python-tree retirement: decided, not yet done.** §8's
  recommendation stands — retire it, but keep `tests/*.py` until the
  Qt-free scripts are ported (the Phase-1 row above is still 🔶
  partial). So `translator_app_v3.py` and `tarjoman_core.py` stay for
  now as the executable spec; the retirement is the last M5 item and
  is gated on that port, not on the packaging.

---

## 6. Testing strategy

- **Core:** headless unit tests, 405 today (408 declared — three are
  `cfg(windows)` and have never compiled here). Tests live in-crate
  (`#[cfg(test)] mod tests`) per module, which is why the port has been able to
  check itself against Python continuously. The app's own suite is 60; the CLI's
  is 16.
- **Fixtures:** the Python tests generate PDFs via PyMuPDF (`make_pdf`); the Rust
  side builds `PageDict` fixtures by hand instead, so layout rules are exercised
  without a real PDF. *Real* fixture books exist too since M4: `book::
  sample_book` in the app and the CLI's own copy both **hand-write the PDF
  bytes** (mirroring `scripts/mkpdf.py::build`), with no mupdf write dependency.
  A committed binary fixture is still worth doing for M5.
- **GUI (M3):** framework-dependent and the weakest area — Qt offscreen +
  `pump_until` has no direct iced equivalent. Mitigation: keep the core fully
  headless-testable, and give the GUI smoke tests plus a manual QA checklist.
  This trade-off is inherent to the rebuild, not a gap to close later.
- **CLI (M4):** the strongest area of the three, and the one that proves the
  core end to end. Argument parsing, the range rules, the overrides and the
  page loop are all pure and unit-tested; the two fixture tests drive the real
  MuPDF edge that no unit test can reach. It is also the CI entry point —
  `tarjoman-cli BOOK.pdf` with a pinned `--config-dir` is the whole job.
- **Runner upgrade:** standalone `check()` scripts → `cargo test` + CI.

---

## 7. Risks & mitigations

1. **Arabic/Persian shaping in the GUI framework** — the #1 risk. *Resolved
   twice over:* D1 chose `cosmic-text`/`rustybuzz`, and the M2.5 spike then
   verified it visually on Linux/X11 — shaping, bidi, ZWNJ, lam-alef
   (`rust/docs/iced-spike.png`). Residual: shaping correctness ≠ layout
   correctness. RTL alignment, theming and the Mac/Windows legs are M3/M5.
2. **PDF extraction fidelity** — PyMuPDF's span-level quirks (line rejoin,
   dominant span size, quote/footnote classification). *Mitigated:* the `mupdf`
   crate wraps the same C lib, and the 3.6.13 logic is ported explicitly with
   hand-built fixtures. Residual: no `find_tables()` in `mupdf`, so
   `PdfDoc::table_markdown` returns `[]` (rendering is ported and unit-tested).
3. **Gemini SDK parity** — fallback chain, busy retries, JSON mode, vision,
   loopback no-proxy guard. *Mitigated by M1's design:* hand-rolled REST, tested
   against a mock server.
4. **Concurrency translation** — threads → std threads/channels; QThread signals
   → framework events. *Mitigated:* core stays sync (§2); GUI owns the shell.
5. **DPAPI + config migration** — keys must survive the upgrade. *Mitigated:*
   stored prefixes matched; a Python-written config decrypts here; corrupt files
   are set aside, not lost.
6. **Test-port volume** — ~13.7k LOC of tests, ~5k dropped, ~3k pruned.
   *Partially done:* 402 in-crate tests; the ~30 Qt-free scripts remain.
7. **Scope** — 31k LOC is a multi-week effort. *Mitigated:* phase gates; core
   first; GUI behind the seam.

---

## 8. Open questions — all resolved

D1–D7 are answered in §4. Nothing here blocks M1.

The one thing still worth a decision: **whether to retire the Python tree at
parity** (M5) or keep it as a reference implementation. Recommendation: retire
it, but keep `tests/*.py` around until the Qt-free scripts are all ported, since
they are the executable spec for behaviour the Rust side has to match.

---

## 9. Deviations, and what they mean

Recorded so a future reader can tell a deliberate choice from an accident.

### 9.1 `regex` is not Python's `re`

Two facts, held in `_regexprobe.rs` because neither belongs to one module:

- **`\w` differs.** Python matches `str.isalnum() or c == '_'`; U+200C (ZWNJ) is
  category `Cf`, so Python excludes it and `regex` includes it. A greedy `\w{2,}`
  therefore swallows an existing half-space and re-inserts one. `cleanup`'s word
  class is a positive `[\p{Alphabetic}\p{M}\p{N}\p{Pc}]` set instead.
- **`Regex::split` does not interleave capture groups.** Python's
  `re.split(r"(,)", "a,b")` returns `['a', ',', 'b']`; `regex`'s returns only the
  pieces. The title-digit pass walks matches by hand.

Also: `Regex::replace` substitutes the **first** match only, where `re.sub`
replaces all — that bug surfaced as `**Chapter One**` → `Chapter One**`.

### 9.2 Python's dynamic semantics have no Rust equivalent

- `Direction::system` is the **effective** prompt: Python folds `_QUALITY_COMMON`
  and the target-language block into every `DIRECTIONS` entry at import time, so
  callers must *not* re-append them.
- `msg_fmt(key, args)` is a hand-rolled single-pass `{key}` substituter, because
  Python's `.format(**kwargs)` has no direct analogue.
- `as_text` renders a nested object as compact JSON where Python renders `repr`.
- Any `Err` from `generate` returns the draft: Python caught only
  `TranslationError`, and the Rust `Error` enum has no such split.
- Python's identity semantics aren't modelled (`ai_structure_pass` returning the
  *same* `local` object); `AiStructure` carries a shape plus an `ai` flag.

### 9.3 Known gaps in the port

- No `find_tables()` in `mupdf` → `table_markdown` returns `[]`.
- No italic char flag in mupdf's `TextCharFlags` → italic comes from the font.
- `decode_charrefs` covers ~110 named entities vs Python's 2200+.
- `word_set` uses `to_lowercase()`, not `casefold()` (diverges only on ß /
  ligatures, none of which survive `[a-z0-9']+`).
- No CDATA mode in the EPUB parser — `HTMLParser` switches to raw text inside
  `<script>`/`<style>`, but `_skip` discards that text anyway.
- `tests/test_v3.py` is stale: it asserts
  `response_to_output(plain, "en2fa") == plain`, but current Python isolates the
  Latin run. The Rust test asserts *current* behaviour and says so.
- `tests/test_quality_350.py::test_max_review_is_targeted_and_economical` fails
  **in Python** (L360). Python's own bug; the Rust equivalent passes.
- **Only `x86_64-unknown-linux-gnu` is installed**, so the Windows path is
  unverified: the DPAPI FFI, `secrets::append_line` and the `chrono` dependency
  are all `cfg(windows)` and have never been compiled here. The
  `windows-latest` CI job (§5, M5) is now the place that checks them;
  its first verdict is pending the first push.
- `Engine::generate` has no per-call *direction* argument — the caller passes the
  already-built `system` prompt (§9.2). M2 must not re-append the quality block.
  `PagePipeline::new` is the only place that folds a `structure_block` in.
- **`translate_page_parallel` is not actually parallel.** `Engine::generate`
  takes `&mut self`, so N threads cannot each hold `&mut engine`; the chunks are
  driven through one engine, in order. Python's `ThreadPoolExecutor` shared one
  engine across the pool too, but without a lock, so its requests were at least
  *interleaved* rather than serialized. The output order is identical either way
  and that is the property the tests pin; genuine concurrency needs one engine
  per thread, which is an M3 decision, not a port bug.
- **Quota stickiness is not observable through `translate_page`.** A quota error
  `break`s the retry loop and returns `Err`, aborting the whole page — which is
  what Python's `?` did in the halves loop. `SharedRef::quota_stop` does latch,
  but with nothing else in flight there is nothing left to observe it, so it is
  pinned by a direct `SharedRef` test instead.
- **`PageInput::render_png` is a caller obligation, not a page guarantee.** The
  vision route asks for pixels at `VISION_SCALE` and sends `None` when the page
  will not render. Python had the same shape (a PyMuPDF pixmap could fail), but
  there the failure was visible on the page object.
- **The spike bundles one used font face.** `Vazirmatn-Bold.ttf` sits in
  `crates/tarjoman-app/assets/fonts/` unused; M3 needs it for headings. Whether a
  second family (e.g. a naskh for quotations) is wanted is an open question,
  not a gap yet.
- **iced's default text alignment is left and its default theme is light** —
  the spike shows Persian left-aligned in a light window. M3 must set RTL
  alignment and a theme explicitly; neither is a renderer limitation.

Gaps opened by M3 slice 1 (the shell), recorded rather than hidden:

- **The paper-and-ink palette is only partly ported.** Python's
  `DARK_STYLESHEET`/`LIGHT_STYLESHEET` define a full palette; the shell lifts
  the two colours the bars actually need (the hairline `#37362c`/`#c4b998` and
  the hint grey `#a39e93`/`#57534a`, in `view.rs`) and lets iced's own
  Light/Dark themes carry the rest. Whether the whole palette is worth porting
  stayed open through slice 5, which lifted only the settings dialog's own
  colours (§9.3, slice 5); it is a design question, not a port defect yet.
- **`btn_save` is a plain button.** Python's is a `QPushButton` with a
  three-item `QMenu` (save page / Markdown / HTML). iced's `dropdown` is not a
  button-with-menu, so the menu waits for slice 7 (export UI).
  *(Closed by slice 7: `save_menu.rs` is a custom menu-button widget over
  iced's `overlay::menu`, with a backdrop that closes it.)*
- **The settings button is a no-op** until slice 5 owns the dialog; it exists
  so the header layout is faithful. *(Closed by slice 5.)*
- **The status and progress bars are absent** — they appear with the workers in
  slice 3, and Python hides them while idle anyway. *(Closed by slice 3.)*
- **`Config::direction` is the only persisted language state**, and the shell
  writes it on every combo change. That is Python's behaviour, but it means a
  GUI run mutates the user's `config.json`; see §9.4 lesson 9 for the trap it
  set.

Gaps opened by M3 slice 2 (the main window), recorded rather than hidden:

- **Structure analysis never runs.** Python's `auto_analyze_structure` fires on
  open (`structure_auto`); here `job.structure()` stays `None`, so the
  structure block is empty and the rich context carries only the document
  metadata and the TOC chapter. Deferred to slices 5/6. *(Closed by slices
  4 and 6: the batch form's structure checkbox runs the local analysis, and
  slice 6 wires `start_ai_structure_pass` into `open_book` and `start_batch`.)*
- **No boilerplate set is derived.** `PdfPage::extract_text(&boiler)` takes the
  header/footer set as a parameter; Python derived it per page with
  `detect_repeated_lines`. Slice 2 passes `&[]`, so page text is returned
  uncleaned.
- **Glossary candidates are missing from the context.** Python's `_rich_context`
  passes `structure["glossary_candidates"]`; `BookContext` has no field for
  them, so nothing is offered to the prompt until the structure analysis above
  lands.
- **`translate_page` is called with `PageHooks::default()`.** No progress, no
  partial streaming, no cooperative cancel — those belong to slice 3's worker,
  and the page is translated to completion before the panel updates.
  *(Closed by slice 3.)*
- **The whole-book button is inert.** `Translate whole book` is drawn disabled
  because the batch worker is slice 4; the button exists so the nav row is
  faithful. *(Closed by slice 4.)*

Gaps opened by M3 slice 3 (the worker lifecycle), recorded rather than hidden:

- **The single-page progress bar is a solid accent line, not a moving one.**
  iced 0.14's `ProgressBar` is determinate-only and `SinglePageWorker` emits no
  fraction, so the bar is drawn full for the whole page while `lbl_percent`
  reads `…`; the pair stands in for Qt's indeterminate `setRange(0,0)`. A
  genuinely indeterminate bar would need an animation the widget does not ship.
- **`hide_after` is a sleeping thread, not a timer.** The iced runtime exposes no
  timer, so every status message arms a thread that sleeps and then reports the
  epoch it was armed for. The epoch makes re-arming free — a stale timer is
  ignored — but it parks one thread per armed status for the length of its delay.
  Slice 4's batch worker will need the same trick, or one shared ticker.
- **Cancel is polled, not interrupted.** `should_continue` is checked before each
  request and between chunks, exactly as Python's `check_cancel` was, so a page
  already inside `generate` finishes its request before a cancel lands. Python
  had the same latency; neither tree can abort a socket mid-read.
- **The status bar carries Cancel only.** `btn_pause` and the batch branch of
  `btn_cancel_batch` are slice 4; the frame and its layout are already there.
  *(Closed by slice 4.)*

Gaps opened by M3 slice 4 (the batch dialog + worker), recorded rather than hidden:

- **The AI structure pass is still missing.** `start_batch` runs the *local*
  analysis (`Book::ensure_structure`, cached in the job) when the form's box is
  ticked, but Python's `start_ai_structure_pass` (L5494) — the model-driven
  structure that fills a TOC-less book — is slice 6, so a book with no TOC
  translates without one. *(Closed by slice 6.)*
- **Quota and failure notices land in the output panel.** Python raised a
  `QMessageBox` for the quota stop and the failed page; here both are appended
  to the translation panel as status lines, which keeps them on screen after
  the run ends but loses the modal's centrality. *(Closed by slice 6: the panel
  append stays and a `MessageBox` modal is raised alongside it.)*
- **The quota line arms no auto-hide.** The single-page status hides after 6s;
  the batch quota line stays until the next message replaces it, because the
  epoch timer belongs to the status bar, not to a finished run. *(Still open —
  slice 6's modal is dismissed by hand, which is what Python's OK button did.)*
- **The cost prompt loses the thousands separators.** The estimate body's token
  counts print plain where Python's `:,` split them. *(Closed by slice 6:
  `strings::grouped` is Python's `f"{n:,}"`.)*
- **The modal is an overlay, not a second window.** No WM decoration and no
  `QDialog::exec` blocking; the `Stack` + scrim + shadow stand in, and modality
  is enforced by `opaque` swallowing clicks plus `nav_locked`.

Gaps opened by M3 slice 5 (the settings dialog), recorded rather than hidden:

- **The connection tab is gone with the tunnel.** Python's fourth tab drove the
  Aether subsystem; the ported dialog has three. The key-page button moved onto
  the keys tab, but the *tunnel* half of that button (the secure-connection
  worker, the "open without secure connection" fallback, the per-attempt
  progress line) has no counterpart (§1.3).
- **The connection *test* button is slice 6.** Python's `btn_test`
  (`test_connection`, L3165/L3927 — it becomes a Cancel while a test runs) is
  the settings dialog's remaining button, and the engine's `test()` has existed
  since M1, so this is wiring rather than new machinery. *(Closed by slice 6.)*
- **Get-key skips the browser probe.** Python detected a browser per platform
  and showed a hint when it found none; `get_key` spawns the platform opener
  (`open` / `explorer` / `xdg-open`) and reports either way, so the
  "browser not recognised" branch is unreachable.
- **Live batch settings are deferred.** Python's `BatchWorker.update_settings`
  (L2371) marked the config dirty so the next page rebuilt the engine; here a
  save mid-run reaches the config and says "applied to the rest of the
  translation" (§9.4's lesson 9 is why the wording promises that), but the
  running batch keeps the `BatchParams` it gathered at launch — only the *next*
  run picks a new key up.
- **The advanced "connection" group is empty for non-Gemini engines.** The
  Gemini proxy row is Gemini-only content; the group's frame and header still
  draw, with an empty body, exactly as `_adv_group` did for an empty body.
- **No mono font, and the group chevrons are ‹ / ›.** Vazirmatn is the single
  bundled face, so the collapsible groups use chevrons rather than Qt's
  down/left/right arrows, and the direction mirrors with the layout. The
  paper-and-ink palette gap above is *still* open: slice 5 lifted the settings
  dialog's own colours (hint `#64748b`/`#a39e93`, data `#57534a`/`#b3aea0`,
  arrow, group card) but not the whole stylesheet.
- **The settings dialog's checkbox RTL is internal-order only.** A checkbox's
  box and label are laid out by iced, so only the rows containing them are
  mirrored by hand; a checkbox inside a mirrored row still draws box-first.

Gaps opened by M3 slice 6 (connection test, AI structure pass, message boxes),
recorded rather than hidden:

- **The AI pass starts even when the cost prompt is later cancelled.** Python's
  `start_batch` asked the Anthropic cost question *first* (L5853-5880) and only
  reached `start_ai_structure_pass` (L5899) once the user answered OK, so a
  cancelled prompt never spent the request. Here `ai_task` is built before the
  cost check, because the pass is a `Task` that has to be returned either way —
  so a cancelled cost prompt still leaves the AI request in flight. The window
  is narrow (Anthropic only, and only at a dollar or more) and the request is
  idempotent, so this is a fidelity gap rather than a behaviour change.
- **The batch engine is not rebuilt on a mid-run settings change.** Python's
  `BatchWorker.update_settings` (L2371) marked the config dirty so the next page
  built a fresh engine; here the save reaches `app.config` and the *next run*
  picks it up, but a page that follows a dialog save inside the same run still
  uses the run's original engine. Slice 5 recorded the deferral; slice 6 is what
  made it concrete, because `location_retry` now rebuilds the engine per page —
  it rebuilds from the config the run gathered, not from `app.config`.
- **`location_retry` retries once, not three times.** Python's loop also
  recovered a tunnel that died mid-page, up to `MAX_TUNNEL_RECOVERIES` (3) per
  page, checking five connection-error messages against the tunnel's liveness.
  With the tunnel gone nothing here can tell those apart from an ordinary
  failure, so the count is 1 and the rest of Python's loop is unreachable.
- **The connection test has no progress line of its own.** Python's test
  worker reported per-attempt progress through the tunnel; here the only
  feedback is the dialog's `testing_elapsed` line and the button flipping to
  Cancel. The engine's `on_delta` is not wired to it, so a slow test looks
  identical to a hung one until the elapsed counter moves.
- **`ai_structure_sample` reads the document on the calling thread.** Python
  did `doc.load_page` before starting the worker too, so this matches — but it
  means opening a book that will run the pass blocks the UI for the sample's
  length. The cap (`min(8, total_pages)` pages) is what keeps that bounded.
- **A failed AI pass reports only the status line.** `on_ai_structure_failed`
  (L5540) ignores the worker's message because Python's did; the shell's status
  bar says `structure_ai_failed` and nothing else, so the reason is lost. The
  same is true of the quota/failure message boxes, which carry the body Python
  built but not the engine's detail.

Gaps opened by M3 slice 8 (the crash guard and close semantics), recorded
rather than hidden:

- **There is no bounded close wait, because there is nothing to wait for.**
  Python's `closeEvent` cancelled the workers and waited up to 0.6s for them to
  land before quitting, and moved the survivors into `_DETACHED_WORKERS` with a
  `deleteLater` on `finished` — a `QThread` destroyed while running was a
  `qFatal`, so the detach was load-bearing. Here the window closing ends the
  runtime and `run()` returns, so a detached `std::thread::spawn` worker is
  killed mid-flight and close is instant by construction. The cost is that a
  batch run in flight when the window closes **stops** rather than finishing
  its page; Python could let a near-complete page finish. There is no cheap way
  back without a second runtime or a shared thread pool, and the run's stored
  pages are already on disk, so "Resume" picks it up.
- **No `deleteLater` analogue exists.** A dropped `JoinHandle` never destroys
  its thread, and there is no "destroyed while running" `qFatal` to defend
  against. The only thing that has to hold is that a worker still reporting into
  a dropped channel does not panic — which `WorkerHandles::send` and
  `blocking()` already guarantee, and which one new test pins (§9.4 lesson 38).
- **A panicking worker shows its payload on the panel; Python showed nothing.**
  `on_page_failed` writes the failure text, so a page that panics now reads
  `page blew up` in the output panel and lifts the busy lock. Python's
  `_excepthook` logged the traceback and left the panel silent, so this is a
  deliberate improvement — the panel says what happened rather than freezing.
  The full `file:line` is in `crash.log` either way.
- **`_qt_message_handler` has no counterpart.** It logged Qt's warning /
  critical / fatal lines into `crash.log`; iced emits no Qt-style messages, so
  the hook that would carry them does not exist. A future `iced` diagnostic
  channel would be the place to hang one.
- **The connection test's worker has no `catch_unwind`.** `blocking()` wraps the
  engine call in `Task::perform`, whose receiver maps a dropped sender to
  `Message::Noop` but has no panic slot — so a panicking `Engine::test()` ends
  the runtime rather than reporting, and `app.test.done` stays false. Python had
  the same hole (its `ApiTestWorker` had no excepthook either, and a raise there
  killed the program). Left as-is deliberately: adding a third catch shape for
  one caller is not worth the indirection, and the crash log still records it.

Gaps opened by the Tarjoman rebrand (after M3 slice 8), recorded rather than
hidden:

- **A pre-rename config folder is not picked up.** `APP_NAME` moved from
  `kaman-ai-translator` to `tarjoman`, so the app reads
  `%APPDATA%\tarjoman\config.json` (Windows) or `~/.config/tarjoman/` (Linux)
  where an older build wrote to `…\kaman-ai-translator\`. The *shape* is still
  identical — same prefixes, same profiles, same atomic write — so pointing
  `TARJOMAN_CONFIG_DIR` (or the still-honoured `KAMAN_CONFIG_DIR`) at the old
  folder works; nothing migrates on its own. Whether to copy or symlink the
  folder once is an M5 packaging question, not a code one. **Since §9.5 the
  Python tree uses the same folder**, so a current Python install and a current
  Rust install read each other's config; only a *pre-rename* install is orphaned.
- **A pre-rename Windows key no longer decrypts.** `DPAPI_ENTROPY` is
  `tarjoman|dpapi|v3` where Python's used to be `kaman-ai-translator|dpapi|v3`,
  and DPAPI mixes the entropy into the blob. The base64 path ignores entropy, so
  the Linux leg — the one CI exercises — is unaffected. Re-entering the key on
  Windows fixes it; nothing reads the old entropy. Python's entropy was renamed
  with it (§9.5), so a key saved by a *current* Python build does decrypt here.
- **`KAMAN_CONFIG_DIR` is kept as a fallback**, checked after
  `TARJOMAN_CONFIG_DIR`, so a user who already exports the old variable keeps
  pointing the app at the same folder. Every other env var
  (`TARJOMAN_OPEN`, `TARJOMAN_TRANSLATE`, `TARJOMAN_BATCH`,
  `TARJOMAN_SETTINGS`, `TARJOMAN_DBG`, `TARJOMAN_ASSETS`,
  `TARJOMAN_TEST_MODE`) is renamed with no fallback — they are development
  conveniences, not user data.

Gaps opened by M4 (the CLI), recorded rather than hidden:

- **`structure_to_value` is duplicated, on purpose.** `book::structure_to_value`
  in `tarjoman-app` is `pub(crate)`, and `tarjoman-cli` cannot import it from a
  binary-only crate — so the CLI carries its own ~10-line `json!` copy. The two
  must agree, and nothing in the type system says so. The alternative was a lib
  target on the GUI crate (dragging iced into the CLI's build) or promoting the
  helper into `tarjoman-core`; both were more machinery than the duplication
  costs. If the shape ever grows a key, both copies have to change — the CLI's
  test asserts the *prompt block* is non-empty and contains
  `BOOK STRUCTURE CONTEXT`, not that it carries every key, so a drifted key
  would not fail a test.
- **The CLI's QC path and the GUI's are not the same call.** `translate_one`
  runs `qc::review_translation` directly with a `&mut dyn FnMut` closure over
  the engine; `translate_page`'s internal QC pass runs inside `PagePipeline`.
  Both are guarded by `is_fast`, so the net effect matches, but a change to one
  does not change the other.
- **No pause/resume, no cost estimate, no progress bar.** The GUI's three
  control flags have no user in a terminal, so the run either completes, stops
  on quota, or is killed by Ctrl-C. A `PageHooks::on_partial` (the streaming
  character count) is dropped for the same reason — a terminal has no progress
  row to feed it.
- **`--config-dir` is run-local, and the CLI never writes the config back.**
  Every override lives in the parsed `Args` and is applied to an in-memory
  `Config`; nothing is saved. So a `--model` typo costs one run, not the next
  twenty — but it also means `--direction` does not *stick*, unlike the GUI's
  combo, which writes `config.json` on every change (§9.3, slice 2).
- **The CLI reuses the GUI's job file, keyed the same way.** `JobStore::open`
  is keyed on the document's absolute path in both, so a run here and a run
  there share one file and one structure analysis. That is the intended
  behaviour and it is the reason the CLI's `--structure` checks
  `store.structure()` *first*.

### 9.4 Porting-process lessons

Worth keeping, because they recurred:

1. **Verify a test against Python before trusting it.** Most of the early
   red-then-green cycles were *test* bugs, not port bugs — a `repeat(40)` that
   is 160 chars not 200, a `rolling_context` case where the space lands past the
   `< 80` guard, a job test expecting an overwritten value back. M1 repeated this
   exactly: of the 11 `engines/` failures, **7 were test bugs, not port bugs** —
   a wrong base64 expectation (`"+/8="`, not `"+//="`), a half-open range whose
   char count was off by one, a retry test that had left test mode *on* and then
   asserted a retry, and a Gemini test asserting `generationConfig` was omitted
   when only `temperature` is. The remaining 4 were real, and two of them were in
   the *fixture* rather than the engine: the loopback probe consuming a script
   slot, and the dropped-ephemeral-port race below.
2. **`write_file` does not create parent directories.** `create_directory` needs
   an absolute path.
3. **Multi-edit batches report success even when one edit misses.** Re-grep
   after a batch rather than trusting "Edited successfully". An edit whose old
   and new text differ only subtly can silently no-op — re-read to confirm.
4. **Persian/Arabic counts are `.chars().count()`, never byte `len()`.**
5. **Test isolation:** `Paths::temp()` per test, or a test wipes the owner's real
   key — the 3.6.17 lost-key bug.
6. **The port's own test harness needs the same scrutiny as the port.** Three
   traps cost a full debugging cycle each in `openai_compat.rs`:
   - *Ephemeral-port theft.* `TcpListener::bind("127.0.0.1:0")` then `drop`
     returns a port that a concurrently-running test's fixture can re-grab, so
     "nothing is listening" was sometimes answered by another test's server.
     Use **port 1**.
   - *`Content-Length` ends a "quiet stream".* A fixture that declares a length
     and then pauses makes the reader see EOF at the declared byte, not a stall.
     Omit the header when the reply is meant to be paused, and use `<=` (not
     `<`) for a full-body pause offset.
   - *`TcpListener::set_read_timeout` does not exist* — a stall fixture needs
     non-blocking `accept` plus a sleep, or the worker hangs forever.
7. **`cargo check` without `--all-targets` hides `#[cfg(test)]` errors**, and the
   grep index goes stale on `engines/*.rs` (phantom line numbers, a 4-arg `new`
   that is really 5). Trust `read_file` over both.
8. **Read the fetched crate source before trusting an API from memory.** iced
   0.14 moved `Shaping` off iced's root, replaced the `Application` trait with
   `iced::application(...)` plus a builder, and hides system-font discovery —
   each of those cost a compile cycle or a wrong expectation. `grep` the
   registry sources (`~/.cargo/registry/src/…`) instead of guessing.
9. **A GUI test that saves shares the owner's config with the app.**
   `test_mode()` guards the real `config.json` with `cfg!(test)`, but that is
   evaluated *inside `tarjoman-core`* — and cargo compiles a dependency without
   `cfg(test)`, so `tarjoman-app`'s own tests silently wrote over
   `~/.config/kaman-ai-translator/config.json`. The symptom was a `direction`
   that changed between runs with no code touching it: the test's last
   `apply_direction` had rewritten it. Pin the base with
   `config::set_config_base` in any test that saves.
10. **Process-global UI state races the parallel test runner.** `strings.rs`
    holds the UI language in a `static AtomicUsize`, mirroring Python's
    module global. Two tests that both read it fail *intermittently* — the
    strings test flips fa→en→ar while the other asserts on a label, and the
    two halves of one assertion resolve in different locales. The fix was to
    stop round-tripping through the table at all: the pick list now carries a
    `LangCode` (which *draws* as the localized name via `Display`) instead of
    a label that has to be turned back into a code. Prefer carrying the value
    over re-deriving it from shared state.
11. **iced 0.14 API traps hit by slice 1**, each of which cost a cycle:
    `Shaping`/`LineHeight` live at `iced::widget::text::*`; the entry point is
    `iced::application(boot, update, view)`; there are **no system fonts**
    (bundle + `.default_font`); `button(content)` takes `impl Into<Element>`,
    so the label needs `text(...)` inside; there is no `horizontal_space()` —
    use `iced::widget::space::horizontal()` (and `.width(n)` for a fixed gap);
    `Container::style` takes a **closure** `Fn(&Theme) -> Style`, so use its
    `&Theme` parameter rather than capturing app state; a disabled checkbox is
    `checkbox(..).on_toggle_maybe(None::<fn(bool) -> Message>)`; `tooltip`
    takes **three** arguments; `rule::horizontal(t)` takes a *thickness* and
    gets its colour from `.style(|theme| rule::Style { color, .. })`; and
    `Text` shrink-wraps, so `align_x` only works inside a filled parent.
    Also: a closure returning borrowed `&str`s fails E0106 — name the function;
    and `fn f(rtl: bool) -> Element<'_, _>` needs `Element<'static, _>` when it
    takes no reference.
12. **iced 0.14 API traps hit by slice 2**, each of which cost a cycle:
    `Task<T>` has no `is_none()` — use `task.units()` (0 for `Task::none()`);
    the clipboard is `iced::clipboard::write::<T>(contents)` returning a
    `Task<T>`, there is no `iced::widget::clipboard`; `Handle::from_memory` is
    gone — it is `iced::core::image::Handle::from_bytes(impl Into<Bytes>)`,
    behind iced's `image` feature; `Task::perform` maps a `Result` receiver, so
    the closure must handle `Canceled` (map it to a no-op message).
13. **A hand-built PDF without an xref table is the worst kind of fixture
    bug.** MuPDF tolerates the missing table for the catalog and page tree —
    `page_count()` comes out right — and silently drops the content streams, so
    every page renders blank and extracts empty text. The symptom hid behind
    tests that never looked at page text. Both fixture builders (`scripts/mkpdf.py`
    and `book.rs`'s `sample_book`) now emit a real xref, and
    `sample_pages_extract_real_text` asserts the text, which is what would have
    caught it the first time.
14. **`cargo check` does not produce a binary.** Run `cargo build` before
    launching the app, or you screenshot a stale executable — it happened twice
    here. Likewise a `TARJOMAN_OPEN` env seed is handy for screenshots but cannot
    be tested: process-global env is racy under the parallel runner (§9.4
    lesson 10).
15. **`mupdf::Document` is not `Send`.** The worker that translates a page
    therefore re-opens the document from its path on its own thread rather than
    borrowing one — the Rust shape of Python holding a second `view_doc` handle.
    Related: `Box<E>` and `&mut E` need blanket `Engine` impls, or a
    `Box<dyn Engine>` from `make_engine` will not satisfy `translate_page`.
16. **Screenshotting an iced window on X11 is a loop, not a command.** iced
    ships `WM_CLASS = "", ""`, so the window manager barely manages it and the
    window ends up `IsUnMapped`; set `WM_CLASS` with `xprop`, remap with
    `wmctrl -i -a`, and retry until `xwininfo` reports `IsViewable` before
    capturing. `import -window <id>` and `xwd -id` both fail; `import -window
    root` plus `convert -crop` at *absolute* geometry is the only path that
    worked, and `wmctrl -b add,above` unmaps the window instead of raising it.
    The window can also flip back to `IsUnMapped` between attempts, so check the
    map state on *every* iteration — a loop that captured on a stale frame
    produced a shot of the desktop instead of the app, twice.
17. **iced 0.14 API traps hit by slice 3**, each of which cost a cycle: the
    runtime has **no timer** (`QTimer::singleShot` has no equivalent, so a delay
    is a sleeping thread reporting an epoch); `ProgressBar` is
    **determinate-only** — there is no `indeterminate()` and no spinner widget
    anywhere in `iced_widget` 0.14; `Row`/`Column` default to `Length::Shrink`,
    so a full-width row must say `.width(Length::Fill)`;
    `use iced::widget::{column, row}` imports the helper *functions*, not the
    modules, so `column::with_children(..)` is E0433 — the re-exported structs
    (`iced::widget::Column::with_children`) are what work; and `pick_list` has
    **no disabled state** (`Status` is `Active`/`Hovered`/`Opened`, and
    `on_select` is required at construction), so a locked combo is a muted style
    plus a guard in `update`. `progress_bar::Style` takes `iced::Background`
    and `iced::Border`, both re-exported at the iced crate root.
18. **Derive a control's enabled state from the model, never from what is drawn
    on it.** `nav()` computed `copy_live` from `App::translation` and then passed
    it where `actionable` wants `locked` — an inversion that lit Copy up on a page
    whose panel held only the `click_translate` placeholder, and left it dark on
    a page with a real translation. Two mistakes in one line: the flag was
    already inverted at the call site (a `locked` parameter read as "live"), and
    the condition read rendered text instead of the job, which is what
    `refresh_current_page` (L5590) consults. Neither the type system nor the
    tests caught it — the tests asserted on `App` fields and never on the drawn
    widget — and it surfaced only by pixel-sampling a screenshot for iced's
    disabled tint (`srgb(66,74,146)` against the enabled `srgb(88,101,242)`).
    Where a state has no test, the screenshot is the test.
19. **iced 0.14 API traps hit by slice 4**, each of which cost a cycle:
    `radio(label, ..)` takes `impl Into<String>` while `text_input` takes `&str`
    for **both** its placeholder and its value, so every call site needs
    `.as_str()` twice; `container::default` and `Theme::background_color()` do
    not exist — the card styles are `container::rounded_box(theme)` /
    `bordered_box(theme)` and the window colour is `theme.palette().background`;
    `Scrollable` has no `max_height` (only `height(Length)`) and `Element` has
    no `.padding`, so padding a modal body means padding the `Column` before
    `.into()`; `UnboundedReceiver` wants `try_recv`, not the deprecated
    `try_next`; and a struct holding an `UnboundedSender` derives `Debug`, but
    one holding a sender *plus* atomics and a receiver does not — `BatchHandles`
    needed a hand-rolled `Debug`. Related: `PageHooks::on_requests` is
    `Box<dyn FnMut + Send>`, i.e. `'static`, so its closure cannot borrow the
    shell's handles — `BatchHandles` needed `impl Clone` so the worker thread
    can own its own copy.
20. **A `Stack` overlay is not a modal by itself.** `Stack` defaults to
    `Length::Shrink` and sizes itself to the base layer's *compressed*
    intrinsic box, so a `Fill` overlay covers less than the window unless the
    stack itself says `.width(Fill).height(Fill)` — the first screenshot showed
    the scrim covering only the workspace. `widget::opaque` is a pass-through
    that only captures events: the visible dim is the container's own style
    background, and iced has no `QDialog::exec`, so the overlay *is* the
    modality. And when the window manager's focus follows the mouse, activation
    will not stick and a root capture yields whatever window is on top —
    `import -window <id>` captures the window's own pixels regardless of
    stacking, which is the fallback lesson 16 did not have.
21. **`edit_file` fuzzy-matches.** A multi-edit batch once replaced a region
    with a duplicated `match` block and left an unclosed delimiter, so the file
    compiled nothing afterwards: re-read every edited region, and run
    `cargo fmt` before trusting a hand-written one. (Lesson 3 is the no-op
    variant of the same trap.)
22. **A bare `Column` paints nothing, so a `Scrollable` shows what is behind
    it.** iced's `Column`/`Row` have no background at all, and a `Scrollable`'s
    default style is an opaque `container::Style` — so an unstyled pane inside a
    scrollable paints whatever the scrollable paints under its gaps (the scrim,
    in the settings dialog). Two fixes, both needed: wrap the pane in a
    `container(..).style(..)` with the panel's own background, and clear the
    scrollable's own background. `scrollable::Style` has **no `Default`** — start
    from the free function `scrollable::default(theme, status)` and mutate
    `.container.background = None`.
23. **A centred container with `Fill` height plus `max_height` paints only part
    of its box.** `container(body).height(Length::Fill).max_height(680)` inside a
    centring backdrop left the panel painting a band and showing the scrim
    through the rest, because the centring parent hands a `Fill` child the whole
    window and the cap then clips without repainting. Shrink-to-content (no
    `height`) with a `max_height` is what works, and the tab body's own height is
    then a fixed number chosen so the buttons stay inside the cap.
24. **`set_config_base` is process-global, so a config test races a saving
    test.** Lesson 9's trap in its second form: `Config::load()` reads the
    *current* base, which another parallel test may have repointed while the
    first was mid-assert. The settings tests were flaky until they stopped
    reading the config through `Config::load()` at all and compared against
    `app.config.clone()` — which `apply_saved_config` sets from the saved
    config — and against the dialog's own seeded `cfg`. Prefer the value the
    code under test already holds over re-reading it from shared state; this is
    lesson 10's rule applied to the config rather than to the UI language.
25. **`TextEditor::width` takes `Pixels` but `height` takes `Length`.** The
    asymmetric signature is the one 0.14 trap here: `.width(Length::Fill)` is
    E0308 while `.height(84.0)` is fine, so a fill-width editor is done by the
    wrapping container. Related: two elided input lifetimes in one signature is
    E0106 (`fn f(app: &App, d: &D) -> Element<'_, M>`) — name the output
    lifetime. And a paste action is `text_editor::Action::Edit(text_editor::Edit::
    Paste(Arc<String>))`, **`Arc<String>`**, not `String`; there is no
    `text_editor::action` module.
26. **An iced `TextEditor` with no `on_action` is the disabled state.** Qt's
    `setEnabled(False)` has no iced equivalent for a text editor, so the lock is
    "attach the callback only when the guard allows it" — the same contract
    lesson 17 recorded for `pick_list` (guard in `update` plus a muted style),
    read here from `SettingsDialog::has_job`. A widget that is inert without a
    callback is also a widget that cannot be *drawn* disabled, so the guard must
    live in `update` as well as in the view.
27. **A `pick_list` option must be a type that carries the value.** iced renders
    an option with `ToString` and hands the *option* back on select, so a label
    string has to be turned back into the value the message needs — the
    round-trip lesson 10 warned about. Five newtypes (`ProviderChoice`,
    `ThemeChoice`, `UiLangChoice`, `QualityChoice`, `AnthropicBaseChoice`) each
    `Display` as a localized label and expose `.provider()`/`.theme()`/… so the
    message carries the raw type. A localized `String` cannot be a `const`, so
    `AnthropicBaseChoice::all()` is a function, not an array constant.
28. **`edit_file` injects stray characters as well as under-applying.** Lesson 3
    and lesson 21 are both about an edit that did not happen; this one is an
    edit that happened *wrong*. A multi-line replacement landed with a **literal
    `\n`** — backslash-n as two characters, not a newline — splicing two
    argument lines onto one physical line and breaking the parse. The fix was to
    re-read the region and replace the two characters with a real line break.
    Rule: after any multi-line `edit_file`, read the edited region back before
    moving on, and treat "Edited successfully" as a claim about the *match*, not
    about the result.
29. **A closure passed as `&mut dyn FnMut` needs a named, type-annotated
    binding.** `location_retry` takes `&mut dyn FnMut(&mut Box<dyn Engine>) ->
    Result<T, Error>`; an inline closure at the call site is E0282 (type
    annotations needed) because the compiler cannot infer `T` through the
    coercion. The shape that works, and that all three call sites now use, is
    `let mut action = |e: &mut Box<dyn Engine>| -> Result<_, tarjoman_core::Error> {
    … };` followed by `location_retry(cfg, engine, &mut action)`. Spelling the
    alias out once (`PageAction`) also keeps clippy's `type_complexity` quiet.
30. **`serde_json::Value` has no `as_mut`.** Merging a key into a stored
    structure is `value.as_object_mut()` and then `insert("ai".to_string(), …)`
    — the key is a `String`, not a `&str`, and the result is an `Option<&mut
    Map>` that has to be handled rather than unwrapped. There is no
    `Value::insert` on a non-object, so a structure that is not an object
    silently drops the key.
31. **iced has no timer, so every delay is a thread — and a thread that is
    spawned eagerly is a thread that runs even when its `Task` is never
    polled.** Two consequences met in slice 6. First, the connection test's
    elapsed ticker and the status bar's 6s auto-hide are both sleeping threads
    (§9.4 lesson 17), and the ticker has to watch a shared `done` flag because
    nothing else stops it. Second, `blocking()` spawns its worker the moment it
    is called, *not* when the returned `Task` is first polled — so a test that
    builds a task and never drives it still pays for the thread. That is
    harmless here (spawned threads do not keep the test process alive, which is
    why a background HTTP call cannot hang the suite) but it is the reason a
    `Task` that is built and discarded is not free.
32. **The screenshot is a test too, and on this window manager it is a
    negotiation.** iced ships `WM_CLASS = "", ""` so the WM barely manages the
    window (lesson 16), and three more traps showed up here: `xwd -id <client>`
    fails intermittently with `BadMatch (X_GetImage)` where `xwd -root` plus a
    crop always works; `_NET_FRAME_EXTENTS` is `2, 2, 60, 2`, so the client
    window's absolute origin is *not* where the WM was told to put it and the
    crop has to start at the client, not the frame; and a relaunch inside a
    compound shell command dies immediately, where a standalone `exec` script
    launched by its own `setsid … &` survives. `xdotool` is not installed —
    `python3-Xlib`'s `Xlib.ext.xtest.fake_input` drives the clicks, at *root*
    coordinates, and the scroll wheels are `detail` 4 (up) and 5 (down).
33. **`iced` hides the core traits, so a custom widget needs `iced_core`.**
    `iced::widget` is `iced_widget::*` + `iced_runtime::widget::*` with the
    `core`/`graphics`/`renderer` modules *hidden*, so `Widget`, `widget::Tree`,
    `tree::{State, Tag}`, `Operation`, `layout::{Limits, Node}`, the `Overlay`
    trait, `Clipboard`, `Shell`, `Layout` and `renderer::Style` are all
    unreachable through `iced`. They live in `iced_core` — the same crate
    version `iced` itself depends on (`iced::core` = `iced_runtime::core` =
    `iced_core`), so adding `iced_core = "0.14"` to the workspace unifies every
    type. The trap is that the *paths* differ: `State`/`Tag` are at
    `iced_core::widget::tree`, `Group`/`Overlay`/`Element` at
    `iced_core::overlay`, `Style` at `iced_core::renderer`, and `iced::renderer`
    is a private re-export. A widget that constructs its own `Message` variants
    must also be concrete over the app's `Message`, not generic — a type
    parameter cannot name variants — and concrete over `iced::Renderer`, because
    `overlay::menu`'s `.font()` needs `Font: Into<<Renderer as text::Renderer>::Font>`,
    unprovable generically. And `overlay::menu`'s default width is `0.0` — a
    zero-width menu is invisible, so `.width(...)` is not optional.
34. **An overlay that borrows a local dies with it.** `overlay::menu::Menu::new`
    takes its style class *by reference*, and the `overlay::Element` the menu
    returns borrows that reference — so a `let class = …` inside `Widget::overlay`
    is dropped before the runtime is done with the element (`E0515`). The widget
    tree is the only thing that outlives the call: it is reconciled across
    frames, and the overlay is only ever used within one. Store the class in the
    widget's `State` (which `State::new` requires to be `'static` — a boxed
    `fn` item is) and borrow it from there; the three state fields are disjoint,
    so the shared borrow of the class alongside the mutable ones of the menu and
    hover index is fine.
35. **`rfd` blocks on a user, so split every dialog handler in two.** The file
    pickers (`save_file` / `pick_folder`) wait for the user, which a test cannot
    answer — driving one from a test hangs the suite. Each save handler therefore
    runs its guards and copies what it needs out of `app` first, opens the
    dialog, and delegates the write to a `write_*` helper that takes the owned
    values. The guards and the writers are then unit-testable on their own; only
    the dialog itself is left to the manual pass. The same reasoning as lesson
    14's `TARJOMAN_OPEN` seed: make the interactive half separable from the
    testable half.
36. **`Group` passes every event to all its children, and a capture skips the
    widget.** `overlay::Group::update` has no early exit — each child sees the
    event — and `iced_runtime` updates overlays *before* the widget tree, so an
    overlay that `capture_event()`s prevents the root widget's `update` for that
    event entirely. That is what makes the save menu's backdrop a true toggle:
    the backdrop takes the press on the button and captures it, the button never
    sees the press, its release arm publishes nothing, and the menu opens once
    instead of opening and immediately closing. It is also why the backdrop sits
    at `index() = 0.0` — a `Group` sorts and updates by index, so the backdrop
    gets the event before the menu's own list can select an item.
37. **A panic's metadata is not the shape you remember.** Three traps in one
    slice, each costing a compile or a test cycle. `PanicHookInfo::location()`
    returns `Option<&Location>`, not `&Location` — a panic raised without a
    source position has no `file:line`, and calling `.file()` on the `Option`
    is E0599. `std::thread::current().name()` borrows a temporary, so a
    `let thread = current().name().unwrap_or("main")` in the same statement is
    E0716 — bind the thread first. And `File::write_all` needs `use
    std::io::Write;` in scope: it is a trait method, not an inherent one.
38. **`&dyn Any + Send` does not take a `&Box<dyn Any + Send>`.** Deref
    coercion would have to go `Box<dyn Any + Send>` → `dyn Any + Send`
    *then* unsize to `dyn Any` — two coercions, and rustc chains neither, so the
    call silently downcasts the *box* and reads `"panic"` where the payload was
    a string. The fix is a `&dyn Any` parameter (the `Send` bound is not needed
    to *read* a payload) plus `.as_ref()` at each call site. The test that
    caught it asserted on the payload text rather than on "it did not panic",
    which is the general shape of lesson 1: the assertion has to be on the value
    the user sees.
39. **A rename is a semantic change wherever a name is data.** The Tarjoman
    rebrand was a `sed` sweep over ~35 files, and three of its hits were not
    comments: `APP_NAME` (the config *folder* — a moving target for the user's
    existing data), `DPAPI_ENTROPY` (mixed into the encrypted blob, so a
    Python-written key stops decrypting on Windows) and the `user_agent` string
    (sent to the server on every request). Everything else — crate names,
    `use` paths, env vars, doc comments — was mechanical. The rule: after a
    sweep, grep for the old name and read every hit that is *not* a comment,
    because those are the ones that change behaviour.
40. **`cargo check` / `clippy --all-targets` do not link the test harness.** The
    M4 bin compiled clean while its test target still carried five errors, and
    the first full `cargo test` was the first time they surfaced. The cheap
    pre-flight is `cargo test -p X --no-run` — it builds and links the test
    binary without running a single test — and on this box it is the only way to
    see E0277s that live behind `#[cfg(test)]`. It also caught the hang: when a
    suite appears to stall, `-- --test-threads=1` (**the flag goes *after* the
    `--`**) serialises it, which turns a deadlocked parallel run into a readable
    failure.
41. **A generic over `Iterator` pushes the collection into every caller.**
    `Args::parse<I: Iterator<Item = String>>` is the honest signature for
    `std::env::args().skip(1)`, but it forced every test helper to
    `.collect::<Vec<String>>()` first — three call sites, three conversions, for
    no benefit. `IntoIterator<Item = String>` accepts the `Skip` *and* the
    `vec!`/`[&str].map(str::to_string)` the tests already had, so the conversion
    disappears. Generalise on the *consumption* (`into_iter`), not on the shape
    of the thing being consumed.
42. **`Vec<T>` is not an `Iterator`, and `.iter()` on it yields `&T`.** The
    E0277 that cost the most time in M4 was `Args::parse(values.iter().map(...))`
    where the map produced `String` and the argument wanted an `Iterator` — a
    `Vec<String>` is `IntoIterator`, not `Iterator`. Related: `vec![a, b, c]`
    infers one type for *all* elements, so `vec!["b.pdf".to_string(), "--start",
    "x"]` is `Vec<&str>` and not what was meant; write every element the same
    way. And an inherent method on a local binding shadows a same-named function
    in scope, so `let args = args(&[…])` followed by `args(&[…])` is E0618 —
    name the binding differently.
43. **`edit_file` reports success even when it applied nothing.** A nine-edit
    call on `main.rs` returned *"Edited … successfully"* and had changed zero
    lines; a smaller five-edit call in the same block applied fine, twice. The
    success text carries no information about the edits, so **the rule is to
    re-read or re-grep every edited region every time**, and to keep a single
    call to four or five edits. Two of the nine lost edits were the ones that
    mattered (`Some(&value)`, `impl FnMut`), and both were caught only because
    the compile errors were read rather than assumed away.

### 9.5 The Python tree is rebranded too

The Rust sweep (§9.3) left the Python tree alone on the reasoning that it would
be retired at M5. That reasoning was wrong in one direction and right in
another: the Python app is still what the owner runs day to day, and a project
that advertises itself as Tarjoman while its core module is `kaman_core.py` is
half-renamed. So the Python tree was migrated in the same breath, one file at a
time, re-grepping after each.

**Renamed:**

| Before | After | Notes |
|---|---|---|
| `kaman_core.py` | `tarjoman_core.py` | `git mv`; 38 importers updated (`import kaman_core as core`, `from kaman_core import (…)`, `mock.patch("kaman_core.time.sleep")`, and `tests/test_v3.py` L1298 which *opens the file by name*) |
| `kaman-ai-translator.iss` | `tarjoman.iss` | `git mv`; `MyAppName` → `Tarjoman`, comment header → `tarjoman.iss` |
| `APP_NAME` | `"tarjoman"` | the config folder moves to `%APPDATA%\tarjoman\` — same cost D4 records for Rust |
| `_DPAPI_ENTROPY` | `b"tarjoman\|dpapi\|v3"` | same cost as Rust's `DPAPI_ENTROPY` |
| `KAMAN_TEST_MODE` | `TARJOMAN_TEST_MODE` | 17 test files + both `_test_mode()` helpers |
| `APP_DATA_FOLDER` (tunnel.py) | `"Tarjoman"` | the Aether identity folder moves with it, so the WARP identity re-registers on first run after upgrading |
| `_kaman_align_hooked` / `_kaman_align_filter` | `_tarjoman_*` | `QSpinBox` attribute names, set and read in the same function |
| `Local\KamanAITranslator.SingleInstance.*` | `Local\TarjomanAITranslator.*` | the single-instance mutex name; `test_identity_fallback_single_3510.py` L192 asserts the prefix, so it had to move with the code |
| `setWindowTitle("kaman ai translator v…")` | `"tarjoman ai translator v…"` | and the Win32 `EnumWindows` prefix match at L6287, which is how the second instance finds the first |
| `kaman-del-sidecar` (local_router.py) | `tarjoman-del-sidecar` | a scheduled-task name; `test_local_router_3417.py` L360/431/434 assert it, so code and test moved together |
| `kaman-ai-translator-updater` (updater.py) | `tarjoman-updater` | a `User-Agent` |
| `kaman-ai-translator` (scripts/fetch_aether.py) | `tarjoman` | a `User-Agent` |
| `_TEST_CONFIG_BASE` prefix, 48 test temp-dir prefixes | `tarjoman-*` / `tarjoman_v*` | throwaway paths |
| `kaman.exe` (test_tunnel_340.py fixture) | `tarjoman.exe` | throwaway path |
| Persian `کمن` (this app) | `ترجمان` | two sites: `tunnel.py` L3's docstring and the "already running" message. `کمند`/`کمند` is the *other* app and is untouched |

**Deliberate hold-outs** — a blind `kaman` → `tarjoman` would have corrupted
each of these, so every non-comment hit was read:

- **`Kamand` / `کمند` / `کمند` / `Kemand` / `KAMAND` / `KamanTube`** — a *different*
  app the tunnel code compares against (its own Aether, its own port range
  1819–1831). `test_stale_aether_3610.py`'s `KAMAND` const and
  `test_kamand_aether_never_touched` are about that app, not this one.
- **The author** — `Mohammad Hasan Kaman`, `github.com/Mohammad-Hasan-Kaman/…`,
  `mhkaman.com`, and the repo slug `kaman-ai-translator` in every clone URL.
  Renaming the slug would break every existing link.
- **The published installer's file name** — `kaman-ai-translator-<version>-setup.exe`
  and `MyAppExeName`/`OutputBaseFilename` inside `tarjoman.iss`. Those describe
  the *PyInstaller* build, which is unchanged; the Rust installer is an M5 job.
  `tunnel.py` L1907 therefore matches **both** parent prefixes
  (`("kaman-ai-translator", "tarjoman")`) so a stale-named parent is still
  recognised.
- **`CHANGELOG.md`'s past entries.** Six hits, all history: four `Kamand`
  references, plus `KAMAN_TEST_MODE` in 3.6.17's entry and `kaman-del-sidecar`
  in an older one. Rewriting them would falsify what shipped. Instead an
  **Unreleased** entry at the top records the rename and its three costs.
- **The repo root directory** `/home/me/dev/kaman-ai-translator`. It is the Zed
  project root; renaming it would move the project out from under the editor.
- **`RUST-REBUILD-PLAN.md`'s Python line-number references** (e.g. "`kaman_core.py`
  L2648") — the *name* was updated to `tarjoman_core.py`, the numbers are still
  correct because the file's content did not move.

**Verification, and its ceiling.** `pymupdf`, `PyQt6` and `pytest` are all
absent from this Linux box, so the suite cannot be run whole here. What was run:
`python3 -m compileall` over every `.py` (clean), a stubbed
`import tarjoman_core` / `import tunnel` (confirming `APP_NAME`, `_DPAPI_ENTROPY`
and `APP_DATA_FOLDER`), `tests/test_stale_aether_3610.py`'s 8 tests run through
`unittest` (8/8, including the two that exercise the parent-prefix match), and
`tests/test_tunnel_flags_359.py` (3/3) and `tests/test_model_discovery.py`
(22/22) as plain scripts. `cargo test -p tarjoman-core --lib` stayed at **405**
and `-p tarjoman-app` at **60**. The Qt-dependent scripts (`test_v3.py`,
`test_close_368.py`, …) are compile-checked only — they need a Windows or a
`pip install -r requirements.txt` pass to prove end to end.
