![Tarjoman AI Translator](assets/translator-banner.jpg)

<h2 align="center">Telegram channel: <a href="https://t.me/mohaka_programmer">@mohaka_programmer</a></h2>

<p align="center"><strong>Persian tutorial on Telegram:</strong> <a href="https://t.me/mohaka_programmer/358">channel post</a></p>

# Tarjoman AI Translator

**Translate a whole PDF or EPUB book — one page or the entire book — between Persian, English, Arabic and French, using the AI provider you choose.**

Works with Gemini, Anthropic Claude, or any OpenAI-compatible server.
The interface is available in Persian, English and Arabic.

**Lightweight by design.** One native executable per platform — no
Python runtime, no bundled browser engine — with the same feature set
on Windows, macOS and Linux.

Tarjoman AI Translator is a desktop app for long documents. A chat
window loses context, drifts in terminology from chapter to chapter, and
loses everything when it crashes. This app is built around those failure
modes: it extracts the book's structure, translates section by section
with a book-wide glossary, checks its own output, and saves every
finished page immediately so you can pause, resume, or recover after a
quota stop without losing work.

- Website: [mhkaman.com](https://mhkaman.com)
- Download: the installers attached to the
  [latest release](../../releases/latest) — one per platform; the
  release asset is the only file you need.

> **Please read before you start:** this app has no account system and
> no server of its own. You bring your own API key from Gemini,
> Anthropic, or your own OpenAI-compatible server, and your book text
> goes from your computer to that provider — nowhere else. Your key is
> stored encrypted on your own PC (see
> [Your API key and your sign-in](#your-api-key-and-your-sign-in)).
> Translation quality depends on the provider and model you choose, so
> review important translations before relying on them.

## What it does

### Whole-book translation

- Translate a single page, a page range, or the whole book.
- Every finished page is saved at once. Pause, resume, or cancel at any
  time; cancelling takes effect immediately and saved pages are kept.
- If saved pages already exist, choose whether to continue from the
  first unfinished page or re-translate from scratch.
- Whole-book translation finishes each page completely — translated,
  saved and shown — before the next page starts, for every provider.
  Sections within a page may translate in parallel (up to 3 requests
  at once); a deliberate delay between requests switches that back to
  one-by-one behaviour. A request that fails transiently is retried,
  and a section the provider times out on is split and continued —
  finished pages are kept either way.
- Scanned or corrupted PDF pages fall back to image reading (the
  chosen model must be able to read images). For EPUB books the
  rendered text is used, with the book's native XHTML text as a
  fallback when the rendered extraction is poor. Truly blank pages
  are never sent, so they never cost a request.

### Quality pipeline

- **Maximum-quality mode (default):** a draft pass, then deterministic
  checks; only sections those checks flag get a targeted review pass
  with the same model, so a clean section costs no second request.
  **Fast mode** usually uses one request per section, but some
  directions (Arabic/French targets and a few measured-weak ones) add
  a targeted agreement/pronoun repair request. Request counts
  therefore vary by book and direction; maximum-quality mode is not
  simply twice fast mode.
- With structure analysis on: a book-wide glossary and name
  consistency and a per-book structure template (headings and
  recurring labels). Omission/addition checks,
  and footnote-marker and negation preservation in every direction.
- Clean final text: no raw Markdown markers, footnotes separated,
  sorted and placed at the end of the page, headings kept at the
  section start, two-column reading order preserved, digits unified,
  and Latin fragments kept in the right order inside Persian or Arabic
  text.
- Twelve translation directions between Persian, English, Arabic and
  French, with per-target-language agreement and pronoun checks.

### Providers

- **Google Gemini**, **Anthropic Claude**, or **any
  OpenAI-compatible server** — including a local one such as Ollama or
  LM Studio, which keeps translation fully on your own machine.
- Each engine keeps its own base URL, API key and model. Switching
  engines never mixes one engine's values into another.
- A built-in **Test connection** normally sends one request (a busy
  Gemini model may be retried on the fallback chain below, and a
  blank OpenAI-compatible model field first asks the server for its
  model list), shows a live
  elapsed counter, can be cancelled, and reports plainly which model
  actually answered. Server errors are shown as short, clear messages
  in your interface language — never as raw server text.
- If the provider reports a quota error, translation stops immediately
  instead of retrying and burning more quota, and the real request
  count for the page is shown live. If Gemini times out on a large
  section, the app splits the section and continues; finished pages
  are kept.
- Claude is a paid API: before a long Anthropic translation the app
  shows a rough cost estimate and asks for confirmation when it
  reaches about $1 or more.

### Interface and export

- Interface in Persian, English and Arabic, with correct right-to-left
  and left-to-right layout in each. Themes: System / Dark / Light.
- Settings in three tabs; resetting settings to defaults keeps your
  keys.
- Export a page as TXT, the translated pages as Markdown, or a
  complete HTML book of the translated pages with page images (open
  it in a browser and print to PDF).
- A per-page "Reviewed" mark, so you can track your own quality check.

## Your API key and your sign-in

This section exists so you never have to wonder where your key or your
Google/Anthropic sign-in goes.

- **Your key stays on your computer.** You paste it into the app's
  Settings, where it is masked on screen and stored encrypted in
  the app's config folder — `%APPDATA%\tarjoman\` on Windows,
  `~/.config/tarjoman/` on Linux and macOS. On Windows the key is
  encrypted with DPAPI, tied to your Windows user account; elsewhere
  it is base64-obfuscated (no OS keychain dependency). Settings
  shows that exact folder and can open it for you. The key is never
  in the source code, never in a release, and never sent to the
  author — there is no author server to send it to, and the app
  contains no telemetry. (If Windows DPAPI itself fails, the app
  falls back to base64 storage and logs the failure in
  `encrypt_fallback.log` in that folder; delete and re-enter the key
  if you ever see that log.)
- **The key is sent only to the provider you configured**, as part of
  the translation requests you start. If you use a local server
  (Ollama / LM Studio), requests — and the placeholder key those
  servers expect — never leave your machine.
- **Treat your key like a password.** Never paste it into a chat, an
  issue, a screenshot, or a website other than the provider's own key
  page. Anyone who has your key can spend your quota. If you think a
  key leaked, delete it on the provider's site and create a new one.
- **Getting a key:** the "Get key" button in Settings opens the
  provider's official key page — Google AI Studio
  (`aistudio.google.com`) for Gemini, the Anthropic console
  (`console.anthropic.com`) for Claude, or the address you saved for a
  custom server. Check the address bar before signing in, exactly as
  you would in your normal browser. The app never sees or stores your
  Google or Anthropic password; you sign in on the provider's page,
  and the app only receives the key you paste back into Settings.
- **Account checks are the provider's, not the app's.** Phone
  verification, region availability, and payment are between you and
  the provider. The app cannot bypass them, and no honest tool can
  promise otherwise. Always give the provider your own correct
  details.

## Reaching your provider from a filtered or sanctioned region

This is a book-translation app, not a VPN. It does not route your
whole computer, your browser, or any other program anywhere: every
request goes straight from the app to the provider you configured,
over your normal network connection.

If your connection filters or sanctions the provider, you have two
honest options — both live outside the app, which is the point:

- **Use your system VPN or proxy.** The app honours your OS proxy
  and the standard `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY`
  environment variables, so a system-wide VPN or a local proxy works
  with no setting here.
- **Or point the app at a proxy.** Settings → Advanced has a
  network-proxy field; when it is filled in, the active engine's
  requests go through the proxy you name (e.g. `http://127.0.0.1:7890`).
  A local server over `http://localhost` always stays direct, so a
  system proxy that refuses loopback cannot break Ollama or LM
  Studio.

Remote requests enforce TLS 1.2 or newer with certificate and
hostname verification. A local server you point the app at over
plain `http://localhost` stays plain HTTP on your own machine, as
those servers expect.

The pre-3.7 Windows builds bundled a secure-connection core (Aether
with Psiphon) for exactly this case. The Rust app drops it: your own
connection, VPN or proxy is the route now.

## System requirements

- **Operating system:** 64-bit Windows 10 or 11, macOS, or Linux
  (X11 or Wayland)
- **Processor:** dual-core, Intel Core i3 (4th generation) or equivalent
- **Memory:** 2 GB RAM minimum, 4 GB recommended
- **Disk space:** the app is a single native executable with no
  bundled runtime; a few hundred MB of free disk is comfortable
- **Internet:** required for requests to your AI provider

Translation runs on your provider's servers, not on your computer, so
the app itself is light and runs comfortably on modest hardware. (With
a local server such as Ollama or LM Studio, the requirements depend on
that server and its model.) The interface is available in Persian,
English and Arabic.

## Install

1. Download the installer for your platform from the
   [latest release](../../releases/latest). Do not download
   executables claiming to be this app from anywhere else.
2. Run it. Nothing else is required — no Python, no runtime.
   Installing over a previous version keeps your settings, keys and
   saved translations.
3. Windows SmartScreen may warn about an unrecognized app because the
   installer is not code-signed. Only continue if you downloaded it
   from this repository's releases page.

**Upgrading from the pre-rename app** (config folder
`…\kaman-ai-translator\` on Windows, `~/.config/kaman-ai-translator/`
elsewhere): the app now reads `…\tarjoman\` (Windows) /
`~/.config/tarjoman/` (Linux/macOS), and nothing migrates on its own.
Either copy the old folder's contents into the new one, or point the
app at the old folder with the `TARJOMAN_CONFIG_DIR` environment
variable (the older `KAMAN_CONFIG_DIR` is still honoured).

## Quick start

1. **Settings** → choose the engine (Gemini, Anthropic Claude, or
   OpenAI-compatible), paste your API key, optionally set a model
   name, then press **Test connection**.
2. **Open book (PDF / EPUB)** and pick your book.
3. Translate a single page, or the whole book: choose the page range,
   keep structure analysis on, and pick maximum-quality or fast mode.
4. Read each finished page, tick **Reviewed** when you approve it, and
   export as TXT, Markdown, or HTML.

### Local servers (Ollama / LM Studio)

Start your local server first, then in Settings choose the
OpenAI-compatible engine with base URL `http://localhost:11434/v1`
(Ollama) or `http://localhost:1234/v1` (LM Studio). The API key field
can hold any non-empty placeholder for these two servers, because by
default they do not check it locally; servers that enforce their own
key need the real key they issued. Leave the model blank and the app
asks the server for its model list: it picks the first explicitly
chat-capable model when the server reports capabilities, otherwise
the first advertised model. Or enter an exact model id. Scanned-page
image reading needs a vision-capable model; a text-only local model
cannot read scanned pages.
For Ollama, raise the context window (for example
`OLLAMA_CONTEXT_LENGTH=16384`) so long book sections are not silently
truncated.

## Honest limits

- Output quality, speed and cost depend on the provider, model, plan
  and current load you connect to. A busy, rate-limited or small model
  can produce weaker or incomplete output. Gemini only: if the chosen
  Gemini model is busy, the app may continue on a fallback Gemini
  model — that option is **on by default** in Settings (turn it off
  to use only the model you picked) and is always reported to you,
  including in the connection test. Always review important
  translations.
- Whole-book translation of a long book uses many requests. Watch your
  provider quota and balance; the exact count varies with the book,
  the direction and how many sections the quality checks flag (the
  live per-page request count is shown while translating).
- Only translate books you have the right to translate, and follow
  your provider's terms of service and region rules.
- The interface languages are Persian, English and Arabic;
  translation directions cover Persian, English, Arabic and French.

## Troubleshooting

- **Mouse cursor looks wrong** (for example a text cursor where an
  arrow should be): close the app completely and open it again. If it
  keeps happening, report it in an issue with your Windows version and
  what you clicked just before it changed — do not include your API
  key or screenshots showing it.
- **"Model is busy" message:** the provider is overloaded. Wait a
  little and try again, or pick another model in Settings.
- **Quota error:** translation stops on purpose to protect your quota.
  Check your provider account, then resume — finished pages are kept.

## Running on each OS (Rust)

Tarjoman is the Rust port of the original Kaman app: one native
executable per platform, no Python runtime, no bundled browser
engine. Every OS runs the same code — the only platform differences
are where the config lives, how the API key is encrypted, and how you
install. Building from source needs Rust 1.100 or newer (edition
2021); `cargo test --workspace` runs the full suite (core, app and
CLI).

### Windows

- **Prebuilt:** download `tarjoman-<version>-setup.exe` from the
  [releases page](../../releases/latest) and run it. SmartScreen may
  warn — the installer is not code-signed.
- **Config:** `%APPDATA%\tarjoman\`. The API key is encrypted with
  Windows DPAPI, tied to your user account.
- **From source** (Rust with the MSVC toolchain):

  ```bash
  cd rust
  cargo run -p tarjoman-app
  ```

  The installer is rebuilt with Inno Setup after a release build:
  `cargo build --release`, then `iscc tarjoman.iss` from the repo
  root.

### macOS

- **Build and run from source.** The Xcode Command Line Tools are
  needed — the bundled MuPDF C library is compiled at build time:

  ```bash
  xcode-select --install   # once, if not already present
  cd rust
  cargo run -p tarjoman-app
  ```

- **Config:** `~/.config/tarjoman/`. Keys are base64-obfuscated (no
  OS keychain dependency).
- Honest note: the Linux and Windows legs are the ones run and tested
  here; macOS is a supported target of the chosen stack (iced with
  the tiny-skia renderer covers all three platforms) but is
  unverified on the author's hardware — report rough edges as issues.

### Linux

- **Build deps** (only for building from source; the prebuilt binary
  needs none of them):

  ```bash
  # Debian/Ubuntu
  sudo apt install libclang-dev libfontconfig1-dev libfreetype-dev
  ```

- **Run:**

  ```bash
  cd rust
  cargo run -p tarjoman-app
  ```

  Runs on X11 or Wayland. The UI font (Vazirmatn) is bundled, so no
  system font install is needed for the Persian/Arabic interface.

- **Config:** `~/.config/tarjoman/`.

### Headless — any OS

`tarjoman-cli` runs a whole book with no GUI, and is scriptable:

```bash
cd rust
cargo run -p tarjoman-cli -- book.pdf --direction en2fa --structure
```

Exit codes: `0` finished (including "nothing to do"), `1` failure,
`2` quota stop. `--help` lists every option. Finished pages are
resumable, so an interrupted run continues where it stopped.

## The port: Kaman → Tarjoman (Rust)

The original Kaman AI Translator was a Windows-only Python/PyQt6 app
packaged with PyInstaller, carrying a bundled Aether/Psiphon tunnel,
an updater and a local 9Router service. Tarjoman is its Rust port:
the same translation engine, re-built on iced 0.14 with a software
renderer, so one codebase runs on Windows, macOS and Linux as a
single small executable. What changed in the port:

- **The tunnel, the updater and 9Router are gone.** Your system VPN,
  proxy or environment variables are the route to a filtered
  provider now, and local servers are reached directly.
- **Settings has three tabs, not four** — the connection tab only
  configured the tunnel.
- **The config folder moved** (`…\kaman-ai-translator\` →
  `…\tarjoman\`); see Install above for the migration.
- **A headless CLI joined the app** (`tarjoman-cli`), so a whole book
  can run without the GUI or be scripted.
- **481 tests guard the port** (405 core, 60 app, 16 CLI). The Python
  implementation (`translator_app_v3.py` + `tarjoman_core.py`, via
  `pip install -r requirements.txt && python translator_app_v3.py`)
  stays in the repo as the executable spec until the last Qt-free
  test scripts are ported.

`RUST-REBUILD-PLAN.md` records every decision and deviation.

### Tuned for local LLMs

The port keeps Kaman's local-server support and sharpens it:

- **Ollama-first default.** The OpenAI-compatible engine ships
  pointed at `http://localhost:11434/v1` (Ollama); LM Studio is
  `http://localhost:1234/v1`. See
  [Local servers](#local-servers-ollama--lm-studio) above for keys,
  model discovery and the context-window tip.
- **Loopback is always direct.** A `localhost` base URL bypasses the
  system proxy entirely — preceded by a bare TCP probe, so a dead
  port is recognised fast. A system VPN or proxy can never break a
  local model.
- **Blank model = discovery.** Leave the model field empty and the
  app asks the server for its catalog, then picks the first
  chat-capable model.
- **Streaming.** Partial output appears in the panel while the model
  writes, so a slow local model never looks stuck.
- **No cost questions, no quota burn.** The Anthropic cost estimate
  and the quota stop only trigger for the paid APIs; with a local
  model the run just goes. A deliberate delay between requests (the
  batch dialog, 0–30 s) switches a page back to one-by-one behaviour
  — useful when one GPU should serve one request at a time.
- **Scanned pages need a vision model** — a text-only local model
  cannot read them, and the app says so instead of failing silently.

## License

Tarjoman AI Translator is free software under the
[GNU General Public License v3.0](LICENSE) (GPL-3.0).
Copyright (C) 2026 Mohammad Hasan Kaman.

Releases up to v3.3.0 were published under the MIT License and remain
available under those terms; this and later releases are GPL-3.0.

Bundled third-party components keep their own licenses: the Rust
crates the app links against (iced and its rendering stack, MuPDF
via the `mupdf` crate, reqwest, and the rest — MuPDF itself is
AGPL-3.0; the crates are MIT/Apache-2.0 unless noted), plus the
bundled Vazirmatn font (SIL OFL). Full notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and ship in the
installer.
