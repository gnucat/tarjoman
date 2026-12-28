# Contributing to Tarjoman AI Translator

Thanks for investing your time in this project — contributions of any size are welcome and credited.

The interface speaks Persian, English and Arabic with correct right-to-left and left-to-right layout in each. Documentation and communication happen in English; much of the existing code is commented in Persian.

## Ways to help

- Report bugs and rough edges, especially PDF/EPUB layouts that break extraction
- Improve interface wording in Persian, English or Arabic
- Extend the offline test suite
- Improve documentation (see `docs/`)

Never paste an API key, password, or a screenshot showing them into an issue or pull request.

## Development setup

The app lives in the Cargo workspace under `rust/` (Rust 1.100 or newer, edition 2021). On Linux you also need the fontconfig/freetype headers and libclang for the bundled MuPDF build:

```bash
# Debian/Ubuntu
sudo apt install libclang-dev libfontconfig1-dev libfreetype-dev
```

```bash
git clone https://github.com/Mohammad-Hasan-Kaman/kaman-ai-translator.git
cd kaman-ai-translator/rust
cargo run -p tarjoman-app                   # the GUI
cargo run -p tarjoman-cli -- book.pdf --list-directions
```

No API key is needed to develop or test — the suite runs on fake engines and temporary profiles, and must never read or write a real user profile.

## Architecture at a glance

| Crate | Rule |
|---|---|
| `tarjoman-core` | The headless core: config, secrets (DPAPI on Windows, base64 elsewhere), prompts, chunking, structure analysis, engines, job store, exporters. No UI imports; fully testable headlessly |
| `tarjoman-app` | The iced GUI (the `tarjoman` binary): window, RTL layout, workers, batch, settings, export. Long work runs on worker threads and reaches the UI through messages — never block the GUI thread |
| `tarjoman-cli` | The headless whole-book runner (the `tarjoman-cli` binary): the same core, no GUI |
| `tests/` + `*.py` | The Python implementation (`translator_app_v3.py`, `tarjoman_core.py`) and its offline suite — the executable spec the Rust port is checked against; kept until the Qt-free test scripts are ported (plan §5, M5) |

`RUST-REBUILD-PLAN.md` is the source of truth for what is ported, what was dropped (the Aether/Psiphon tunnel subsystem), and why.

## Before you open a pull request

1. Run the relevant tests and keep them green (`cargo test --workspace`).
2. Add tests for whatever you change.
3. Keep `cargo fmt --all --check` and `cargo clippy --workspace --all-targets` clean (the accepted core lints aside — see the plan §9.4).
4. Update the docs in the same PR if you change behavior (`README.md`, `docs/`).
5. Keep the Windows installer build working (Inno Setup, see `tarjoman.iss`).

## Conventions

- English in identifiers, commit messages and docs. Existing code comments are largely Persian; match the file you are editing.
- No UI imports in `tarjoman-core`.
- Errors shown to the user are plain and actionable in the interface language, never raw server text and never containing secrets.
- API keys stay on the user's PC — DPAPI-encrypted on Windows, base64-obfuscated elsewhere — and are sent only to the provider the user configured. See `SECURITY.md`.

## License

Tarjoman AI Translator is free software under the GNU General Public License v3.0 (GPL-3.0). Releases up to v3.3.0 remain available under the MIT License they were published with. Bundled third-party components keep their own licenses; see `THIRD_PARTY_NOTICES.md`.