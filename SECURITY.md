# Security and your API key

Tarjoman AI Translator has no account system, no author server, and no
telemetry. It cannot receive your API key, your password, or your
books, because there is nowhere for them to be sent except the AI
provider you configure yourself.

## Where your key lives

- You enter your API key in the app's Settings. It is masked on screen
  and stored encrypted in the app's config folder —
  `%APPDATA%\tarjoman\config.json` on Windows, `~/.config/tarjoman/
  config.json` on Linux and macOS. On Windows the key is encrypted
  with DPAPI, tied to your Windows user account; elsewhere it is
  base64-obfuscated. Settings shows this folder and can open it, so
  you can inspect it yourself.
- The key is sent only to the provider you configured (Gemini,
  Anthropic, or your OpenAI-compatible server), as part of requests
  you start. With a local server such as Ollama or LM Studio, nothing
  leaves your machine.
- If Windows DPAPI itself fails, the app falls back to clearly
  labelled base64 storage and records the failure (without the key)
  in `encrypt_fallback.log` in the config folder; if you ever see
  that log, delete and re-enter the key.
- Your key is never in the source code, a release, or a log. If you
  ever find one in this repository, treat it as a security bug and
  report it privately (below) — and if it is your key, revoke it on
  the provider's site immediately.

## Signing in to Google or Anthropic

- The "Get key" button opens the provider's official key page:
  `aistudio.google.com` (Gemini) or `console.anthropic.com` (Claude).
  Always check the address bar before signing in, as in any browser.
- The app never sees, asks for, or stores your Google or Anthropic
  password. You sign in on the provider's page and paste the created
  key back into Settings yourself.
- The key page opens in your default browser. Create the key there
  and paste it into Settings; the app works exactly the same either
  way.

## Protect yourself

- Treat an API key like a password: never paste it into chats,
  issues, screenshots, or third-party websites. Anyone holding it can
  spend your quota or balance.
- Download the installer only from this repository's releases page
  (`tarjoman-<version>-setup.exe` on Windows). The installer is not
  code-signed, so Windows SmartScreen may warn; only proceed for a
  file you downloaded from the official release.
- Watch quota and cost: whole-book translation uses many requests
  (the exact count varies with the book, direction and quality
  checks), and Claude is a paid API.
  The app stops on quota errors instead of retrying, shows the live
  request count, and asks before a long Claude run estimated at about
  $1 or more — but your provider account is still yours to monitor.
- Provider account checks (phone verification, region availability,
  payment) belong to the provider. This app does not bypass them;
  give the provider your own correct details and follow its terms.

## Reaching the provider

This is a translation app, not a VPN: it never routes your whole
computer or other programs. Every request goes straight from the app
to the provider you configured, over your normal network connection.
The app honours your OS proxy and the standard `HTTP_PROXY` /
`HTTPS_PROXY` / `ALL_PROXY` environment variables, and Settings →
Advanced carries a network-proxy field for the active engine when you
want to name one explicitly. A local server over `http://localhost`
always stays direct, so a system proxy that refuses loopback cannot
break Ollama or LM Studio.

The pre-3.7 Windows builds bundled a secure-connection core (Aether
with Psiphon) for filtered or sanctioned regions; the Rust app drops
it — your own connection, VPN or proxy is the route now.

Remote network paths enforce TLS 1.2 or newer with certificate and
hostname verification (a local server you configure over plain
`http://localhost` stays plain HTTP on your own machine).

## Reporting a problem

If you find a security issue, please do not post keys, passwords, or
personal data in a public issue. Contact the author through
[mhkaman.com](https://mhkaman.com) or the Telegram channel
[@mohaka_programmer](https://t.me/mohaka_programmer) with a description
of the problem, and allow time for a fix before publishing details.
