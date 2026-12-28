# Providers and your API key

This app has no account system and no server of its own. You bring your own API key from Gemini, Anthropic, or your own OpenAI-compatible server, and your book text goes from your computer to that provider — nowhere else.

- Your key is masked on screen and stored encrypted in the app's config folder — `%APPDATA%\tarjoman\` on Windows, `~/.config/tarjoman/` on Linux and macOS. On Windows the key is encrypted with DPAPI, tied to your Windows user account; elsewhere it is base64-obfuscated. It is never in the source code, never in a release, and never sent to the author. The app contains no telemetry. (If Windows DPAPI itself fails, the app falls back to base64 storage and logs the failure in `encrypt_fallback.log` in that folder; delete and re-enter the key if you ever see that log.)
- The key is sent only to the provider you configured, as part of the translation requests you start. With a local server, requests never leave your machine.
- The "Get key" button opens the provider's official key page (Google AI Studio for Gemini, the Anthropic console for Claude). Check the address bar before signing in. The app never sees or stores your Google or Anthropic password; you sign in on the provider's page and paste the created key back into Settings yourself.
- The key page opens in your default browser. Create the key there and paste it into Settings; the app works exactly the same either way.
- Treat your key like a password. Never paste it into a chat, an issue, a screenshot, or a website other than the provider's own key page. If you think a key leaked, delete it on the provider's site and create a new one.
- Account checks (phone verification, region availability, payment) are between you and the provider. The app cannot bypass them; give the provider your own correct details and follow its terms.

See [SECURITY.md](../SECURITY.md) for the full security notes.
