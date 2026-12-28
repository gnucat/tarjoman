# Privacy and security

- No account system, no author server, no telemetry. Your book text goes only to the AI provider you configured.
- API keys stay on your PC — DPAPI-encrypted on Windows, base64-obfuscated elsewhere — and are sent only to your configured provider.
- The app never sees or stores your Google or Anthropic password. Sign-in happens on the provider's official page; see [Providers and your API key](Providers-and-Your-API-Key.md).
- Remote network paths enforce TLS 1.2 or newer with certificate and hostname verification. A local server you configure over plain `http://localhost` stays plain HTTP on your own machine.
- Download the installer only from this repository's releases page. It is not code-signed, so Windows SmartScreen may warn.
- Whole-book translation uses many requests; the exact count varies with the book, direction and quality checks. Watch your provider quota and balance; Claude is a paid API. The app stops on quota errors instead of retrying and shows the live request count.
- Only translate books you have the right to translate, and follow your provider's terms of service and region rules.

## Reaching the provider

This is a book-translation app, not a VPN. It does not route your whole computer, your browser, or any other program anywhere: every request goes straight from the app to the provider you configured, over your normal network connection.

If your connection filters or sanctions the provider, the app honours your OS proxy and the standard `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` environment variables, so a system-wide VPN or a local proxy works with no setting here. Settings → Advanced also carries a network-proxy field for the active engine when you want to name one explicitly. A local server over `http://localhost` always stays direct, so a system proxy that refuses loopback cannot break Ollama or LM Studio.

The pre-3.7 Windows builds bundled a secure-connection core (Aether with Psiphon) for exactly this case. The Rust app drops it: your own connection, VPN or proxy is the route now.