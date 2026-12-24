# Security — before you expose this on a network

What to know before you bind an HTTP or D-Bus surface somewhere other than your own
machine.

- **Every route requires a key, including error responses.** Every HTTP route on every
  provider — Anthropic, OpenAI, OpenRouter — is authenticated, and that includes the
  404 fallback for a route that doesn't exist. An unauthenticated caller can't even
  enumerate which routes are live.
- **Servers bind localhost by default.** `127.0.0.1` is the default for every surface;
  binding a public interface is something you do explicitly by choosing a different
  address, not something that happens on its own.
- **Keys are generated fresh per server start.** Nothing is reused across runs, and a
  key is never written into a log line or echoed back in an error body — if you lose
  it, restart the server (or read it back from `--api-keys-out FILE` if you passed
  one) rather than looking for it in output.
- **Malformed or oversized input gets a clean rejection, not a crash.** Request bodies
  and inputs are size- and depth-bounded, so an overly large or maliciously nested
  request is turned away with a 4xx rather than exhausting memory or hanging the
  server.
- **Callers do not share cached prompts.** With `--caller`, the prefix cache is kept
  per caller, so a caller cannot learn by its time to first token, or by the
  `cached_tokens` of its reply, whether another caller sent a prompt with the same
  beginning. A server with a single key has one caller and shares as one. The
  server-wide `/metrics` counters add up every caller's requests: they show how much
  the cache is used overall, never whose prompt it served.
- **What brain talks to on the network:** fetching is opt-in - by default brain
  makes no outbound connections at all and a request for a model it doesn't
  have locally is an error naming what is missing. Passing `--autofetch` to
  `brain serve` allows such a request to trigger an outbound download; the only destination that
  ever reaches is `huggingface.co` - nothing else. Leave the gate off (the
  default) to keep brain serving only models already present on disk, or use
  `brain pull <model>` to fetch explicitly, connection watched.

For the wire-level detail of each surface, see
[`docs/reference/api/http.md`](../../reference/api/http.md) and [`docs/reference/api/dbus.md`](../../reference/api/dbus.md).
