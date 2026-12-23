# tts-rs (Rust)

Cockatiel's **default** text-to-speech module. An `inprocess` module that
renders chat messages into speech using a Piper VITS model via
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) — a single native Rust
binary with **no Python, no pip, no torch**. This is the zero-setup path the
majority of users should use.

## How it works

- Connects to the engine as an **in-process** module (same protocol as every
  other Rust module, via [cockatiel-client](https://github.com/vulbyte/cockatiel_client-rs)).
- On **startup** (never on the first message), downloads a self-contained model
  bundle into `voices/` — a `.tar.bz2` of `.onnx` + `tokens.txt` +
  `espeak-ng-data` from the sherpa-onnx `tts-models` release. Default:
  `vits-piper-en_US-libritts_r-medium` (~100 MB, 904 speakers).
- It is **command-scoped**: it only renders `!tts <text>` messages (everything
  else is acked with empty audio). For each such message it attaches the audio
  (`audio/wav`) to its `MessageInProcess` ack; the engine carries the audio
  forward and hands it to the post-process displays (term-chat) **inline**, so
  the clip plays with no module-to-module fetch. If rendering fails, the module
  still acks (empty audio) so the chain completes instead of hanging.
- Re-delivered messages are acked from a cached clip rather than re-rendered.

## Command

```
!tts [-v <id>] [-r|-s <speed>] [-p <pitch>] [-prompt <instruction>] [--<extra> <value>...] <text>
```

- `<text>` is spoken aloud. Values may be quoted (`-prompt "warm narrator"`).
- `-v <id>` (or `-v:<id>`) picks the voice/speaker id **for that message only**,
  overriding both your saved per-user voice and the configured default. Valid
  ids depend on the model (0–903 for the default `libritts_r` bundle).
- `-r <speed>` / `-s <speed>` (inline `-r:1.5` also works) sets the speaking
  rate/speed, clamped to `0.25..=4.0` (default `1.0`).
- `-p <pitch>` sets pitch (finite float, e.g. semitones; clamped `-24..=24`).
- `-prompt <text>` (aliases `-i` / `-instruction`) sets a prompt/instruction for
  LLM-capable TTS models; it is **not** spoken.
- Any other flag with a value (e.g. `-temperature 0.7`, `-top_p 0.9`,
  `-language en`, `-speaker 3`) is captured as a generic extra setting and is
  not spoken. Values are JSON-parsed when valid, otherwise kept as strings.

The engine parses the core flags and passes them to the module; `!help tts-rs`
lists `-v`, `-r`, `-s`, `-p`, and `-prompt`.

## Saving per-user defaults (`!tts set`)

Save your own default voice, rate, pitch, prompt, volume, and extra model
settings with `!tts set` (or the existing `!config` commands — both write the
same `tts` namespace):

```
!tts set -v 128
!tts set -r 1.2
!tts set -p -2
!tts set -prompt "warm narrator"
!tts set -v 128 -r 1.2 -p -2 -prompt "warm narrator" -temperature 0.7
!tts set voice 128 rate 1.2 pitch -2 prompt "warm narrator"
!tts set -v:128 -volume 0.8
!tts set voice reset
!tts set -prompt none
!tts set -temperature null
```

- Keys accept an optional leading `-`, bare key names, or `key:value` inline
  form. Aliases: `-v`/`voice`, `-r`/`-s`/`rate`/`speed`,
  `-p`/`pitch`, `-prompt`/`-i`/`-instruction`/`prompt`/`instruction`,
  and `volume`.
- Values for known keys are validated: voice is a non-negative integer, rate is
  normalized to `0.25..=4.0`, pitch to `-24..=24`, volume to `0.0..=1.0`, and
  prompt must be a string.
- Unknown keys (e.g. `temperature`, `top_p`, `language`) are saved as generic
  extras. Values are JSON-parsed when valid (numbers, booleans, objects,
  arrays), otherwise stored as strings.
- `reset`, `none`, `unset`, or JSON `null` clears the key.
- Bare `!tts set` replies with usage and your saved settings. `!tts set ...`
  always replies in chat and never speaks. Multiple settings can be set in one
  command.

## Per-user config (`UserData.user_config`)

The same settings can be managed with the `user-config` module (`!config`):

```
!config set tts voice 250
!config set tts volume 0.8
!config set tts rate 1.2
!config set tts pitch -2
!config set tts prompt "warm narrator"
!config set tts temperature 0.7
!config reset tts voice
```

The engine stores this under the user's `user_config` and enriches every chat
message with `UserData.user_config`, a `map<string, string>` of module
namespace -> JSON string. TTS reads the `"tts"` namespace (falling back to the
legacy `"tts-rs"` key), parses it as a JSON object, and accepts:

| field | meaning |
| --- | --- |
| `voice` (aliases `v`, `speaker_id`) | non-negative speaker id, as a JSON number or numeric string |
| `volume` | optional number/numeric string in `0.0..=1.0` |
| `rate` (alias `speed`) | positive finite rate/speed, clamped `0.25..=4.0` (number or numeric string) |
| `pitch` | finite pitch, clamped `-24..=24` (number or numeric string) |
| `prompt` (alias `instruction`) | prompt/instruction string (not spoken) |
| any other key | preserved as a generic extra setting (e.g. `temperature`, `language`) |

Precedence is: per-message flag > saved user config > module config default
(for voice, rate/speed, pitch, and prompt; extras merge with per-message keys
winning). A per-message flag on `!tts ...` still overrides the saved default
for that message only; saved defaults only affect messages that omit that
flag. Volume uses the user config value when valid, otherwise the module
`config.volume`. Malformed user config is ignored (falls back to the module
defaults) and never breaks rendering.

Rate/speed maps to sherpa-onnx `GenerationConfig.speed`. Pitch, prompt, and all
extra settings are forwarded through `GenerationConfig.extra` for capable
models (VITS models may ignore prompt/pitch). The prompt is never prepended to
or spoken as the text.

## Config (`config.json` → `module_specific`)

| key | default | meaning |
| --- | --- | --- |
| `model` | `vits-piper-en_US-libritts_r-medium` | model bundle name, a `.tar.bz2` URL, or a local unpacked dir |
| `max_chars` | `1000` | truncate longer messages before rendering |
| `max_audio_bytes` | `5242880` | drop audio larger than this |
| `play_locally` | `false` | also play on this machine |
| `v` | `0` | **default voice/speaker id** — the `-v` flag alias; auto-filled on first start |
| `volume` | `1.0` | output gain (clamped `0.0..=1.0`) unless overridden by per-user config |
| `rate` | `1.0` | default speaking rate/speed (clamped `0.25..=4.0`) |
| `pitch` | `null` | optional default pitch (forwarded via the extra map) |
| `prompt` | `""` | optional default prompt/instruction for LLM-capable models (not spoken) |
| `reconnect_base_secs` / `reconnect_max_secs` | `1` / `30` | engine reconnect backoff |

### Changing the voice

Set `module_specific.v` to the voice/speaker id you want as the default (the
module auto-fills this key on first start; the config editor under the module's
edit screen exposes it). `-v <id>` on a single `!tts` message overrides it for
that message. The `model` field selects the voice/bundle. `v` is the only
default-voice key — there is no separate `speaker_id` setting.

The default voice is the **US English "libritts_r medium"** Piper model
(`vits-piper-en_US-libritts_r-medium`) — a 904-speaker audiobook corpus, so set
`v` to choose a voice (see below). Other ready-made bundles (all
downloadable on first start, no Python needed):

| `model` | voice |
| --- | --- |
| `vits-piper-en_US-libritts_r-medium` | US English, "libritts_r" medium, 904 speakers (default) |
| `vits-piper-en_GB-vctk-medium` | British English, VCTK, 109 speakers |
| `vits-piper-en_US-lessac-medium` | US English, "lessac" medium |
| `vits-piper-en_US-lessac-low` | US English, "lessac" low |
| `vits-piper-en_US-lessac-high` | US English, "lessac" high |
| `vits-piper-en_US-amy-medium` | US English, "amy" medium |
| `vits-piper-en_GB-alan-medium` | British English, "alan" medium |
| `vits-piper-en_GB-jenny_dioco-medium` | British English, "jenny" medium |
| `vits-piper-fr_FR-upmc-medium` | French, "upmc" medium |
| `vits-piper-de_DE-thorsten-medium` | German, "thorsten" medium |
| `vits-piper-es_ES-davefx-medium` | Spanish, "davefx" medium |

To switch voices, set `model` to one of the above (or any `vits-piper-*`
bundle in the
[sherpa-onnx `tts-models` release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models)),
then restart the module (press `x` then `s` on it in the modules window). The
new bundle downloads into `voices/` on the next start. A full `.tar.bz2` URL
or a local unpacked directory also works.

`v` only matters for multi-speaker bundles (check `num_speakers` in
the model card); the single-speaker Piper voices ignore it.

## Dependencies

- [cockatiel-client](https://github.com/vulbyte/cockatiel_client-rs) (pinned by git rev)
- [sherpa-onnx](https://crates.io/crates/sherpa-onnx) (statically links ONNX Runtime)
- Tokio, tokio-tungstenite, prost, serde, tracing, uuid, ureq, bzip2, tar

## Build

```
cargo build --release
```

The manifest ships per-OS/arch `binary` routes, so the supervisor runs the
prebuilt binary directly — no interpreter, no environment setup.

## The optional escape hatch

For model families sherpa-onnx doesn't support (XTTS, F5, MeloTTS, etc.), the
opt-in Python module **`tts-experimental-py`** remains available for users who
want to go deeper. `tts-rs` is the recommended, stable default.