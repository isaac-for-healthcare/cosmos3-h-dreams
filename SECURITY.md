## Security

NVIDIA is dedicated to the security and trust of our software products and services, including all source code repositories managed through our organization.

If you need to report a security issue, please use the appropriate contact points outlined below. **Please do not report security vulnerabilities through GitHub.** If a potential security issue is inadvertently reported via a public issue or pull request, NVIDIA maintainers may limit public discussion and redirect the reporter to the appropriate private disclosure channels.

## Reporting Potential Security Vulnerability in an NVIDIA Product

To report a potential security vulnerability in any NVIDIA product:
- Web: [Security Vulnerability Submission Form](https://www.nvidia.com/object/submit-security-vulnerability.html)
- E-Mail: psirt@nvidia.com
    - We encourage you to use the following PGP key for secure email communication: [NVIDIA public PGP Key for communication](https://www.nvidia.com/en-us/security/pgp-key)
    - Please include the following information:
        - Product/Driver name and version/branch that contains the vulnerability
     - Type of vulnerability (code execution, denial of service, buffer overflow, etc.)
        - Instructions to reproduce the vulnerability
        - Proof-of-concept or exploit code
        - Potential impact of the vulnerability, including how an attacker could exploit the vulnerability

While NVIDIA currently does not have a bug bounty program, we do offer acknowledgement when an externally reported security issue is addressed under our coordinated vulnerability disclosure policy. Please visit our [Product Security Incident Response Team (PSIRT)](https://www.nvidia.com/en-us/security/psirt-policies/) policies page for more information.

## NVIDIA Product Security

For all security-related concerns, please visit NVIDIA's Product Security portal at https://www.nvidia.com/en-us/security

## Security Architecture & Context

Cosmos3-H-Dreams is an **application**: a Python program that generates surgical-scene video from a scene image and a stream of instrument actions.

- **Headset server** (`cosmos3_h_dreams/headset_server.py`): an HTTPS service. It binds to `127.0.0.1` by default and to the LAN only with `--host 0.0.0.0`. It serves the headset and viewer pages, the controller WebSocket (`/ws`), MJPEG video (`/video`), scene selection (`POST /scene`, `GET /scene/frame`), and a health endpoint (`/healthz`). Every route requires an access token (`web_auth.py`).
- **Replay and session CLI** (`cosmos3-h-dreams-run`): reads session YAML, scene PNGs, recorded action `.npy` files, and normalizer archives from the operator's filesystem. It loads checkpoints from local paths or from Hugging Face or GCP.
- **Relay client** (`--headset-relay-url`, `_runtime/hand_client/headset_source.py`): an outbound WebSocket client that receives controller frames from a relay the operator names. It accepts plain `ws://`.
- **Container** (`docker/Dockerfile`): runs as a non-root user.

The primary security responsibility is to keep the simulation session under operator control. Only token holders can send controller input, view the stream, or change the scene. Operator-supplied model and credential material stays local. The repository generates video only and contains no code that drives physical hardware.

**Trust boundaries**
- Headset and viewer browsers to the headset server: untrusted until they present the token over TLS.
- LAN to the headset server: anyone on the segment can reach the port. Protection is TLS plus the token, not network isolation.
- Relay to the session: trusted once the operator configures it, but not authenticated.
- Operator filesystem (checkpoints, scene images, `credentials/`) and Hugging Face or GCP downloads: trusted sources, but the repository does not verify digests.

The WebXR page server in `_runtime/hand_client/webxr_server.py` has no authentication. It is not reachable from the supported entry points: `HeadsetActionSource` never passes a TLS context, and the page server refuses to start without one.

## Threat Model

Ordered by severity and likelihood, including auxiliary paths.

1. **Session takeover through the headset server:** A token holder can claim the single headset slot on `/ws`, send poses that drive the simulated instruments, or switch scenes with `POST /scene`. Switching resets generation history and calibration. Every token holder has the same privileges. The server does not distinguish a headset from a viewer.
2. **Token capture on first login over the LAN:** Operators accept a self-signed certificate warning on the headset, as the README describes. An attacker on the same network who can impersonate the server can read the token from the `?token=` query on the first request, then reuse it. Browser history and intermediary logs keep that query string. The resulting cookie is `HttpOnly`, `Secure`, and `SameSite=Strict`.
3. **Guessing a short operator-chosen token:** `COSMOS3_H_DREAMS_AUTH_TOKEN` accepts 16 characters, and `web_auth.py` does not rate-limit or lock out failed attempts. A short or dictionary-like token can be brute-forced from the LAN. Generated tokens (`secrets.token_urlsafe(32)`) are not affected.
4. **Resource exhaustion by authenticated clients:** `/video` has no subscriber limit, and each subscriber holds a streaming response. Request and WebSocket message sizes are capped at 64 KB, but nothing limits connection count or request rate.
5. **Malicious model, normalizer, or scene inputs:** Scene images are decoded with Pillow (`inputs.py`), so a parser bug could be exploited by a hostile file. Actions and normalizers load with `allow_pickle=False`, YAML uses `safe_load`, and the flashdreams checkpoint loader uses `weights_only=True`. These limit code execution from a tampered checkpoint. Downloaded checkpoints are not digest-checked in this repository, so a substituted file could change model behavior without detection.
6. **Forged controller input through the relay:** `--headset-relay-url` feeds every message from the relay into the controller pipeline. The client does not authenticate the relay, and `ws://` is unencrypted. An on-path attacker or rogue relay can inject controller poses into an active session.

## Critical Security Assumptions

- **TLS:** The headset server uses an operator-supplied certificate and key. It does not verify client certificates or set a minimum TLS version beyond Python's default. Operators must use a certificate the headset browser can trust and must not click through warnings for other hosts.
- **Token handling:** The operator either sets `COSMOS3_H_DREAMS_AUTH_TOKEN` to a high-entropy value or uses the generated one. The generated token is printed to stdout at startup, so stdout must not go to shared logs. The token is never accepted on the command line or in session YAML.
- **Network:** The server assumes a LAN the operator controls, with port 8443 not exposed to the internet. The application adds no rate limiting or IP allow-listing.
- **Authorization:** One operator and one headset per session. All token holders are trusted equally.
- **Controller data:** Pose frames are checked for shape and type. Beyond the token, they are not authenticated, so the headset's browser is assumed to be an honest source.
- **Browser output:** The server sends no CSP, CORS, or frame-ancestor headers. It assumes the operator's own browsers and pages are trusted.
- **Assets:** Checkpoints, normalizers, scene images, and session YAML come from the operator and are trusted. Their digests are not verified. `credentials/` holds a GCP credential file and is excluded from git by its `.gitignore`. Keeping it out of images and logs is the operator's job.
- **Execution environment:** The process runs with the operator's privileges, non-root in the container. GPU drivers, PyTorch, aiohttp, Pillow, and the flashdreams runtime are trusted, and the application does not sandbox them.
- **No physical control:** Output is video only. This repository contains no code that drives hardware.
