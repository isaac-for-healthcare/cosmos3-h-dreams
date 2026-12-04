## Security

NVIDIA is dedicated to the security and trust of our software products and services, including all source code repositories managed through our organization.

If you need to report a security issue, please use the appropriate contact points outlined below. **Please do not report security vulnerabilities through GitHub.** If a potential security issue is inadvertently reported via a public issue or pull request, NVIDIA maintainers may limit public discussion and redirect the reporter to the appropriate private disclosure channels.

## Headset server security limitations

The Cosmos3-H-Dreams HTTPS/MJPEG headset server has no client authentication or
endpoint access control. It does not validate client certificates or API keys.
TLS encrypts the connection but does not authorize the connecting client.

The server binds to `127.0.0.1:8443` by default. The README headset quick start
explicitly uses `--host 0.0.0.0`, which listens on all IPv4 interfaces and makes
the service reachable wherever routing and firewall rules permit. The localhost
default reduces network exposure; it does not add authentication. Local processes
and clients given access through a proxy or tunnel can still reach the service.

Every endpoint is unauthenticated, including `/ws`, `/video`, `/scene`,
`/scene/frame`, `/healthz`, `/headset`, `/viewer`, and the browser scripts.
Any client that can reach the server can:

- Submit controller poses and request simulation resets through `/ws`.
- View the live MJPEG stream through `/video` and scene images through `/scene/frame`.
- Change the active simulation scene through `POST /scene`.
- Prevent the legitimate operator from connecting by occupying the single
  WebSocket controller slot.
- Read session status and scene metadata through `/healthz`.

These capabilities can compromise the confidentiality of displayed content,
the integrity of simulation input and output, and operator availability.
The single controller slot does not establish the identity of its occupant.

### Deployment assumptions and residual risk

This limitation is accepted only for simulation deployments under these operating
constraints:

- Use an isolated network with trusted devices and firewall rules that restrict
  inbound access to intended headset and viewer clients. A shared LAN alone is
  not an access-control boundary.
- Do not expose the service to the internet or other untrusted networks. Proxies,
  tunnels, and port forwarding must preserve the intended access restrictions.
- Do not use sensitive or patient data in sessions accessible through this service.
- Do not use this service to control real surgical hardware or support clinical
  decisions.

Network restrictions reduce exposure but do not provide application authentication.
A compromised or unintended client with network access retains the capabilities
listed above. Documenting this limitation does not remediate it. Deployment owners
must record the risk acceptance, owner, rationale, compensating controls, and review
date in their security tracking process, and reassess it if these assumptions change.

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
