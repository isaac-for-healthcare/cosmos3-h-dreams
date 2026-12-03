# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared-secret authentication for the headset HTTPS server.

Browsers cannot attach an ``Authorization`` header to ``<img>``, ``<script>``, or
WebSocket requests, so the token is exchanged once for a same-origin cookie. Open
``/headset?token=...`` or ``/viewer?token=...``: the server sets the cookie and
redirects to the bare path so the token does not stay in the URL. Non-browser
clients can send ``Authorization: Bearer <token>`` instead.
"""

from __future__ import annotations

import hmac
import os
import re
import secrets
from collections.abc import Mapping

from aiohttp import web

AUTH_TOKEN_ENV = "COSMOS3_H_DREAMS_AUTH_TOKEN"
AUTH_COOKIE = "cosmos3_h_dreams_auth"
AUTH_COOKIE_MAX_AGE_S = 12 * 60 * 60

# Pages that may exchange ``?token=`` for the auth cookie.
LOGIN_PATHS = frozenset({"/headset", "/viewer"})

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9._~-]{16,256}")


def validate_auth_token(token: str) -> str:
    """Return ``token`` if it is long enough and safe to use in a URL and cookie."""
    if not _TOKEN_PATTERN.fullmatch(token):
        raise ValueError(
            f"{AUTH_TOKEN_ENV} must be 16-256 characters from A-Z a-z 0-9 . _ ~ -"
        )
    return token


def resolve_auth_token(environ: Mapping[str, str] | None = None) -> tuple[str, bool]:
    """Return ``(token, generated)`` from the environment or a fresh random token."""
    configured = (os.environ if environ is None else environ).get(AUTH_TOKEN_ENV)
    if configured:
        return validate_auth_token(configured), False
    return secrets.token_urlsafe(32), True


def _matches(expected: str, candidate: str | None) -> bool:
    return candidate is not None and hmac.compare_digest(
        candidate.encode(), expected.encode()
    )


def auth_middleware(token: str):
    """Build an aiohttp middleware that requires ``token`` on every route."""
    validate_auth_token(token)

    @web.middleware
    async def middleware(request: web.Request, handler):
        presented = [request.cookies.get(AUTH_COOKIE)]
        scheme, _, credential = request.headers.get("Authorization", "").partition(" ")
        if scheme.lower() == "bearer":
            presented.append(credential.strip())
        if any(_matches(token, value) for value in presented):
            return await handler(request)
        if (
            request.method == "GET"
            and request.path in LOGIN_PATHS
            and _matches(token, request.query.get("token"))
        ):
            response = web.Response(
                status=303,
                headers={"Location": request.path, "Cache-Control": "no-store"},
            )
            response.set_cookie(
                AUTH_COOKIE,
                token,
                max_age=AUTH_COOKIE_MAX_AGE_S,
                httponly=True,
                secure=True,
                samesite="Strict",
                path="/",
            )
            return response
        return web.Response(
            status=401,
            text=(
                "Unauthorized. Open the URL printed by the server, including "
                "?token=..., or set the Authorization: Bearer header."
            ),
            headers={"Cache-Control": "no-store"},
        )

    return middleware
