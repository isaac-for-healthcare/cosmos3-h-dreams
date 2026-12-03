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

"""Token authentication for the headset HTTPS server."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
from cosmos3_h_dreams.headset_server import LatestHeadsetFrames, create_app
from cosmos3_h_dreams.web_auth import (
    AUTH_COOKIE,
    AUTH_TOKEN_ENV,
    resolve_auth_token,
    validate_auth_token,
)

pytestmark = pytest.mark.ci_cpu

TOKEN = "test-token-0123456789abcdef"
OTHER_TOKEN = "other-token-0123456789abcdef"

# Every route the server registers, with the method used to reach it.
ROUTES = [
    ("GET", "/headset"),
    ("GET", "/headset.js"),
    ("GET", "/scenes.js"),
    ("GET", "/viewer"),
    ("GET", "/viewer.js"),
    ("GET", "/ws"),
    ("GET", "/video"),
    ("GET", "/healthz"),
    ("POST", "/scene"),
    ("GET", "/scene/frame?name=x"),
]


class FakeManager:
    """Minimum manager surface used by the routes under test."""

    def __init__(self) -> None:
        self._ready = asyncio.Event()
        self.runtime_ready = True
        self.socket = None
        self.source = None
        self.frames = LatestHeadsetFrames(fps=10.0)
        self.session = SimpleNamespace(model_status="Model ready")
        self.scenes: dict = {}
        self.scene_labels: dict = {}
        self.active_scene = None
        self._scene_request = None

    async def start(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def reset_video(self) -> None:
        pass


def _run(check) -> None:
    async def runner() -> None:
        manager = FakeManager()
        app = create_app(manager, auth_token=TOKEN)
        async with TestClient(TestServer(app)) as client:
            await check(client, manager)

    asyncio.run(runner())


@pytest.mark.parametrize("method, path", ROUTES)
def test_every_route_rejects_missing_credentials(method, path) -> None:
    async def check(client, manager) -> None:
        response = await client.request(method, path, allow_redirects=False)
        assert response.status == 401
        assert response.headers["Cache-Control"] == "no-store"
        assert AUTH_COOKIE not in response.headers.get("Set-Cookie", "")
        assert manager.socket is None

    _run(check)


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": f"Bearer {OTHER_TOKEN}"},
        {"Authorization": TOKEN},
        {"Authorization": f"Basic {TOKEN}"},
        {"Authorization": "Bearer "},
        {"Cookie": f"{AUTH_COOKIE}={OTHER_TOKEN}"},
        {"Cookie": f"{AUTH_COOKIE}="},
    ],
)
def test_wrong_credentials_are_rejected(headers) -> None:
    async def check(client, _manager) -> None:
        response = await client.get("/healthz", headers=headers)
        assert response.status == 401

    _run(check)


def test_bearer_token_grants_access() -> None:
    async def check(client, _manager) -> None:
        response = await client.get(
            "/healthz", headers={"Authorization": f"Bearer {TOKEN}"}
        )
        assert response.status == 200
        assert (await response.json())["model_status"] == "Model ready"

    _run(check)


def test_login_sets_strict_cookie_and_redirects_without_token() -> None:
    async def check(client, _manager) -> None:
        for page in ("/headset", "/viewer"):
            login = await client.get(
                page, params={"token": TOKEN}, allow_redirects=False
            )
            assert login.status == 303
            assert login.headers["Location"] == page
            assert login.headers["Cache-Control"] == "no-store"
            cookie = login.headers["Set-Cookie"]
            assert cookie.startswith(f"{AUTH_COOKIE}={TOKEN};")
            for attribute in ("HttpOnly", "Secure", "SameSite=Strict", "Path=/"):
                assert attribute in cookie

            # The cookie alone authorizes the page, the API, and the socket.
            headers = {"Cookie": f"{AUTH_COOKIE}={TOKEN}"}
            assert (await client.get(page, headers=headers)).status == 200
            assert (await client.get("/healthz", headers=headers)).status == 200
            async with client.ws_connect("/ws", headers=headers):
                pass

    _run(check)


def test_wrong_login_token_is_rejected() -> None:
    async def check(client, _manager) -> None:
        for page in ("/headset", "/viewer"):
            response = await client.get(
                page, params={"token": OTHER_TOKEN}, allow_redirects=False
            )
            assert response.status == 401
            assert "Set-Cookie" not in response.headers

    _run(check)


@pytest.mark.parametrize("path", ["/healthz", "/headset.js", "/video", "/ws"])
def test_query_token_only_works_on_login_pages(path) -> None:
    async def check(client, _manager) -> None:
        response = await client.get(
            path, params={"token": TOKEN}, allow_redirects=False
        )
        assert response.status == 401
        assert "Set-Cookie" not in response.headers

    _run(check)


def test_unauthenticated_socket_cannot_claim_the_headset_slot() -> None:
    async def check(client, manager) -> None:
        with pytest.raises(WSServerHandshakeError) as rejected:
            await client.ws_connect("/ws")
        assert rejected.value.status == 401
        assert manager.socket is None
        # A legitimate headset can still connect afterwards.
        async with client.ws_connect(
            "/ws", headers={"Authorization": f"Bearer {TOKEN}"}
        ):
            for _ in range(100):
                if manager.socket is not None:
                    break
                await asyncio.sleep(0.01)
            assert manager.socket is not None

    _run(check)


def test_unauthenticated_scene_switch_is_rejected() -> None:
    async def check(client, manager) -> None:
        calls = []

        async def select_scene(name):
            calls.append(name)

        manager.select_scene = select_scene
        response = await client.post("/scene", json={"name": "a"})
        assert response.status == 401
        assert calls == []

    _run(check)


@pytest.mark.parametrize(
    "token",
    ["", "short", "a" * 15, "a" * 257, "has space 0123456789abcdef", "bad;char0123456789ab"],
)
def test_invalid_tokens_are_rejected(token) -> None:
    with pytest.raises(ValueError, match=AUTH_TOKEN_ENV):
        validate_auth_token(token)
    with pytest.raises(ValueError, match=AUTH_TOKEN_ENV):
        create_app(FakeManager(), auth_token=token)


def test_resolve_auth_token_prefers_environment_and_generates_otherwise() -> None:
    assert resolve_auth_token({AUTH_TOKEN_ENV: TOKEN}) == (TOKEN, False)
    generated, flag = resolve_auth_token({})
    assert flag is True
    assert validate_auth_token(generated) == generated
    assert generated != resolve_auth_token({})[0]
    assert resolve_auth_token({AUTH_TOKEN_ENV: ""})[1] is True
    with pytest.raises(ValueError, match=AUTH_TOKEN_ENV):
        resolve_auth_token({AUTH_TOKEN_ENV: "short"})
