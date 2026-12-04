"""Fixtures that run `FAKE_SERVER` (fakes.py) as llama-server, for the tests
in this folder. They live here rather than in tests/conftest.py because other
test modules have fixtures of the same names, such as `service`."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import routes.inference_router as inference_router
import routes.server_router as server_router
import services.llama_servers as servers_module
from main import app
from services.llama_runtime import LaunchableRuntime
from services.llama_servers import LlamaServerService
from tests.llama_server.fakes import (
    FAKE_SERVER,
    PYTHON,
    RUNTIME_ID,
    FakeFitParams,
    FakeHardware,
    FakeLibrary,
    FakeRuntimes,
    free_port,
    local_proxy,
)


@pytest.fixture
def runtime(tmp_path: Path) -> LaunchableRuntime:
    directory = tmp_path / "runtimes" / RUNTIME_ID
    directory.mkdir(parents=True)
    return LaunchableRuntime(id=RUNTIME_ID, directory=directory, backend="rocm", gpu_device="ROCm1")


@pytest.fixture
def library(tmp_path: Path) -> FakeLibrary:
    return FakeLibrary(tmp_path / "model-files")


@pytest.fixture
def runtimes(runtime: LaunchableRuntime) -> FakeRuntimes:
    return FakeRuntimes(runtime)


@pytest.fixture
def hardware() -> FakeHardware:
    return FakeHardware()


@pytest.fixture
def fit_params() -> FakeFitParams:
    return FakeFitParams()


@pytest.fixture
def service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    runtimes: FakeRuntimes,
    library: FakeLibrary,
    hardware: FakeHardware,
    fit_params: FakeFitParams,
) -> Iterator[LlamaServerService]:
    monkeypatch.setattr(servers_module, "HEALTH_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(servers_module, "GPU_MEMORY_DELAY_SECONDS", 0.05)
    # Well away from 8080, where real servers may be running.
    monkeypatch.setattr(servers_module, "FIRST_PORT", free_port())
    fake = tmp_path / "fake_llama_server.py"
    fake.write_text(FAKE_SERVER, encoding="utf-8")
    service = LlamaServerService(
        runtimes=runtimes,  # type: ignore[arg-type]
        library=library,  # type: ignore[arg-type]
        hardware=hardware,  # type: ignore[arg-type]
        logs_dir=tmp_path / "logs",
        command=lambda runtime: [PYTHON, str(fake)],
        fit_params=fit_params,
    )
    yield service
    service.stop_all()


@pytest.fixture
def api(service: LlamaServerService, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(server_router, "service", service)
    monkeypatch.setattr(inference_router, "servers", service)
    monkeypatch.setattr(inference_router, "proxy", local_proxy())
    monkeypatch.delenv("LOCALAI_API_KEY", raising=False)
    return TestClient(app)
