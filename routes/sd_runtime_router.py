from fastapi import APIRouter

from routes.runtime_routes import add_runtime_routes
from schemas.runtime import SD_VERSION_PATTERN, SdRuntimeInstallRequest
from services.sd_runtime import sd_runtime_service as service

router = APIRouter()

add_runtime_routes(
    router,
    lambda: service,
    install_request=SdRuntimeInstallRequest,
    version_pattern=SD_VERSION_PATTERN,
    versions="`latest`, or a release's tag such as `master-1221-9e2415c`",
)
