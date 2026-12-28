"""Optional TypeSafe AI System One evaluator."""

import asyncio
from http.cookiejar import CookieJar, DefaultCookiePolicy
import json
import zlib

from ..decision import Assessment, AssessmentFailure, Checkpoint, EngineError, _model_id, _positive_int
from ..decoders import _float, _nonfinite, _object


_BASE_URL = "https://api.typesafe.ai"
_MAX_RESPONSE_BYTES = 65_536


class _RejectCookies(DefaultCookiePolicy):
    def set_ok(self, cookie, request) -> bool:
        return False


def _status_failure(status: int) -> AssessmentFailure | None:
    if status == 200:
        return None
    if status in (401, 403):
        return AssessmentFailure.AUTH_ERROR
    if status == 429:
        return AssessmentFailure.RATE_LIMIT
    if 400 <= status < 500:
        return AssessmentFailure.REQUEST_ERROR
    if 500 <= status < 600:
        return AssessmentFailure.PROVIDER_ERROR
    return AssessmentFailure.INVALID_RESPONSE


async def _read_body(response) -> bytes | bytearray:
    if response.is_stream_consumed:
        # In-memory transports may supply an already-decoded body.
        if len(response.content) > _MAX_RESPONSE_BYTES:
            raise EngineError(AssessmentFailure.INVALID_RESPONSE)
        return response.content

    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding in ("gzip", "deflate"):
        decompressor = zlib.decompressobj(31 if encoding == "gzip" else zlib.MAX_WBITS)
    elif encoding in ("", "identity"):
        decompressor = None
    else:
        raise EngineError(AssessmentFailure.INVALID_RESPONSE)

    body = bytearray()
    async for data in response.aiter_raw(chunk_size=8192):
        remaining = _MAX_RESPONSE_BYTES - len(body)
        if decompressor is not None:
            data = decompressor.decompress(data, remaining + 1)
            if decompressor.unused_data or decompressor.unconsumed_tail:
                raise EngineError(AssessmentFailure.INVALID_RESPONSE)
        if len(data) > remaining:
            raise EngineError(AssessmentFailure.INVALID_RESPONSE)
        body.extend(data)
    if decompressor is not None and not decompressor.eof:
        raise EngineError(AssessmentFailure.INVALID_RESPONSE)
    return body


class JevEngine:
    """Evaluate with an explicit TypeSafe model and one shared async HTTP client."""

    def __init__(self, *, api_key: str, model: str, timeout_ms: int = 1500, _transport=None):
        key = api_key.strip() if isinstance(api_key, str) else ""
        if not key or any(not 33 <= ord(char) <= 126 for char in key):
            raise ValueError("a valid TypeSafe API key is required")
        self._api_key = key
        self._model = _model_id(model)
        _positive_int("timeout_ms", timeout_ms)
        try:
            self._timeout = timeout_ms / 1000
        except OverflowError:
            raise ValueError("timeout_ms is too large") from None
        self._transport = _transport
        self._httpx = self._client = None

    @property
    def model(self) -> str:
        return self._model

    async def __aenter__(self) -> "JevEngine":
        if self._client is not None:
            raise RuntimeError("the JevEngine context is already open")
        try:
            import httpx
        except ModuleNotFoundError as error:
            if error.name != "httpx":
                raise
            httpx = None
        if httpx is None:
            raise RuntimeError('Install llm-pit-stop[jev] to use JevEngine')
        self._httpx = httpx
        transport = self._transport
        if transport is None:
            transport = httpx.AsyncHTTPTransport(verify=True, trust_env=False, retries=0)
        self._client = httpx.AsyncClient(
            base_url=_BASE_URL, transport=transport, timeout=None, verify=True,
            follow_redirects=False, trust_env=False,
            headers={"Accept": "application/json", "Accept-Encoding": "identity"},
            cookies=CookieJar(policy=_RejectCookies()),
        )
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        client, self._client = self._client, None
        if client is not None:
            try:
                await client.aclose()
            except Exception:
                pass
            else:
                return
            if exc_type is None:
                raise EngineError(AssessmentFailure.PROVIDER_ERROR)

    def _validate_ready(self) -> None:
        if self._client is None:
            raise RuntimeError("open JevEngine with async with before evaluating")

    async def _request(self, method: str, path: str, *, payload: dict | None = None) -> dict:
        self._validate_ready()
        httpx = self._httpx
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self._timeout
            async with asyncio.timeout_at(deadline):
                async with self._client.stream(
                    method, path, json=payload, headers={"Authorization": "Bearer " + self._api_key},
                ) as response:
                    failure = _status_failure(response.status_code)
                    if failure is not None:
                        raise EngineError(failure)
                    body = await _read_body(response)
                result = json.loads(
                    body.decode("utf-8"), object_pairs_hook=_object, parse_constant=_nonfinite,
                    parse_float=_float,
                )
                if not isinstance(result, dict):
                    raise EngineError(AssessmentFailure.INVALID_RESPONSE)
                if loop.time() >= deadline:
                    raise EngineError(AssessmentFailure.TIMEOUT)
                return result
        except (TimeoutError, httpx.TimeoutException):
            reason = AssessmentFailure.TIMEOUT
        except EngineError as error:
            reason = error.reason
        except (ValueError, RecursionError, zlib.error, httpx.DecodingError):
            reason = AssessmentFailure.INVALID_RESPONSE
        except Exception:
            reason = AssessmentFailure.PROVIDER_ERROR
        raise EngineError(reason)

    async def evaluate(self, checkpoint: Checkpoint, /) -> Assessment:
        state = json.dumps(
            {"reference": checkpoint.context, "passage": checkpoint.text},
            ensure_ascii=False, separators=(",", ":"),
        )
        data = await self._request("POST", "/v1/systemone", payload={
            "model": self._model,
            "state": state,
            "questions": {"violation": {"type": "noul", "instructions": checkpoint.question}},
        })
        try:
            violation = data["answers"]["violation"]
            usage = data["usage"]
            input_tokens, output_tokens = usage["input_tokens"], usage["output_tokens"]
            if (
                violation["type"] == "noul" and type(input_tokens) is int and type(output_tokens) is int
            ):
                return Assessment(violation["noul"], data["model"], input_tokens, output_tokens)
        except (KeyError, TypeError, ValueError):
            pass
        raise EngineError(AssessmentFailure.INVALID_RESPONSE)

    async def list_models(self) -> tuple[str, ...]:
        """Discover model identifiers explicitly without changing the configured model."""
        data = await self._request("GET", "/v1/models")
        models = data.get("models")
        if isinstance(models, list):
            try:
                return tuple(_model_id(item["name"]) for item in models)
            except (KeyError, TypeError, ValueError):
                pass
        raise EngineError(AssessmentFailure.INVALID_RESPONSE)
