"""DeepSeek web-search + fetch provider + image search tool for Hermes (native plugin).

Routes Hermes' web_search / web_extract tools through DeepSeek's Search & Fetch
tools APIs: POST https://api.deepseek.com/v1/tools/search and /v1/tools/fetch.
It also registers deepseek_image_search, which posts text_to_image and
image_to_image requests to the same Search endpoint.
Billing: $0.75 / 1,000 successful requests (failures and empty results free);
text and image search share the 100 QPS Search quota. Fetch is 25 QPS per
account (also with a per-domain cap); the documented caps were raised from 5/5
around 2026-10-19, and a live Fetch 429 on 2026-10-19 reported the new 25.
Key: DEEPSEEK_API_KEY (declared in plugin.yaml requires_env).

Self-contained on purpose: the bundled helpers (plugins/web/_common.py) are
internal to the shipped tree; a user plugin imports only agent.web_search_provider
and httpx (both guaranteed present — every sibling provider uses httpx). The one
exception is a guarded, lazy read of Hermes' public hermes_cli.config for
web.extract_timeout, so this plugin can keep its batch inside Hermes' cap.

The vendor caps a Search query at 10,000 Unicode characters, so the query is
clamped client-side before it is sent: a word-boundary cut is used only when it
keeps at least 7,500 characters, otherwise the query is hard-cut at 10,000. A
too-long query is never sent as-is, so it cannot earn the vendor's HTTP 400 and
be silently re-served by the keyless ring instead.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import logging
import math
import os
import random
import re
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from agent.web_search_provider import WebSearchProvider, get_provider_env

logger = logging.getLogger(__name__)

# DEEPSEEK_BASE_URL exists so the test suite can point the provider at a local
# mock server. It is validated rather than trusted: an override may only be the
# exact endpoint over https (no path, query, fragment, non-443 port or
# userinfo), or a loopback test host. Anything else — including a value
# urlsplit cannot parse — is refused with a warning and the default endpoint is
# used. The warning never repeats the raw value: a rejected override can carry
# userinfo or a proxy credential, and logs are shared.
_DEFAULT_BASE = "https://api.deepseek.com"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _safe_base() -> str:
    raw = (os.environ.get("DEEPSEEK_BASE_URL") or "").strip().rstrip("/")
    if not raw:
        return _DEFAULT_BASE
    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").lower()
    except (ValueError, UnicodeError):
        logger.warning("ignoring malformed DEEPSEEK_BASE_URL; using %s", _DEFAULT_BASE)
        return _DEFAULT_BASE
    no_userinfo = not (parsed.username or parsed.password)
    if no_userinfo and host == "api.deepseek.com" and parsed.scheme == "https":
        try:
            port = parsed.port
        except ValueError:
            port = -1
        if port in (None, 443) and parsed.path in ("", "/") and not parsed.query and not parsed.fragment:
            return _DEFAULT_BASE
    if no_userinfo and host in _LOOPBACK_HOSTS and parsed.scheme in {"http", "https"}:
        return raw
    logger.warning(
        "ignoring DEEPSEEK_BASE_URL (scheme=%r host=%r): only https://api.deepseek.com "
        "or a loopback test host is accepted; using %s",
        parsed.scheme or "", host or "", _DEFAULT_BASE,
    )
    return _DEFAULT_BASE


_BASE = _safe_base()
_SEARCH_URL = f"{_BASE}/v1/tools/search"
_FETCH_URL = f"{_BASE}/v1/tools/fetch"
_TIMEOUT = 30.0
_SEARCH_LIMIT_CAP = 50  # DeepSeek count: 1-50
_SEARCH_QUERY_MAX = 10_000  # vendor: query 1-10,000 Unicode characters
_QUERY_CUT_FLOOR = 7_500  # accept a word cut only when it keeps at least 75%
_IMAGE_URL_MAX = 8_192  # vendor: image.url up to 8,192 characters
_IMAGE_BYTES_MAX = 32 * 1024 * 1024  # vendor: decoded image up to 32 MiB
_IMAGE_COUNT_DEFAULT = 5

# Search & Fetch are read-only, and the vendor's rule for them is specific:
# wait and retry HTTP 408, 429 and 5xx; top up on 402; send every other 4xx
# once. The wait is per call. The guide lists 100 QPS for Search and 25 QPS for
# Fetch per account, and Fetch also has a per-domain cap; the documented caps
# were raised from 5/5 around 2026-10-19, and a live Fetch 429 on 2026-10-19
# reported the new 25. A manual 2026-10-19 probe had 40 concurrent extracts hit
# 13 real 429s and recover on the first 1s+jitter retry; DeepSeek sent no
# Retry-After header. Other processes on the account are invisible here, so a
# queue in this process would not be the account's limit. Two quick retries
# clear a one-second bucket.
#
# The 40s budget bounds the CALL, not just the wait: a retry is only scheduled
# when the attempt it schedules still fits inside the budget, so a slow call
# cannot spend a third 30s attempt past it.
#
# Extract walks URLs one by one, and Hermes abandons the whole batch at its
# web.extract_timeout (120s by default) — pages already fetched included. A
# wall-clock deadline is what keeps the batch inside that cap: httpx timeouts
# are per connect/read, NOT wall-clock, so a body that trickles in fast enough
# to reset the read timer outlives the nominal timeout. _request therefore
# streams the body and checks _monotonic() between chunks, aborting at the
# attempt deadline; _extract_deadline additionally clamps the batch deadline
# below web.extract_timeout when it can read it. Worst case is the batch
# deadline plus _REQUEST_FLOOR_S. The limit is the length of the backoff list,
# so adding a wait cannot index off the end of the tuple.
_RETRY_BACKOFF_S = (1.0, 2.0)
_RETRY_LIMIT = len(_RETRY_BACKOFF_S)
_RETRY_JITTER_S = 0.25
_RETRY_BUDGET_S = 40.0
_REQUEST_FLOOR_S = 0.5
# 110 plus the 0.5s floor sits inside Hermes' default 120s cap with room for the
# thread hop, and leaves the rest of the window to pages that would otherwise
# never be started. _extract_deadline additionally clamps this below
# web.extract_timeout when it can read it; the setting remains an upper bound.
_EXTRACT_DEADLINE_S = 110.0
_EXTRACT_DEADLINE_SETTING = "extract_deadline"
_EXTRACT_DEADLINE_MIN_S = 5.0
_EXTRACT_DEADLINE_MAX_S = 115.0
# Effective batch deadline = min(setting, web.extract_timeout - this margin), so
# one in-flight attempt plus the floor still fits Hermes' cap.
_EXTRACT_TIMEOUT_MARGIN_S = 1.5
# Hermes' own default when web.extract_timeout is absent or unparseable.
_HERMES_DEFAULT_EXTRACT_TIMEOUT_S = 120.0
# A hostile or broken response cannot make one call allocate without bound.
_BODY_LIMIT_BYTES = 16 * 1024 * 1024
_READ_FLOOR_S = 0.1
_BATCH_DEADLINE = "batch deadline reached"
_DETAIL_CAP = 300
_TOP_UP = "Top up the DeepSeek account before retrying."

# Unpaired surrogates (U+D800-U+DFFF) are not encodable in UTF-8: httpx's JSON
# serialization raises before the request is sent. Replace them the way any
# UTF-8 transport would, so one bad code point cannot kill a call.
_SURROGATE_RE = re.compile("[\ud800-\udfff]")


def _utf8_safe(text: str) -> str:
    """Return *text* with unpaired surrogates replaced by U+FFFD."""
    return _SURROGATE_RE.sub("\ufffd", text)


def _clamp_query(text: str) -> str:
    """Clamp to the vendor's 10,000-character query limit.

    A word-boundary cut is preferred only when it keeps at least 7,500
    characters; otherwise the query is hard-cut at 10,000. Python's len counts
    Unicode code points, not UTF-8 bytes.
    """
    if len(text) <= _SEARCH_QUERY_MAX:
        return text
    head = text[:_SEARCH_QUERY_MAX]
    cut = head.rfind(" ")
    if cut >= _QUERY_CUT_FLOOR:
        head = head[:cut]
    return head.rstrip()


def _prepare_image_query(value: Any, *, required: bool) -> str | None:
    """UTF-8-safe, clamped query for image search; blank queries are refused."""
    if value is None:
        if required:
            raise ValueError("query is required for text_to_image when no image is given")
        return None
    if not isinstance(value, str):
        raise ValueError("query must be a string")
    text = _utf8_safe(value)
    if not text.strip():
        raise ValueError("query must contain 1 to 10,000 non-whitespace characters")
    clamped = _clamp_query(text)
    if not clamped.strip():
        raise ValueError("query must contain at least one non-whitespace character")
    if clamped != text:
        logger.warning(
            "DeepSeek query clamped %d to %d chars (vendor limit %d)",
            len(text), len(clamped), _SEARCH_QUERY_MAX,
        )
    return clamped


def _image_count(value: Any) -> int:
    if value is None:
        return _IMAGE_COUNT_DEFAULT
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("count must be an integer") from exc
    return min(max(count, 1), _SEARCH_LIMIT_CAP)


def _validate_image_url(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("image_url must be a non-empty string")
    url = _utf8_safe(value)
    if len(url) > _IMAGE_URL_MAX:
        raise ValueError(
            f"image_url is too long ({len(url)} characters; vendor limit {_IMAGE_URL_MAX})"
        )
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        _ = parsed.port
    except (ValueError, UnicodeError) as exc:
        raise ValueError("image_url is not a valid URL") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError("image_url must be an http or https URL")
    if not host:
        raise ValueError("image_url must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("image_url must not include a username or password")
    return url


def _validate_image_region(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("region must be an object with x_min, y_min, x_max and y_max")
    region: dict[str, Any] = {}
    for name in ("x_min", "y_min", "x_max", "y_max"):
        if name not in value:
            raise ValueError(f"region.{name} is required")
        raw = value[name]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"region.{name} must be a number")
        try:
            number = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"region.{name} must be a number") from exc
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            raise ValueError(f"region.{name} must be between 0 and 1")
        region[name] = raw
    if not float(region["x_max"]) > float(region["x_min"]):
        raise ValueError("region.x_max must be greater than region.x_min")
    if not float(region["y_max"]) > float(region["y_min"]):
        raise ValueError("region.y_max must be greater than region.y_min")
    return region


def _read_image_base64(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("image_path must be a non-empty path string")
    path = _utf8_safe(value)
    if not os.path.isfile(path):
        raise ValueError(f"image_path does not exist or is not a file: {path}")
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise ValueError(f"image_path cannot be read: {exc}") from exc
    if size > _IMAGE_BYTES_MAX:
        raise ValueError(
            f"image_path is too large ({size} bytes; vendor limit {_IMAGE_BYTES_MAX} bytes)"
        )
    try:
        with open(path, "rb") as handle:
            data = handle.read(_IMAGE_BYTES_MAX + 1)
    except OSError as exc:
        raise ValueError(f"image_path cannot be read: {exc}") from exc
    if len(data) > _IMAGE_BYTES_MAX:
        raise ValueError(
            f"image_path is too large (> {_IMAGE_BYTES_MAX} bytes; vendor limit 32 MiB)"
        )
    return base64.b64encode(data).decode("ascii")


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, str):
        return _utf8_safe(value)
    if isinstance(value, list):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, dict):
        return {
            (_utf8_safe(key) if isinstance(key, str) else key): _sanitize_json(item)
            for key, item in value.items()
        }
    return value


# The fetch endpoint escapes every ASCII punctuation character in the page text:
# headings arrive as a literal backslash-hash, links as escaped brackets and
# colons, table pipes as escaped pipes. Left alone, "Markdown" renders as
# punctuation instead of structure. The escaping is uniform, so its inverse is
# too — only backslash + ASCII punctuation ([!-/:-@[-`{-~]) is unescaped, which
# leaves letter escapes such as a literal backslash-n or a regex like
# backslash-d untouched, because letters are not punctuation.
_UNESCAPE_RE = re.compile(r"\\([!-/:-@\[-`{-~])")


def _unescape_markdown(text: str) -> str:
    """Undo the fetch endpoint's backslash escaping of page Markdown."""
    return _UNESCAPE_RE.sub(r"\1", text)


# Search returns metadata only unless the API is asked for page content. Setting
# `need_content` makes every result carry its page text as clean Markdown — and
# costs kilobytes per result, straight into the tool result and the context
# window (a live run measured 20,176 characters for one hit). So it is opt-in,
# from the plugin's own setting (Desktop/TUI plugin settings, or the terminal
# `hermes config set plugins.entries.<id>.settings.need_content true`), or — for
# an unset setting, or a host with no settings surface — from
# DEEPSEEK_SEARCH_NEED_CONTENT=1 (or true/yes/on).
_NEED_CONTENT_ENV = "DEEPSEEK_SEARCH_NEED_CONTENT"
_NEED_CONTENT_SETTING = "need_content"
_LOCALIZATION_SETTING = "localization"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _env_need_content() -> bool:
    """The environment fallback: True when the operator opted in there."""
    try:
        raw = get_provider_env(_NEED_CONTENT_ENV) or ""
    except Exception:  # never raise out of a capability
        return False
    return raw.strip().lower() in _TRUTHY


def _need_content_enabled(get_setting=None) -> bool:
    """True when page content on search results was asked for.

    The plugin setting wins when it holds a boolean: a box ticked in the UI is
    a deliberate choice, and an ambient environment variable must not override
    it. An unset setting falls through to the environment. A read that fails is
    "off", never the environment and never an exception: a capability must not
    fail open over a preference.
    """
    if get_setting is not None:
        try:
            value = get_setting(_NEED_CONTENT_SETTING)
        except Exception:  # never raise out of a capability
            return False
        if isinstance(value, bool):
            return value
    return _env_need_content()


def _localization(get_setting=None) -> str:
    """The Search API's `localization` IP, or "" when it is not usable.

    The API takes an IP address for this field, so anything else is refused
    here with a warning instead of being sent and billed as a 400. A setting
    that is not a string is ignored the same way; an unavailable settings
    surface is simply "not set".
    """
    if get_setting is None:
        return ""
    try:
        value = get_setting(_LOCALIZATION_SETTING)
    except Exception:  # never raise out of a capability
        return ""
    if not isinstance(value, str):
        return ""
    value = value.strip()
    if not value:
        return ""
    try:
        ipaddress.ip_address(value)
    except ValueError:
        logger.warning("Ignoring %s setting %r: not an IP address", _LOCALIZATION_SETTING, value)
        return ""
    return value


def _hermes_extract_timeout() -> float | None:
    """Hermes' ``web.extract_timeout`` when it can be read, else ``None``.

    Mirrors Hermes' own ``_extract_timeout_seconds`` coercion: ``float(value)``
    accepts numeric strings (a quoted/env-expanded config value), booleans and
    numbers; a missing or unusable value falls back to Hermes' 120 s default,
    and 0/negative means Hermes runs without a cap (``None`` here). Reading a
    broken config, or an older Hermes without the public helper, is simply "not
    readable" and leaves the extract_deadline setting/default in charge.
    """
    try:
        from hermes_cli.config import load_config_readonly

        web = (load_config_readonly() or {}).get("web") or {}
        value = web.get("extract_timeout", _HERMES_DEFAULT_EXTRACT_TIMEOUT_S)
    except Exception:  # never raise out of a capability
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return _HERMES_DEFAULT_EXTRACT_TIMEOUT_S
    if not math.isfinite(number):
        return _HERMES_DEFAULT_EXTRACT_TIMEOUT_S
    if number <= 0:
        return None
    return number


def _extract_deadline(get_setting=None) -> float:
    """Seconds one ``extract()`` may spend starting requests.

    The setting/default is clamped to 5-115, then clamped again below Hermes'
    ``web.extract_timeout`` (minus a margin) when that public setting is
    readable. The web cap wins even when it is below the setting's 5 s floor:
    Hermes abandons the whole batch at its own timeout, so a 3 s web timeout
    yields a 1.5 s deadline, not 5. Anything unusable — NaN, infinity, an
    overflowing integer, a failed settings read — falls back to the built-in
    value, so a bad setting can never uncap the batch or raise out of
    ``extract()``. Numeric strings are accepted for the plugin's own setting,
    since config values can arrive quoted or environment-expanded.
    """
    value: Any = None
    if get_setting is not None:
        try:
            value = get_setting(_EXTRACT_DEADLINE_SETTING)
        except Exception:  # never raise out of a capability
            value = None
    if isinstance(value, str):
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            deadline = float(value)
        except (OverflowError, ValueError):
            deadline = _EXTRACT_DEADLINE_MAX_S
        if math.isnan(deadline):
            deadline = _EXTRACT_DEADLINE_S
        elif math.isinf(deadline):
            deadline = _EXTRACT_DEADLINE_MAX_S if deadline > 0 else _EXTRACT_DEADLINE_MIN_S
    else:
        deadline = _EXTRACT_DEADLINE_S
    deadline = min(max(deadline, _EXTRACT_DEADLINE_MIN_S), _EXTRACT_DEADLINE_MAX_S)
    web_timeout = _hermes_extract_timeout()
    if web_timeout is not None:
        deadline = min(deadline, max(_READ_FLOOR_S, web_timeout - _EXTRACT_TIMEOUT_MARGIN_S))
    return deadline


def _missing_key_error() -> str:
    return (
        "DEEPSEEK_API_KEY is not set. Add it for the deepseek-search-fetch plugin "
        "(hermes tools -> Web Search) or unset the DeepSeek web backend."
    )


def _api_key() -> str:
    """The bearer key through Hermes' provider helper, or "".

    Hermes raises ``UnscopedSecretError`` under profile multiplexing when no
    profile scope is bound; a capability must turn that refusal into a normal
    unavailable/error path, not an exception. Never falls back to another
    profile's environment value.
    """
    try:
        value = get_provider_env("DEEPSEEK_API_KEY")
    except Exception:  # never raise out of a capability
        return ""
    return (value or "").strip() if isinstance(value, str) else ""


def _text(value: Any, default: str = "") -> str:
    """A response string made UTF-8-encodable; non-strings become *default*."""
    return _utf8_safe(value) if isinstance(value, str) else default


def _optional_text(value: Any) -> str | None:
    """A nullable response string made UTF-8-encodable; other types become None."""
    return _utf8_safe(value) if isinstance(value, str) else None


def _coerce_urls(urls: Any) -> list[Any]:
    """A bare string is one URL, a non-iterable is one entry, never a raise."""
    if isinstance(urls, str):
        return [urls]
    try:
        return list(urls)
    except TypeError:
        return [urls]


def _is_retryable(status: int) -> bool:
    """True for the statuses the Search & Fetch guide says to wait out."""
    return status in {408, 429} or 500 <= status <= 599


def _retry_suffix(retries: int) -> str:
    """Empty until a retry has actually happened. One retry stays singular."""
    if retries <= 0:
        return ""
    noun = "retry" if retries == 1 else "retries"
    return f" (after {retries} {noun})"


def _retry_after_seconds(value: str | None) -> float | None:
    """The header's whole value, when it is a positive number of seconds.

    HTTP-dates, zero, negatives, infinities and non-numeric text are ignored.
    The caller honours any affordable value and stops retrying when the wait it
    asks for does not fit inside the call's budget.
    """
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    if seconds <= 0 or seconds == float("inf") or seconds != seconds:
        return None
    return seconds


def _backoff_delay(retries: int) -> float:
    """The scheduled wait before retry ``retries + 1``, jitter included."""
    return _RETRY_BACKOFF_S[retries] + _uniform(0.0, _RETRY_JITTER_S)


def _error_message(raw: str) -> str | None:
    """`error.message` when the body is the documented OpenAI error object."""
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if not isinstance(err, dict):
        return None
    message = err.get("message")
    if not isinstance(message, str):
        return None
    message = message.strip()
    return message or None


def _vendor_text(resp: httpx.Response) -> str:
    """The vendor's own words, capped, with the raw body behind the message."""
    raw = (resp.text or "").strip()
    message = _error_message(raw)
    if message is not None:
        return message[:_DETAIL_CAP]
    return raw[:_DETAIL_CAP] or (resp.reason_phrase or "")


def _monotonic() -> float:
    return time.monotonic()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _uniform(low: float, high: float) -> float:
    return random.uniform(low, high)


def _request(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = _TIMEOUT,
    deadline: float | None = None,
) -> httpx.Response:
    """POST and read the body under a real wall-clock deadline.

    httpx timeouts are per connect/read, not wall-clock: a server that sends a
    byte before every read timeout renews the timer forever. Streaming the body
    and checking ``_monotonic()`` between chunks is what actually bounds the
    call; the per-read timeout still catches a silent stall. The collected body
    is rebuilt as an ``httpx.Response`` so the caller's status/text/json()
    handling is unchanged.
    """
    now = _monotonic()
    if deadline is None:
        deadline = now + timeout
    read_timeout = max(_READ_FLOOR_S, min(timeout, deadline - now))
    chunks: list[bytes] = []
    size = 0
    with httpx.Client(timeout=httpx.Timeout(read_timeout)) as client:
        with client.stream("POST", url, json=payload, headers=headers) as resp:
            for chunk in resp.iter_bytes():
                if chunk:
                    chunks.append(chunk)
                    size += len(chunk)
                    if size > _BODY_LIMIT_BYTES:
                        raise httpx.ReadTimeout("response body exceeded the limit")
                if _monotonic() >= deadline:
                    raise httpx.ReadTimeout("response exceeded the deadline")
            # ``iter_bytes`` has already decoded Content-Encoding, so the
            # reconstructed response must not advertise an encoding: httpx's
            # Response.__init__ would otherwise decode the decoded bytes again
            # (live: "Error -3 while decompressing data"). Drop the framing
            # headers too; httpx recomputes Content-Length from the body.
            framing = {"content-encoding", "content-length", "transfer-encoding"}
            headers = [(key, value) for key, value in resp.headers.items()
                       if key.lower() not in framing]
            return httpx.Response(
                resp.status_code,
                headers=headers,
                content=b"".join(chunks),
            )


def _status_error(resp: httpx.Response, retries: int) -> RuntimeError:
    """Error envelope for a non-200. 402 carries the top-up remedy."""
    detail = _vendor_text(resp)
    if resp.status_code == 402:
        if not detail:
            detail = "Insufficient balance"
        text = f"HTTP 402: {detail}. {_TOP_UP}"
    elif detail:
        text = f"HTTP {resp.status_code}: {detail}"
    else:
        text = f"HTTP {resp.status_code}"
    return RuntimeError(text + _retry_suffix(retries))


class DeepSeekWebSearchProvider(WebSearchProvider):
    """DeepSeek Search & Fetch APIs as a Hermes web provider."""

    def __init__(self, get_setting=None) -> None:
        # Hermes passes a settings reader in register(); the tests construct the
        # provider directly, and a host without a settings surface leaves it None.
        self._get_setting = get_setting

    @property
    def name(self) -> str:
        return "deepseek"

    @property
    def display_name(self) -> str:
        return "DeepSeek"

    def is_available(self) -> bool:
        return bool(_api_key())

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return True

    def _post(
        self,
        url: str,
        payload: dict[str, Any],
        deadline: float | None = None,
    ) -> dict[str, Any]:
        api_key = _api_key()
        if not api_key:
            raise RuntimeError(_missing_key_error())
        started = _monotonic()
        retries = 0
        # The last response, so a deadline that arrives before the next send
        # can still report that status. None until the first response.
        held: httpx.Response | None = None
        while True:
            if deadline is not None and _monotonic() >= deadline:
                if held is None:
                    raise RuntimeError(_BATCH_DEADLINE)
                raise _status_error(held, retries)
            attempt_timeout = _TIMEOUT
            if deadline is not None:
                # Leave the attempt only what the batch has left, capped at
                # _TIMEOUT. _request's wall-clock check enforces it even when a
                # trickling body keeps resetting httpx's per-read timer.
                attempt_timeout = min(_TIMEOUT, max(_REQUEST_FLOOR_S, deadline - _monotonic()))
            attempt_deadline = _monotonic() + attempt_timeout
            if deadline is not None:
                attempt_deadline = min(attempt_deadline, deadline)
            try:
                resp = _request(
                    url,
                    payload,
                    {
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=attempt_timeout,
                    deadline=attempt_deadline,
                )
            except httpx.TransportError as exc:
                # A dropped connection is not one of the documented statuses.
                # Retrying it spends the attempt timeout again. Once a retry has
                # already happened, keep that count on the error Hermes sees.
                if retries == 0:
                    raise
                raise RuntimeError(f"{exc}{_retry_suffix(retries)}") from exc
            held = resp
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as exc:  # non-JSON body (HTML from a proxy/WAF/maintenance page)
                    snippet = (resp.text or "").strip()[:200]
                    raise RuntimeError(
                        f"non-JSON response ({exc}); body: {snippet!r}{_retry_suffix(retries)}"
                    ) from exc
            now = _monotonic()
            elapsed = now - started
            # Same clock reading for the budget and the batch deadline, so a
            # slow response and the sleep that would follow it are judged once.
            if (
                not _is_retryable(resp.status_code)
                or retries >= _RETRY_LIMIT
                or elapsed >= _RETRY_BUDGET_S
            ):
                raise _status_error(resp, retries)
            # Retry-After is an instruction, not a hint: honour it when this call
            # can afford the wait, and stop retrying when it cannot. Waiting less
            # than the server asked would just earn another 429 — sooner.
            retry_after = _retry_after_seconds(resp.headers.get("Retry-After"))
            delay = retry_after if retry_after is not None else _backoff_delay(retries)
            # The budget bounds the call: only schedule an attempt that still
            # fits inside it, or a slow 5xx spends 30s past a 40s budget.
            past_budget = elapsed + delay + _TIMEOUT > _RETRY_BUDGET_S
            past_deadline = deadline is not None and now + delay >= deadline
            if past_budget or past_deadline:
                raise _status_error(resp, retries)
            logger.warning(
                "DeepSeek HTTP %s, retry %d/%d",
                resp.status_code, retries + 1, _RETRY_LIMIT,
            )
            _sleep(delay)
            retries += 1

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        if not self.is_available():
            return {"success": False, "error": _missing_key_error()}
        try:
            query = _utf8_safe(query) if isinstance(query, str) else query
            if isinstance(query, str):
                clamped = _clamp_query(query)
                if clamped != query:
                    logger.warning(
                        "DeepSeek query clamped %d to %d chars (vendor limit %d)",
                        len(query), len(clamped), _SEARCH_QUERY_MAX,
                    )
                query = clamped
            count = min(max(int(limit), 1), _SEARCH_LIMIT_CAP)
            want_content = _need_content_enabled(self._get_setting)
            payload: dict[str, Any] = {"query": query, "count": count}
            if want_content:
                payload["need_content"] = True
            localization = _localization(self._get_setting)
            if localization:
                payload["localization"] = localization
            data = self._post(_SEARCH_URL, payload)
            if not isinstance(data, dict):
                raise RuntimeError(f"unexpected response shape: {type(data).__name__}")
            rows = data.get("results")
            if rows is None:
                rows = []
            if not isinstance(rows, list):
                raise RuntimeError(f"unexpected results shape: {type(rows).__name__}")
            hits: list[dict[str, Any]] = []
            for r in rows:
                if not isinstance(r, dict):
                    logger.warning("skipping malformed search result (%s)", type(r).__name__)
                    continue
                hit: dict[str, Any] = {
                    "title": _text(r.get("title")),
                    "url": _text(r.get("url")),
                    "description": _text(r.get("summary") or r.get("snippet")),
                    "position": len(hits) + 1,
                    # Quality, freshness and provenance signals, so a caller can
                    # filter or attribute a result set without paying to fetch
                    # it. None when the vendor omits them — the keys are always
                    # present.
                    "rerank_score": r.get("rerank_score"),
                    "authority": r.get("authority"),
                    "date": _optional_text(r.get("date")),
                    "site_name": _optional_text(r.get("site_name")),
                    "site_icon": _optional_text(r.get("site_icon")),
                }
                if want_content:
                    # The search endpoint returns page text as clean Markdown —
                    # no backslash escaping, unlike the fetch endpoint. A live
                    # run measured zero escapes (issue #2), so do not unescape.
                    hit["content"] = _text(r.get("content"))
                hits.append(hit)
            return {"success": True, "data": {"web": hits}}
        except Exception as exc:  # never raise out of a capability
            logger.warning("DeepSeek search failed: %s", exc)
            return {"success": False, "error": f"DeepSeek search failed: {exc}"}

    def image_search(self, params: Any) -> dict[str, Any]:
        try:
            if not isinstance(params, dict):
                raise ValueError("arguments must be an object")
            if not self.is_available():
                return {"success": False, "error": _missing_key_error()}
            has_url = params.get("image_url") is not None
            has_path = params.get("image_path") is not None
            if has_url and has_path:
                raise ValueError(
                    "image_url and image_path are mutually exclusive; provide only one"
                )
            has_image = has_url or has_path
            region_value = params.get("region")
            if region_value is not None and not has_image:
                raise ValueError("region is only valid with image_url or image_path")
            count = _image_count(params.get("count"))
            query = _prepare_image_query(params.get("query"), required=not has_image)
            region = (_validate_image_region(region_value)
                      if region_value is not None else None)
            if has_url:
                search_type = "image_to_image"
                image_object: dict[str, Any] = {
                    "url": _validate_image_url(params.get("image_url")),
                }
            elif has_path:
                search_type = "image_to_image"
                image_object = {"base64": _read_image_base64(params.get("image_path"))}
            else:
                search_type = "text_to_image"
                image_object = {}
            if region is not None:
                image_object["region"] = region
            payload: dict[str, Any] = {"type": search_type}
            if query is not None:
                payload["query"] = query
            payload["count"] = count
            if has_image:
                payload["image"] = image_object
            want_content = _need_content_enabled(self._get_setting)
            if want_content:
                payload["need_content"] = True
            localization = _localization(self._get_setting)
            if localization:
                payload["localization"] = localization
            data = self._post(_SEARCH_URL, payload)
            if not isinstance(data, dict):
                raise RuntimeError(f"unexpected response shape: {type(data).__name__}")
            echoed_type = data.get("type")
            if echoed_type != search_type:
                raise RuntimeError(
                    f"unexpected response type: {echoed_type!r} (wanted {search_type!r})"
                )
            rows = data.get("results")
            if not isinstance(rows, list):
                raise RuntimeError(f"unexpected results shape: {type(rows).__name__}")
            hits: list[dict[str, Any]] = []
            for row in rows:
                if not isinstance(row, dict):
                    logger.warning(
                        "skipping malformed image search result (%s)", type(row).__name__
                    )
                    continue
                image = row.get("image")
                if not isinstance(image, dict):
                    image = {}
                hit: dict[str, Any] = {
                    "position": len(hits) + 1,
                    "title": _text(row.get("title")),
                    "url": _text(row.get("url")),
                    "description": _text(row.get("summary") or row.get("snippet")),
                    "image_url": _optional_text(image.get("url")),
                    "thumbnail_url": _optional_text(image.get("thumbnail_url")),
                    "origin_url": _text(image.get("originurl")),
                    "image_alt": _text(image.get("image_alt")),
                    "rerank_score": row.get("rerank_score"),
                    "authority": row.get("authority"),
                    "date": _optional_text(row.get("date")),
                    "site_name": _optional_text(row.get("site_name")),
                    "site_icon": _optional_text(row.get("site_icon")),
                }
                if want_content:
                    content = row.get("content")
                    hit["content"] = (
                        _sanitize_json(content) if isinstance(content, list) else []
                    )
                hits.append(hit)
            return {"success": True, "data": {"type": search_type, "results": hits}}
        except Exception as exc:  # never raise out of a capability
            logger.warning("DeepSeek image search failed: %s", exc)
            return {"success": False, "error": f"DeepSeek image search failed: {exc}"}

    def extract(self, urls: list[str], **kwargs: Any) -> list[dict[str, Any]]:
        # DeepSeek's fetch endpoint is single-URL; fetch sequentially.
        # Unknown kwargs (format, include_raw, ...) are ignored per the contract.
        # A bare string is one URL, and a non-iterable is one entry: this method
        # must never raise out of a capability, even when a caller gets it wrong.
        urls = [_utf8_safe(u) if isinstance(u, str) else u for u in _coerce_urls(urls)]
        if not self.is_available():
            err = _missing_key_error()
            return [{"url": u, "title": "", "content": "", "error": err} for u in urls]
        deadline = _monotonic() + _extract_deadline(self._get_setting)
        out: list[dict[str, Any]] = []
        for url in urls:
            try:
                data = self._post(_FETCH_URL, {"url": url}, deadline)
                if not isinstance(data, dict):
                    raise RuntimeError(f"unexpected response shape: {type(data).__name__}")
                title = _text(data.get("title"))
                # Both fields hold the unescaped Markdown on purpose: Hermes
                # prefers raw_content when it derives the model-visible content
                # and when it writes its extract cache, so leaving the vendor's
                # escaping in raw_content would reintroduce it in every cached
                # and budgeted result.
                content = _utf8_safe(_unescape_markdown(_text(data.get("content"))))
                out.append(
                    {
                        "url": url,
                        "title": title,
                        "content": content,
                        "raw_content": content,
                        "metadata": {"sourceURL": url, "title": title},
                    }
                )
            except Exception as exc:
                logger.warning("DeepSeek fetch failed for %s: %s", url, exc)
                out.append(
                    {"url": url, "title": "", "content": "", "error": f"DeepSeek fetch failed: {exc}"}
                )
        return out

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "paid · per-request",
            "tag": "Search + fetch via DeepSeek's Search & Fetch tools ($0.75/1k successful requests).",
            "env_vars": [
                {
                    "key": "DEEPSEEK_API_KEY",
                    "prompt": "DeepSeek API key",
                    "url": "https://platform.deepseek.com/api_keys",
                }
            ],
        }


_IMAGE_SEARCH_DESCRIPTION = (
    "Search images through DeepSeek's Search API. Use text_to_image with a query, or "
    "image_to_image with an image_url or local image_path (exactly one), an optional "
    "auxiliary query, and an optional region to search only part of the image. Returns "
    "image hits with page URL, title, description, image_url, thumbnail_url, origin_url, "
    "image_alt, rerank_score, authority, date, site_name and site_icon; content is "
    "included only when the need_content setting is enabled. Image links are opaque "
    "strings that expire after 7 days; never rewrite them. Limits: JPEG, PNG, GIF "
    "(first frame) or WebP; 10 to 8192 px per side; image up to 32 MiB; image_url up "
    "to 8192 characters; request body up to 48 MiB. Billed $0.75 per 1,000 successful "
    "requests (failed and empty requests are free); text and image search share the "
    "100 QPS Search quota."
)

_IMAGE_SEARCH_SCHEMA = {
    "name": "deepseek_image_search",
    "description": _IMAGE_SEARCH_DESCRIPTION,
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Search query, 1 to 10,000 Unicode characters and not all whitespace; "
                    "clamped client-side at 10,000. Required for text_to_image; optional "
                    "auxiliary query for image_to_image."
                ),
            },
            "image_url": {
                "type": "string",
                "description": (
                    "HTTP or HTTPS URL of the query image, with a host and no username or "
                    "password, at most 8192 characters. Use either image_url or image_path, "
                    "not both. Supplying an image selects image_to_image."
                ),
            },
            "image_path": {
                "type": "string",
                "description": (
                    "Path to a local query image file, read and sent as image.base64 without "
                    "a data: prefix; must exist and be at most 32 MiB decoded. Use either "
                    "image_url or image_path, not both."
                ),
            },
            "region": {
                "type": "object",
                "description": (
                    "Optional crop region of the query image in relative coordinates [0, 1]; "
                    "only valid with an image. Requires x_max > x_min and y_max > y_min."
                ),
                "properties": {
                    "x_min": {"type": "number", "minimum": 0, "maximum": 1},
                    "y_min": {"type": "number", "minimum": 0, "maximum": 1},
                    "x_max": {"type": "number", "minimum": 0, "maximum": 1},
                    "y_max": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["x_min", "y_min", "x_max", "y_max"],
            },
            "count": {
                "type": "integer",
                "default": 5,
                "minimum": 1,
                "maximum": 50,
                "description": "Number of results to return, clamped to 1-50; default 5.",
            },
        },
        "required": [],
    },
}


def _image_search_available() -> bool:
    """True when the DeepSeek key resolves; never touches the network."""
    return bool(_api_key())


def _make_image_search_handler(provider: DeepSeekWebSearchProvider):
    def handler(params: Any = None, **kwargs: Any) -> str:
        try:
            if params is None:
                params = kwargs
            elif isinstance(params, str):
                try:
                    params = json.loads(params)
                except ValueError as exc:
                    raise ValueError("arguments must be a JSON object") from exc
            result = provider.image_search(params)
            try:
                return json.dumps(result, ensure_ascii=False)
            except (TypeError, ValueError) as exc:
                logger.warning("DeepSeek image search result was not JSON: %s", exc)
                return json.dumps(
                    {"success": False, "error": f"DeepSeek image search failed: {exc}"},
                    ensure_ascii=False,
                )
        except Exception as exc:  # never raise out of a capability
            logger.warning("DeepSeek image search handler failed: %s", exc)
            return json.dumps(
                {"success": False, "error": f"DeepSeek image search failed: {exc}"},
                ensure_ascii=False,
            )

    return handler


def register(ctx) -> None:
    # The settings surface (plugins.entries.<id>.settings) is what makes
    # `need_content` live: the reader is called per search, and Hermes' config
    # cache is file-signature keyed, so a settings change lands on the next
    # search without restarting the session. The manifest declares
    # requires_hermes >=0.22.0, so a supported host has this surface; the code
    # still tolerates its absence for direct imports and the validation probe.
    reader = getattr(ctx, "get_config", None)
    get_setting = (lambda key: reader(key, default=None)) if callable(reader) else None
    provider = DeepSeekWebSearchProvider(get_setting)
    ctx.register_web_search_provider(provider)
    register_tool = getattr(ctx, "register_tool", None)
    if callable(register_tool):
        register_tool(
            name="deepseek_image_search",
            toolset="deepseek_search",
            schema=_IMAGE_SEARCH_SCHEMA,
            handler=_make_image_search_handler(provider),
            check_fn=_image_search_available,
            requires_env=["DEEPSEEK_API_KEY"],
            description=_IMAGE_SEARCH_DESCRIPTION,
            emoji="🖼️",
        )
