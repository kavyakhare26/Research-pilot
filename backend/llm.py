"""Gemini API client with PostgreSQL prompt caching and Pydantic JSON validation + retry."""

import hashlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.models import LLMCache

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

_CLIENT_LOCK = __import__("threading").Lock()
_GENAI_CLIENT: Optional[genai.Client] = None
_GENAI_API_KEY: str = ""


class LLMConfigurationError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or unconfigured."""


class LLMValidationError(RuntimeError):
    """Raised when Gemini output fails JSON parsing or Pydantic validation after retry."""


class LLMQuotaExceededError(RuntimeError):
    """Raised when Gemini returns 429 / quota exhaustion after bounded retries."""


def _compute_cache_key(
    model: str,
    purpose: str,
    system_instruction: str,
    prompt: str,
    temperature: float,
    response_mime_type: str,
) -> Tuple[str, str]:
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    raw = json.dumps(
        {
            "model": model,
            "purpose": purpose,
            "system_instruction": system_instruction,
            "prompt": prompt,
            "temperature": temperature,
            "response_mime_type": response_mime_type,
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest(), prompt_hash


def _get_genai_client() -> genai.Client:
    """Reuse a single GenAI client per API key to avoid leaking httpx connection pools and TLS buffers."""
    global _GENAI_CLIENT, _GENAI_API_KEY
    settings = get_settings()
    api_key = (settings.GEMINI_API_KEY or "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise LLMConfigurationError(
            "GEMINI_API_KEY is not configured. Add a valid key to your .env file."
        )
    if _GENAI_CLIENT is not None and _GENAI_API_KEY == api_key:
        return _GENAI_CLIENT
    with _CLIENT_LOCK:
        if _GENAI_CLIENT is None or _GENAI_API_KEY != api_key:
            _GENAI_CLIENT = genai.Client(api_key=api_key)
            _GENAI_API_KEY = api_key
    return _GENAI_CLIENT


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _extract_retry_after_seconds(exc: Exception) -> Optional[float]:
    """Honor HTTP Retry-After headers or explicit retry hints from API 429 responses."""
    resp = getattr(exc, "response", None)
    headers = getattr(exc, "headers", None) or (getattr(resp, "headers", None) if resp is not None else None)
    if headers:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                return min(60.0, max(1.0, float(str(raw).strip())))
            except ValueError:
                pass
    match = re.search(r"retry(?:\s+after|\s+in)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s", str(exc), flags=re.IGNORECASE)
    if match:
        try:
            return min(60.0, max(1.0, float(match.group(1))))
        except ValueError:
            pass
    return None


def _is_quota_or_rate_error(exc: Exception) -> bool:
    err_msg = str(exc).lower()
    return any(tok in err_msg for tok in ("429", "rate", "quota", "resource_exhausted", "too many requests"))


def cached_generate_text(
    db: Session,
    *,
    purpose: str,
    prompt: str,
    system_instruction: str = "",
    temperature: float = 0.1,
    response_mime_type: str = "text/plain",
) -> Tuple[str, bool]:
    """Call Gemini with deterministic SHA-256 caching in PostgreSQL (llm_cache)."""
    settings = get_settings()
    model = settings.GEMINI_MODEL
    cache_key, prompt_hash = _compute_cache_key(
        model=model,
        purpose=purpose,
        system_instruction=system_instruction,
        prompt=prompt,
        temperature=temperature,
        response_mime_type=response_mime_type,
    )

    existing = db.get(LLMCache, cache_key)
    if existing is not None:
        logger.info("[llm] cache hit purpose=%s model=%s", purpose, model)
        return existing.response_text, True

    try:
        client = _get_genai_client()
    except LLMConfigurationError:
        raise

    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type=response_mime_type,
        system_instruction=system_instruction or None,
    )

    max_retries = 3
    last_exc: Optional[Exception] = None
    active_model = model
    text = ""
    for attempt in range(1, max_retries + 2):  # 1 initial call + up to 3 retries
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=prompt,
                config=config,
            )
            text = (response.text or "").strip()
            if text:
                logger.info("[llm] response received purpose=%s model=%s chars=%d", purpose, active_model, len(text))
                break
            last_exc = RuntimeError(f"Gemini returned an empty response for purpose={purpose}")
        except Exception as exc:
            last_exc = exc
            err_msg = str(exc).lower()
            if ("404" in err_msg or "not_found" in err_msg) and active_model != "gemini-3.5-flash-lite":
                logger.warning("Model '%s' returned 404; falling back to 'gemini-3.5-flash-lite'.", active_model)
                active_model = "gemini-3.5-flash-lite"
                continue
            is_quota = _is_quota_or_rate_error(exc)
            is_transient = any(tok in err_msg for tok in ("503", "unavailable", "timeout", "timed out"))
            if attempt <= max_retries and (is_quota or is_transient):
                retry_after = _extract_retry_after_seconds(exc)
                delay = retry_after if retry_after is not None else float(2 ** attempt)  # 2s, 4s, 8s
                logger.warning(
                    "[llm] retryable error (%s) retry=%d/%d purpose=%s delay=%.1fs",
                    "quota/429" if is_quota else "transient",
                    attempt,
                    max_retries,
                    purpose,
                    delay,
                )
                time.sleep(delay)
                continue
            if is_quota:
                logger.warning("[llm] API quota exceeded after retries for purpose=%s: %s", purpose, exc)
                raise LLMQuotaExceededError("API quota exceeded") from exc
            logger.exception("Gemini API call failed for purpose=%s", purpose)
            raise RuntimeError(f"Gemini API request failed: {exc}") from exc

        if attempt <= max_retries:
            time.sleep(1.5)

    if not text:
        if last_exc and _is_quota_or_rate_error(last_exc):
            raise LLMQuotaExceededError("API quota exceeded") from last_exc
        raise RuntimeError(str(last_exc or f"Gemini returned an empty response for purpose={purpose}"))

    cache_entry = LLMCache(
        cache_key=cache_key,
        model=model,
        purpose=purpose,
        prompt_hash=prompt_hash,
        response_text=text,
    )
    db.merge(cache_entry)
    db.commit()
    return text, False


def _parse_and_validate(raw_text: str, schema_cls: Type[T]) -> T:
    cleaned = _strip_json_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        obj_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if not obj_match:
            raise
        data = json.loads(obj_match.group(1))
    return schema_cls.model_validate(data)


def cached_generate_json(
    db: Session,
    *,
    purpose: str,
    prompt: str,
    schema_cls: Type[T],
    system_instruction: str = "",
    temperature: float = 0.0,
) -> Tuple[T, bool, bool]:
    """Generate JSON from Gemini, validate with Pydantic, and retry once on failure.

    Returns:
        (validated_model, used_cache, did_retry)
    """
    raw_text, cached = cached_generate_text(
        db,
        purpose=purpose,
        prompt=prompt,
        system_instruction=system_instruction,
        temperature=temperature,
        response_mime_type="application/json",
    )

    try:
        parsed = _parse_and_validate(raw_text, schema_cls)
        return parsed, cached, False
    except (json.JSONDecodeError, ValidationError) as first_err:
        logger.warning("Initial JSON validation failed for %s: %s. Retrying once.", purpose, first_err)
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
        retry_prompt = (
            "Your previous response was invalid JSON or did not match the required Pydantic schema.\n"
            f"Validation error:\n{first_err}\n\n"
            f"Required JSON schema:\n{schema_json}\n\n"
            f"Previous invalid output:\n{raw_text}\n\n"
            "Return ONLY valid JSON conforming strictly to the schema. No markdown fences or commentary."
        )
        retry_text, retry_cached = cached_generate_text(
            db,
            purpose=f"{purpose}_retry",
            prompt=retry_prompt,
            system_instruction=system_instruction,
            temperature=0.0,
            response_mime_type="application/json",
        )
        try:
            parsed_retry = _parse_and_validate(retry_text, schema_cls)
            return parsed_retry, (cached and retry_cached), True
        except (json.JSONDecodeError, ValidationError) as second_err:
            raise LLMValidationError(
                f"LLM output failed JSON/Pydantic validation after retry: {second_err}"
            ) from second_err


# ============================================================================
# Gemini Vision (Figure / Table / Page Image Understanding)
# ============================================================================

DEFAULT_VISION_PROMPT = (
    "Inspect this image from a scientific research paper and extract all visual data as JSON.\n"
    "Return ONLY valid JSON with these exact keys:\n"
    '- "type": "figure" or "table" (or "other")\n'
    '- "description": short 1-3 sentence description of what the figure or table shows\n'
    '- "axis_labels": object or list of axis labels and units (e.g. {"x": "...", "y": "..."} or [])\n'
    '- "legend": list of legend entries/series names ([] if none)\n'
    '- "visible_numbers": list of EVERY visible number, metric, tick value, or score with its label '
    '(e.g. [{"label": "RoBERTa F1", "value": "94.2%"}])\n'
    '- "table_rows": if this is a table, list of rows as JSON objects (or arrays); otherwise []\n'
    "If the image contains no readable text, numbers, chart, or table, return empty strings/lists."
)


def _guess_image_mime_type(image_path: Path) -> str:
    suffix = image_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    if suffix == ".gif":
        return "image/gif"
    return "image/png"


def _empty_vision_result(default_type: str = "figure", *, raw_text: str = "", parse_error: bool = False) -> Dict[str, Any]:
    return {
        "type": default_type,
        "description": raw_text[:4000] if (parse_error and raw_text) else "",
        "axis_labels": [],
        "legend": [],
        "visible_numbers": [],
        "table_rows": [],
        "empty": not bool(raw_text.strip()),
        "parse_error": parse_error,
    }


def _merge_vision_dicts(items: List[Dict[str, Any]], default_type: str) -> Dict[str, Any]:
    """Merge a list of vision objects (e.g. when a page contains two tables or figures)."""
    descriptions: List[str] = []
    axis_labels: List[Any] = []
    legend: List[str] = []
    visible_numbers: List[Any] = []
    table_rows: List[Any] = []
    merged_type = default_type

    for item in items:
        if not isinstance(item, dict):
            continue
        t = str(item.get("type") or "").strip().lower()
        if t == "table":
            merged_type = "table"
        elif t == "figure" and merged_type != "table":
            merged_type = "figure"
        if item.get("description"):
            descriptions.append(str(item["description"]).strip())
        ax = item.get("axis_labels")
        if ax:
            axis_labels.append(ax)
        lg = item.get("legend")
        if isinstance(lg, list):
            legend.extend(str(x) for x in lg if x)
        vn = item.get("visible_numbers")
        if isinstance(vn, list):
            visible_numbers.extend(vn)
        tr = item.get("table_rows")
        if isinstance(tr, list):
            if tr:
                merged_type = "table"
            table_rows.extend(tr)

    return {
        "type": merged_type,
        "description": " | ".join(descriptions),
        "axis_labels": axis_labels[0] if len(axis_labels) == 1 else axis_labels,
        "legend": legend,
        "visible_numbers": visible_numbers,
        "table_rows": table_rows,
    }


def _safe_parse_vision_json(raw_text: str, default_type: str = "figure") -> Dict[str, Any]:
    """Parse Gemini vision JSON output without crashing on invalid JSON, lists, or empty text."""
    cleaned = _strip_json_fences(raw_text or "")
    if not cleaned:
        return _empty_vision_result(default_type, raw_text="", parse_error=False)

    parsed_obj: Any = None
    try:
        parsed_obj = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try salvaging a JSON object or array embedded in surrounding prose
        obj_match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if obj_match:
            try:
                parsed_obj = json.loads(obj_match.group(0))
            except json.JSONDecodeError:
                parsed_obj = None

    if isinstance(parsed_obj, list):
        dict_items = [x for x in parsed_obj if isinstance(x, dict)]
        if dict_items:
            parsed_obj = _merge_vision_dicts(dict_items, default_type)

    if not isinstance(parsed_obj, dict):
        return _empty_vision_result(default_type, raw_text=cleaned, parse_error=True)

    raw_type = str(parsed_obj.get("type") or default_type).strip().lower()
    norm_type = raw_type if raw_type in {"figure", "table"} else default_type

    description = str(parsed_obj.get("description") or "").strip()
    axis_labels = parsed_obj.get("axis_labels")
    if not isinstance(axis_labels, (dict, list)):
        axis_labels = [str(axis_labels)] if axis_labels else []

    legend = parsed_obj.get("legend")
    if not isinstance(legend, list):
        legend = [str(legend)] if legend else []

    visible_numbers = parsed_obj.get("visible_numbers")
    if not isinstance(visible_numbers, list):
        visible_numbers = [visible_numbers] if visible_numbers is not None else []

    table_rows = parsed_obj.get("table_rows")
    if not isinstance(table_rows, list):
        table_rows = []

    is_empty = not any([description, axis_labels, legend, visible_numbers, table_rows])
    return {
        "type": norm_type,
        "description": description,
        "axis_labels": axis_labels,
        "legend": legend,
        "visible_numbers": visible_numbers,
        "table_rows": table_rows,
        "empty": is_empty,
        "parse_error": False,
    }


def cached_analyze_image(
    db: Session,
    *,
    image_path: Optional[Path] = None,
    image_bytes: Optional[bytes] = None,
    mime_type: Optional[str] = None,
    image_type: str = "figure",
    purpose: str = "vision_extract_v1",
    prompt: Optional[str] = None,
    temperature: float = 0.0,
    force: bool = False,
) -> Tuple[Dict[str, Any], bool]:
    """Analyze image bytes (or disk path) with Gemini Vision, caching by SHA-256 hash and retrying on 429."""
    img_label = Path(image_path).name if image_path else "db_image"
    resolved_bytes = image_bytes
    resolved_mime = mime_type
    if not resolved_bytes and image_path is not None:
        img_file = Path(image_path)
        if not img_file.exists():
            raise FileNotFoundError(f"Missing image file: {img_file.name}")
        resolved_bytes = img_file.read_bytes()
        resolved_mime = resolved_mime or _guess_image_mime_type(img_file)
    if not resolved_bytes:
        return _empty_vision_result(image_type), False

    settings = get_settings()
    model = settings.GEMINI_MODEL
    active_prompt = prompt or DEFAULT_VISION_PROMPT
    image_hash = hashlib.sha256(resolved_bytes).hexdigest()

    cache_raw = json.dumps(
        {
            "model": model,
            "purpose": purpose,
            "prompt": active_prompt,
            "image_hash": image_hash,
            "temperature": temperature,
        },
        sort_keys=True,
    )
    cache_key = hashlib.sha256(cache_raw.encode("utf-8")).hexdigest()

    existing = None if force else db.get(LLMCache, cache_key)
    if existing is not None:
        return _safe_parse_vision_json(existing.response_text, default_type=image_type), True

    client = _get_genai_client()
    from backend.ingest import compress_image_bytes

    send_bytes, send_mime = compress_image_bytes(
        resolved_bytes,
        mime_type=resolved_mime or "image/png",
        max_dim=settings.MAX_IMAGE_DIMENSION,
    )
    del resolved_bytes
    image_part = types.Part.from_bytes(data=send_bytes, mime_type=send_mime)
    del send_bytes
    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="application/json",
    )

    max_retries = 3
    active_model = model
    raw_text = ""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 2):
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=[image_part, active_prompt],
                config=config,
            )
            raw_text = (response.text or "").strip()
            if raw_text:
                logger.info("[llm] vision response received label=%s model=%s", img_label, active_model)
                break
            logger.warning("Gemini Vision returned empty text on attempt %d/%d for %s", attempt, max_retries + 1, img_label)
        except Exception as exc:
            last_exc = exc
            err_msg = str(exc).lower()
            if ("404" in err_msg or "not_found" in err_msg) and active_model != "gemini-3.5-flash-lite":
                logger.warning("Vision model '%s' returned 404; falling back to 'gemini-3.5-flash-lite'.", active_model)
                active_model = "gemini-3.5-flash-lite"
                continue
            is_quota = _is_quota_or_rate_error(exc)
            is_transient = any(tok in err_msg for tok in ("503", "unavailable", "timeout", "timed out"))
            if attempt <= max_retries and (is_quota or is_transient):
                retry_after = _extract_retry_after_seconds(exc)
                delay = retry_after if retry_after is not None else float(2 ** attempt)
                logger.warning(
                    "Gemini Vision %s on attempt %d/%d for %s. Retrying in %.1fs.",
                    "quota/429" if is_quota else "transient error",
                    attempt,
                    max_retries,
                    img_label,
                    delay,
                )
                time.sleep(delay)
                continue
            if is_quota:
                raise LLMQuotaExceededError("API quota exceeded") from exc
            logger.warning("Gemini Vision call failed for %s: %s", img_label, exc)
            raise RuntimeError(f"Vision API error: {exc}") from exc

        if attempt <= max_retries:
            time.sleep(1.5)

    if not raw_text:
        if last_exc and _is_quota_or_rate_error(last_exc):
            raise LLMQuotaExceededError("API quota exceeded") from last_exc
        return _empty_vision_result(image_type), False

    parsed = _safe_parse_vision_json(raw_text, default_type=image_type)
    # Only persist non-empty responses in llm_cache (store image_hash in prompt_hash)
    if not parsed.get("empty"):
        cache_entry = LLMCache(
            cache_key=cache_key,
            model=model,
            purpose=purpose,
            prompt_hash=image_hash,
            response_text=raw_text,
        )
        db.merge(cache_entry)
        db.commit()

    return parsed, False


def analyze_paper_images(
    db: Session,
    images: Sequence[Any],
    *,
    max_images: Optional[int] = None,
    delay_seconds: float = 0.5,
) -> List[Dict[str, Any]]:
    """Process one paper's extracted images sequentially up to MAX_IMAGES_PER_PAPER."""
    settings = get_settings()
    cap = max_images if max_images is not None else settings.MAX_IMAGES_PER_PAPER

    # Prefer full-page renders (which include captions and axis text) before embedded crops
    prioritized = sorted(
        images,
        key=lambda img: (0 if getattr(img, "source_kind", "") == "page_render" else 1, getattr(img, "page_number", 0)),
    )[:cap]

    results: List[Dict[str, Any]] = []
    for idx, img in enumerate(prioritized):
        img_path = Path(getattr(img, "image_path", img))
        page_num = getattr(img, "page_number", 1)
        img_type = getattr(img, "image_type", "figure")
        analysis, was_cached = cached_analyze_image(db, image_path=img_path, image_type=img_type)
        results.append(
            {
                "page_number": page_num,
                "image_path": str(img_path),
                "source_kind": getattr(img, "source_kind", "page_render"),
                "cached": was_cached,
                "analysis": analysis,
            }
        )
        if not was_cached and delay_seconds > 0 and idx + 1 < len(prioritized):
            time.sleep(delay_seconds)

    return results


SCANNED_PAGE_OCR_PROMPT = (
    "This is a scanned PDF page from a scientific research paper with little or no embedded text layer.\n"
    "Read all readable text, headings, equations, figure captions, and table data on this page.\n"
    "Return ONLY valid JSON with these keys:\n"
    '- "type": "other"\n'
    '- "description": full transcribed text of the page in reading order (empty string if blank/unreadable)\n'
    '- "axis_labels": []\n'
    '- "legend": []\n'
    '- "visible_numbers": list of any key numbers/metrics on the page\n'
    '- "table_rows": list of table rows as JSON objects if the page contains a table, else []'
)


def cached_ocr_scanned_page(
    db: Session,
    *,
    image_path: Optional[Path] = None,
    image_bytes: Optional[bytes] = None,
    mime_type: Optional[str] = None,
) -> Tuple[str, bool]:
    """Read text from a rendered scanned PDF page using Gemini Vision (cached by image hash)."""
    analysis, was_cached = cached_analyze_image(
        db,
        image_path=image_path,
        image_bytes=image_bytes,
        mime_type=mime_type,
        image_type="scanned_page",
        purpose="vision_ocr_v1",
        prompt=SCANNED_PAGE_OCR_PROMPT,
    )
    if analysis.get("empty"):
        return "", was_cached

    parts: List[str] = []
    if analysis.get("description"):
        parts.append(str(analysis["description"]).strip())
    if analysis.get("table_rows"):
        parts.append("Table Rows: " + json.dumps(analysis["table_rows"], ensure_ascii=False))
    return "\n\n".join(p for p in parts if p).strip(), was_cached


def cached_ask_image(
    db: Session,
    *,
    image_bytes: bytes,
    mime_type: str,
    question: str,
    context_text: str = "",
    purpose: str = "vision_ask_v1",
    temperature: float = 0.1,
) -> Tuple[str, bool]:
    """Ask a question about an image using Gemini Vision, cached by image+question hash."""
    settings = get_settings()
    model = settings.GEMINI_MODEL
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    context_hash = hashlib.sha256((context_text or "").encode("utf-8")).hexdigest()

    prompt_parts = [
        "Answer the user's question based strictly on the provided image"
        + (" and the supporting paper context below." if context_text else "."),
        "Quote exact numbers, labels, or table values you see in the image.",
        'If the image and context do not contain enough information to answer, reply with exactly: I don\'t know',
    ]
    if context_text:
        prompt_parts.append(f"\nSupporting context:\n{context_text[:6000]}")
    prompt_parts.append(f"\nQuestion: {question.strip()}")
    full_prompt = "\n".join(prompt_parts)

    cache_raw = json.dumps(
        {
            "model": model,
            "purpose": purpose,
            "question": question.strip(),
            "image_hash": image_hash,
            "context_hash": context_hash,
            "temperature": temperature,
        },
        sort_keys=True,
    )
    cache_key = hashlib.sha256(cache_raw.encode("utf-8")).hexdigest()

    existing = db.get(LLMCache, cache_key)
    if existing is not None:
        logger.info("[llm] cache hit purpose=%s model=%s", purpose, model)
        return existing.response_text, True

    client = _get_genai_client()
    from backend.ingest import compress_image_bytes

    send_bytes, send_mime = compress_image_bytes(
        image_bytes,
        mime_type=mime_type or "image/png",
        max_dim=settings.MAX_IMAGE_DIMENSION,
    )
    del image_bytes
    image_part = types.Part.from_bytes(data=send_bytes, mime_type=send_mime)
    del send_bytes
    config = types.GenerateContentConfig(
        temperature=temperature,
        response_mime_type="text/plain",
    )

    max_attempts = 4
    active_model = model
    answer = ""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=[image_part, full_prompt],
                config=config,
            )
            answer = (response.text or "").strip()
            if answer:
                break
            last_exc = RuntimeError("Gemini Vision returned an empty answer.")
        except Exception as exc:
            last_exc = exc
            err_msg = str(exc).lower()
            if ("404" in err_msg or "not_found" in err_msg) and active_model != "gemini-3.5-flash-lite":
                active_model = "gemini-3.5-flash-lite"
                continue
            is_retryable = any(
                tok in err_msg for tok in ("429", "rate", "quota", "resource_exhausted", "503", "unavailable", "timeout")
            )
            if attempt < max_attempts and is_retryable:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Gemini Vision Q&A failed: {exc}") from exc
        if attempt < max_attempts:
            time.sleep(1.5)

    if not answer:
        raise RuntimeError(str(last_exc or "Gemini Vision Q&A returned an empty answer."))

    db.merge(
        LLMCache(
            cache_key=cache_key,
            model=model,
            purpose=purpose,
            prompt_hash=image_hash,
            response_text=answer,
        )
    )
    db.commit()
    return answer, False


def cached_understand_audio(
    db: Session,
    *,
    audio_bytes: bytes,
    mime_type: str = "audio/webm",
    purpose: str = "audio_understand_v1",
) -> Dict[str, str]:
    """Transcribe and clarify a spoken research question with Gemini multimodal audio (cached by audio SHA-256)."""
    settings = get_settings()
    model = settings.GEMINI_MODEL
    clean_mime = (mime_type or "audio/webm").split(";")[0].strip() or "audio/webm"
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
    prompt = (
        "Listen to the user's spoken audio and return ONLY valid JSON with keys:\n"
        '- "transcript": exact verbatim transcript\n'
        '- "understood_problem": clean, concise research question or problem statement\n'
        '- "detected_language": language name (e.g. "English")'
    )
    cache_key = hashlib.sha256(
        json.dumps({"model": model, "purpose": purpose, "audio_hash": audio_hash}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    existing = db.get(LLMCache, cache_key)
    if existing is not None:
        try:
            data = json.loads(_strip_json_fences(existing.response_text))
            if isinstance(data, dict):
                return {
                    "transcript": str(data.get("transcript") or ""),
                    "understood_problem": str(data.get("understood_problem") or data.get("transcript") or ""),
                    "detected_language": str(data.get("detected_language") or "English"),
                }
        except Exception:
            pass

    client = _get_genai_client()
    audio_part = types.Part.from_bytes(data=audio_bytes, mime_type=clean_mime)
    config = types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")

    raw_text = ""
    active_model = model
    for attempt in range(1, 5):
        try:
            response = client.models.generate_content(
                model=active_model,
                contents=[audio_part, prompt],
                config=config,
            )
            raw_text = (response.text or "").strip()
            if raw_text:
                break
        except Exception as exc:
            err_msg = str(exc).lower()
            if ("404" in err_msg or "not_found" in err_msg) and active_model != "gemini-3.5-flash-lite":
                active_model = "gemini-3.5-flash-lite"
                continue
            if "invalid_argument" in err_msg or "400" in err_msg:
                raise ValueError("Could not process audio recording. Please hold the mic for 1–2 seconds and try again.") from exc
            if attempt < 4 and any(t in err_msg for t in ("429", "rate", "quota", "resource_exhausted", "503", "timeout")):
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Audio understanding failed: {exc}") from exc

    parsed = json.loads(_strip_json_fences(raw_text))
    db.merge(
        LLMCache(
            cache_key=cache_key,
            model=model,
            purpose=purpose,
            prompt_hash=audio_hash,
            response_text=raw_text,
        )
    )
    db.commit()
    return {
        "transcript": str(parsed.get("transcript") or ""),
        "understood_problem": str(parsed.get("understood_problem") or parsed.get("transcript") or ""),
        "detected_language": str(parsed.get("detected_language") or "English"),
    }
