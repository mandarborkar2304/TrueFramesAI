import base64
import binascii
from pathlib import Path
from typing import Any

from django.conf import settings
from django.contrib.auth.models import AbstractBaseUser
from django.core.files.base import ContentFile
from django.db import transaction

from .models import Analysis

FORMAT_EXTENSIONS = {
    'JPEG': 'jpg',
    'JPG': 'jpg',
    'PNG': 'png',
    'WEBP': 'webp',
    'BMP': 'bmp',
    'TIFF': 'tiff',
    'GIF': 'gif',
}


def parse_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'on'}
    return False


def extract_image_bytes(request) -> tuple[bytes, str]:
    """Extract and size-check uploaded image bytes from multipart file or Base64 payload."""
    max_bytes = getattr(settings, 'MAX_UPLOAD_SIZE_BYTES', 10 * 1024 * 1024)

    uploaded_file = request.FILES.get('image')
    if uploaded_file is not None:
        if uploaded_file.size > max_bytes:
            raise ValueError(f'Image exceeds the maximum allowed size of {max_bytes // (1024 * 1024)} MB.')
        raw_bytes = uploaded_file.read()
        if len(raw_bytes) > max_bytes:
            raise ValueError(f'Image exceeds the maximum allowed size of {max_bytes // (1024 * 1024)} MB.')
        return raw_bytes, Path(uploaded_file.name).name[:255]

    raw_payload = request.data.get('image')
    if not isinstance(raw_payload, str) or not raw_payload.strip():
        raise ValueError('No image provided. Upload a file or send a Base64 data URI.')

    b64_part = raw_payload.split(',', 1)[1] if ',' in raw_payload else raw_payload
    if (len(b64_part) * 3) // 4 > max_bytes:
        raise ValueError(f'Image exceeds the maximum allowed size of {max_bytes // (1024 * 1024)} MB.')

    try:
        decoded = base64.b64decode(b64_part, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError('Invalid Base64 image payload.') from exc

    if len(decoded) > max_bytes:
        raise ValueError(f'Image exceeds the maximum allowed size of {max_bytes // (1024 * 1024)} MB.')

    filename = str(request.data.get('filename', 'upload'))[:255]
    return decoded, filename


def persist_analysis_record(
    *,
    user: AbstractBaseUser,
    filename: str,
    image_bytes: bytes,
    result: dict[str, Any],
) -> Analysis:
    """Persist an analysis record and its source image atomically for an authenticated user."""
    meta = result['image_metadata']
    ext = FORMAT_EXTENSIONS.get(meta['format'], 'jpg')

    with transaction.atomic():
        record = Analysis.objects.create(
            user=user,
            filename=filename,
            image_format=meta['format'],
            image_width=meta['width'],
            image_height=meta['height'],
            is_forged=result['is_forged'],
            confidence=result['confidence'],
            analysis_mode=result['analysis_mode'],
            model_version=result.get('model_version', 'forensics-v2'),
            ela_score=result['ela']['score'],
            block_score=result['block_noise']['block_score'],
            noise_score=result['block_noise']['noise_score'],
            cfa_score=result['block_noise'].get('cfa_score', 0.0),
            cnn_score=result['cnn_score'],
        )
        record.image.save(
            f'analysis_{record.id}.{ext}',
            ContentFile(image_bytes),
            save=True,
        )
    return record
