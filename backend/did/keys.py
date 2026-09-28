"""Chave Ed25519 do issuer para assinatura de Verifiable Credentials.

Se o pacote `cryptography` nao estiver instalado, `signing_available()` retorna
False e os VCs sao emitidos sem `proof` (comportamento anterior do MVP).
A chave privada e gerada uma unica vez e persistida em data/issuer_ed25519.pem.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path

from backend.config import DATA_DIR

logger = logging.getLogger(__name__)

_KEY_PATH = DATA_DIR / "issuer_ed25519.pem"

try:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )
    _CRYPTO_AVAILABLE = True
except ImportError:  # pragma: no cover - depende do ambiente
    _CRYPTO_AVAILABLE = False
    logger.warning(
        "Pacote 'cryptography' indisponivel — VCs serao emitidos sem proof."
    )

_private_key = None


def signing_available() -> bool:
    return _CRYPTO_AVAILABLE


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _load_or_create_key():
    """Carrega a chave privada persistida ou gera uma nova."""
    global _private_key
    if _private_key is not None:
        return _private_key

    if _KEY_PATH.exists():
        _private_key = serialization.load_pem_private_key(
            _KEY_PATH.read_bytes(), password=None
        )
    else:
        _private_key = Ed25519PrivateKey.generate()
        _KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
        _KEY_PATH.write_bytes(
            _private_key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.PKCS8,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
        logger.info("Nova chave Ed25519 do issuer gerada em %s", _KEY_PATH)
    return _private_key


def public_jwk() -> dict | None:
    """Retorna a chave publica no formato JWK (para o DID Document)."""
    if not _CRYPTO_AVAILABLE:
        return None
    key = _load_or_create_key()
    public: Ed25519PublicKey = key.public_key()
    raw = public.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return {"kty": "OKP", "crv": "Ed25519", "x": _b64url(raw)}


def sign_json(payload: dict, verification_method: str) -> dict | None:
    """Assina o JSON canonico do payload e retorna o bloco `proof` (JWS destacado).

    Formato compativel com Ed25519Signature2020 simplificado: o JWS cobre o
    documento serializado de forma canonica (chaves ordenadas, sem espacos).
    """
    if not _CRYPTO_AVAILABLE:
        return None
    key = _load_or_create_key()

    protected = _b64url(
        json.dumps({"alg": "EdDSA", "b64": False, "crit": ["b64"]}).encode()
    )
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    signing_input = protected.encode("ascii") + b"." + canonical
    signature = key.sign(signing_input)
    jws = f"{protected}..{_b64url(signature)}"

    from datetime import datetime, timezone

    return {
        "type": "Ed25519Signature2020",
        "created": datetime.now(timezone.utc).isoformat(),
        "verificationMethod": verification_method,
        "proofPurpose": "assertionMethod",
        "jws": jws,
    }


def verify_json(payload: dict, proof: dict) -> bool:
    """Verifica o `proof` de um documento assinado por `sign_json`."""
    if not _CRYPTO_AVAILABLE:
        return False
    try:
        key = _load_or_create_key().public_key()
        protected_b64, _, signature_b64 = proof["jws"].partition("..")
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        signing_input = protected_b64.encode("ascii") + b"." + canonical
        padded = signature_b64 + "=" * (-len(signature_b64) % 4)
        key.verify(base64.urlsafe_b64decode(padded), signing_input)
        return True
    except Exception:
        return False
