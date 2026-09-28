"""Gerenciamento de DIDs usando o método did:web."""

from __future__ import annotations

from backend.config import get_settings


def _issuer_did() -> str:
    return f"did:web:{get_settings().did_web_domain}"


ISSUER_DID = _issuer_did()


def get_issuer_did_document() -> dict:
    """Retorna o DID Document do ITS (issuer). Servido em /.well-known/did.json."""
    from backend.did.keys import public_jwk

    did = _issuer_did()
    verification_method: dict = {
        "id": f"{did}#key-1",
        "type": "JsonWebKey2020",
        "controller": did,
    }
    jwk = public_jwk()
    if jwk is not None:
        verification_method["publicKeyJwk"] = jwk

    return {
        "@context": ["https://www.w3.org/ns/did/v1"],
        "id": did,
        "verificationMethod": [verification_method],
        "assertionMethod": [f"{did}#key-1"],
    }


def student_did(student_id: str) -> str:
    """Gera o DID did:web do aluno a partir do student_id."""
    return f"did:web:{get_settings().did_web_domain}:students:{student_id}"
