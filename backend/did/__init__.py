"""DID module — did:web + Verifiable Credentials (W3C VC Data Model v1.1)."""

from backend.did.credentials import build_skill_credential, issue_if_eligible
from backend.did.registry import ISSUER_DID, get_issuer_did_document, student_did

__all__ = [
    "ISSUER_DID",
    "get_issuer_did_document",
    "student_did",
    "issue_if_eligible",
    "build_skill_credential",
]
