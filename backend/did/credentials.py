"""Emissão de Verifiable Credentials para domínio de habilidades."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.db.models import IssuedCredential
from backend.did.keys import sign_json, signing_available
from backend.did.registry import ISSUER_DID, student_did


_MASTERY_THRESHOLD = 0.8


def build_skill_credential(
    *,
    student_id: str,
    skill_id: str,
    course_id: str,
    mastery: float,
    issuance_date: datetime | None = None,
) -> dict:
    """Constrói o JSON do VC sem persistir. Segue W3C VC Data Model v1.1."""
    if issuance_date is None:
        issuance_date = datetime.now(timezone.utc)

    subject_did_value = student_did(student_id)
    credential = {
        "@context": [
            "https://www.w3.org/2018/credentials/v1",
            "https://w3id.org/security/suites/jws-2020/v1",
        ],
        "type": ["VerifiableCredential", "SkillMasteryCredential"],
        "issuer": ISSUER_DID,
        "issuanceDate": issuance_date.isoformat(),
        "credentialSubject": {
            "id": subject_did_value,
            "skillId": skill_id,
            "courseId": course_id,
            "mastery": round(mastery, 4),
            "masteryLevel": "proficient" if mastery >= 0.9 else "competent",
        },
    }

    # Assinatura Ed25519 (JWS destacado). Omitida se 'cryptography' indisponivel.
    if signing_available():
        proof = sign_json(credential, verification_method=f"{ISSUER_DID}#key-1")
        if proof is not None:
            credential["proof"] = proof

    return credential


def issue_if_eligible(
    *,
    db: Session,
    student_id: str,
    skill_id: str,
    course_id: str,
    mastery: float,
) -> IssuedCredential | None:
    """Emite VC se mastery >= 0.8 e ainda não existe VC para este aluno/habilidade/curso.

    Retorna o IssuedCredential criado ou None se não elegível / já emitido.
    """
    if mastery < _MASTERY_THRESHOLD:
        return None

    # Idempotência: não reemite para o mesmo aluno + habilidade + curso
    existing = (
        db.query(IssuedCredential)
        .filter(
            IssuedCredential.student_id == student_id,
            IssuedCredential.skill_id == skill_id,
            IssuedCredential.course_id == course_id,
        )
        .first()
    )
    if existing:
        return None

    vc_dict = build_skill_credential(
        student_id=student_id,
        skill_id=skill_id,
        course_id=course_id,
        mastery=mastery,
    )

    record = IssuedCredential(
        subject_did=student_did(student_id),
        student_id=student_id,
        skill_id=skill_id,
        course_id=course_id,
        mastery_at_issuance=mastery,
        credential_json=json.dumps(vc_dict, ensure_ascii=False),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record
