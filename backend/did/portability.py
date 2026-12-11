"""Portabilidade do modelo de conhecimento via DID.

Implementa a promessa central da camada DID da arquitetura: o estudante pode
exportar seu modelo de conhecimento (assinado pelo issuer) e importa-lo em
outra instancia do ITS, que passa a usar as estimativas importadas como estado
inicial (mitigando o cold start) ate que existam interacoes locais.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from backend.db.models import KnowledgeSnapshot
from backend.did.keys import sign_json, signing_available, verify_json
from backend.did.registry import ISSUER_DID, student_did

EXPORT_TYPE = "KnowledgeModelExport"


def export_knowledge_model(
    *,
    student_id: str,
    course_id: str,
    skills: list[dict],
) -> dict:
    """Monta o documento exportavel do modelo de conhecimento (assinado se possivel).

    `skills` = [{"skill_id": str, "mastery": float, "attempts": int}, ...]
    """
    document = {
        "type": EXPORT_TYPE,
        "version": "1.0",
        "issuer": ISSUER_DID,
        "subject": student_did(student_id),
        "studentId": student_id,
        "courseId": course_id,
        "exportedAt": datetime.now(timezone.utc).isoformat(),
        "skills": [
            {
                "skillId": s["skill_id"],
                "mastery": round(float(s["mastery"]), 4),
                "attempts": int(s["attempts"]),
            }
            for s in skills
        ],
    }
    if signing_available():
        proof = sign_json(document, verification_method=f"{ISSUER_DID}#key-1")
        if proof is not None:
            document["proof"] = proof
    return document


def import_knowledge_model(
    *,
    db: Session,
    student_id: str,
    document: dict,
) -> dict:
    """Importa somente documentos verificados para o mesmo estudante.

    Retorna resumo {imported: int, updated: int, verified: bool}.
    Snapshots sao usados pelo KnowledgeTracker como estado inicial para
    habilidades sem historico local. A confianca atual se limita a chave local;
    emissores externos exigem resolucao e politica de confianca ainda nao implementadas.
    """
    if document.get("type") != EXPORT_TYPE:
        raise ValueError(f"Documento nao e um {EXPORT_TYPE}.")
    skills = document.get("skills")
    if not isinstance(skills, list):
        raise ValueError("Campo 'skills' invalido.")

    proof = document.get("proof")
    if not isinstance(proof, dict):
        raise ValueError("Documento sem prova de assinatura valida.")
    if (
        document.get("issuer") != ISSUER_DID
        or proof.get("verificationMethod") != f"{ISSUER_DID}#key-1"
        or proof.get("type") != "Ed25519Signature2020"
        or proof.get("proofPurpose") != "assertionMethod"
    ):
        raise ValueError("Emissor ou metodo de verificacao nao confiavel.")
    payload = {k: v for k, v in document.items() if k != "proof"}
    if not verify_json(payload, proof):
        raise ValueError("Assinatura invalida ou verificacao indisponivel.")
    if (
        document.get("studentId") != student_id
        or document.get("subject") != student_did(student_id)
    ):
        raise ValueError("Sujeito do documento nao corresponde ao estudante de destino.")

    course_id = document.get("courseId")
    if not isinstance(course_id, str) or not course_id.strip() or len(course_id) > 120:
        raise ValueError("Campo 'courseId' invalido.")
    source_did = document["issuer"]

    # Valida o lote inteiro antes de qualquer alteracao na sessao.
    seen = set()
    for item in skills:
        if not isinstance(item, dict):
            raise ValueError("Habilidade invalida.")
        skill_id, mastery = item.get("skillId"), item.get("mastery")
        if (
            not isinstance(skill_id, str) or not skill_id.strip() or len(skill_id) > 120
            or skill_id in seen
            or isinstance(mastery, bool) or not isinstance(mastery, (int, float))
            or not 0 <= mastery <= 1
        ):
            raise ValueError("Habilidade duplicada ou dominio invalido.")
        seen.add(skill_id)

    imported = 0
    updated = 0
    for item in skills:
        skill_id = item.get("skillId")
        mastery = item.get("mastery")
        existing = (
            db.query(KnowledgeSnapshot)
            .filter(
                KnowledgeSnapshot.student_id == student_id,
                KnowledgeSnapshot.course_id == course_id,
                KnowledgeSnapshot.skill_id == skill_id,
            )
            .first()
        )
        if existing:
            existing.mastery = float(mastery)
            existing.source_did = source_did
            existing.verified = True
            updated += 1
        else:
            db.add(
                KnowledgeSnapshot(
                    student_id=student_id,
                    course_id=course_id,
                    skill_id=skill_id,
                    mastery=float(mastery),
                    source_did=source_did,
                    verified=True,
                )
            )
            imported += 1
    db.commit()
    return {"imported": imported, "updated": updated, "verified": True}
