"""Regressao da fronteira DID; SQLite e chaves somente em memoria.

Executar: python -B -m unittest discover -s tests -p test_portability_security.py -v
"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.db.base import Base
from backend.db.models import KnowledgeSnapshot, StudentInteraction
from backend.did import keys
from backend.did.portability import export_knowledge_model, import_knowledge_model
from backend.did.registry import ISSUER_DID
from backend.kt.tracker import KnowledgeTracker


class PortabilitySecurityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.key_path = Path(self.tmp.name) / "issuer.pem"
        for name, value in [
            ("_private_key", Ed25519PrivateKey.generate()),
            ("_KEY_PATH", self.key_path),
        ]:
            patcher = patch.object(keys, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        engine = create_engine("sqlite:///:memory:")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.db = Session(engine)
        self.addCleanup(self.db.close)
        with patch("backend.kt.tracker.DKTInference") as inference:
            inference.return_value.available = False
            self.tracker = KnowledgeTracker()
        self.doc = export_knowledge_model(
            student_id="alice", course_id="python",
            skills=[{"skill_id": "loops", "mastery": .81, "attempts": 5}],
        )

    def tearDown(self):
        self.assertFalse(self.key_path.exists(), "Teste nao deve persistir chave")

    def import_doc(self, document=None, student_id="alice"):
        return import_knowledge_model(
            db=self.db, student_id=student_id,
            document=self.doc if document is None else document,
        )

    def resign(self, document):
        document.pop("proof", None)
        document["proof"] = keys.sign_json(document, f"{ISSUER_DID}#key-1")
        return document

    def assert_rejected_without_writes(self, document, student_id="alice"):
        with self.assertRaises(ValueError):
            self.import_doc(document, student_id)
        self.assertFalse(self.db.new)
        self.assertFalse(self.db.dirty)
        self.db.commit()  # Uma futura operacao nao pode persistir alteracoes parciais.
        self.assertEqual(self.db.query(KnowledgeSnapshot).count(), 0)

    def test_valid_signature_roundtrip_update_and_course_isolation(self):
        self.assertEqual(self.import_doc(), {"imported": 1, "updated": 0, "verified": True})
        self.assertEqual(self.import_doc(), {"imported": 0, "updated": 1, "verified": True})
        self.assertEqual(self.db.query(KnowledgeSnapshot).count(), 1)
        self.assertEqual(self.tracker.get_mastery(
            db=self.db, student_id="alice", course_id="python", skill_id="loops"), .81)
        state = self.tracker.get_knowledge_state(
            db=self.db, student_id="alice", course_id="python")
        self.assertEqual(state.skills["loops"].mastery, .81)
        for student, course in [("bob", "python"), ("alice", "other")]:
            self.assertEqual(self.tracker.get_mastery(
                db=self.db, student_id=student, course_id=course, skill_id="loops"), .5)

    def test_tampered_payload_does_not_insert(self):
        for field in ["mastery", "course", "subject"]:
            with self.subTest(field=field):
                doc = deepcopy(self.doc)
                if field == "mastery":
                    doc["skills"][0]["mastery"] = .99
                elif field == "course":
                    doc["courseId"] = "another-course"
                else:
                    doc["subject"] = "did:web:attacker"
                self.assert_rejected_without_writes(doc)

    def test_invalid_signature_cannot_overwrite_verified_snapshot(self):
        self.import_doc()
        doc = deepcopy(self.doc)
        doc["skills"][0]["mastery"] = .99
        with self.assertRaises(ValueError):
            self.import_doc(doc)
        self.db.commit()
        snap = self.db.query(KnowledgeSnapshot).one()
        self.assertEqual(snap.mastery, .81)
        self.assertTrue(snap.verified)

    def test_missing_malformed_or_foreign_proof_is_rejected(self):
        for proof in [None, {}, "not-a-proof", {**self.doc["proof"], "jws": "invalid"}]:
            with self.subTest(proof=proof):
                doc = deepcopy(self.doc)
                doc["proof"] = proof
                self.assert_rejected_without_writes(doc)
        with patch.object(keys, "_private_key", Ed25519PrivateKey.generate()):
            foreign = self.resign(deepcopy(self.doc))
        self.assert_rejected_without_writes(foreign)

    def test_unavailable_verifier_rejects(self):
        with patch.object(keys, "_CRYPTO_AVAILABLE", False):
            self.assert_rejected_without_writes(self.doc)

    def test_signed_identity_and_trust_metadata_must_match(self):
        self.assert_rejected_without_writes(self.doc, student_id="bob")
        for field, value in [("subject", "did:web:elsewhere:alice"),
                             ("studentId", "bob"), ("issuer", "did:web:untrusted")]:
            doc = self.resign({**deepcopy(self.doc), field: value})
            self.assert_rejected_without_writes(doc)
        for field, value in [("verificationMethod", "did:web:other#key"),
                             ("proofPurpose", "authentication"), ("type", "unknown")]:
            doc = deepcopy(self.doc)
            doc["proof"][field] = value
            self.assert_rejected_without_writes(doc)

    def test_entire_signed_batch_validated_before_any_write(self):
        for mastery in [None, True, "0.9", -0.1, 1.1, float("nan"), float("inf")]:
            with self.subTest(mastery=mastery):
                doc = deepcopy(self.doc)
                doc["skills"].append({"skillId": "second", "mastery": mastery})
                self.assert_rejected_without_writes(self.resign(doc))
        for course in [None, "", " ", 123, "c" * 121]:
            self.assert_rejected_without_writes(self.resign({**deepcopy(self.doc), "courseId": course}))
        for item in [None, {}, {"skillId": "loops", "mastery": .5}]:
            doc = deepcopy(self.doc)
            doc["skills"].append(item)
            self.assert_rejected_without_writes(self.resign(doc))

    def test_unverified_legacy_snapshot_is_preserved_but_not_used(self):
        self.db.add(KnowledgeSnapshot(student_id="alice", course_id="python",
                    skill_id="loops", mastery=.99, source_did=ISSUER_DID, verified=False))
        self.db.commit()
        self.assertEqual(self.tracker.get_mastery(
            db=self.db, student_id="alice", course_id="python", skill_id="loops"), .5)
        state = self.tracker.get_knowledge_state(
            db=self.db, student_id="alice", course_id="python")
        self.assertNotIn("loops", state.skills)
        self.assertEqual(self.db.query(KnowledgeSnapshot).count(), 1)
        self.assertFalse(self.db.query(KnowledgeSnapshot).one().verified)
        self.db.add(StudentInteraction(student_id="alice", course_id="python",
                                      skill_id="other", correct=True))
        self.db.commit()
        self.assertEqual(self.tracker.get_mastery(
            db=self.db, student_id="alice", course_id="python", skill_id="loops"), .5)
        self.assertNotIn("loops", self.tracker.get_knowledge_state(
            db=self.db, student_id="alice", course_id="python").skills)


if __name__ == "__main__":
    unittest.main()
