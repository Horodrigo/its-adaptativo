"""Executar isoladamente: python -B -m tests.test_dkt_protocol."""
import csv
from pathlib import Path
import tempfile
import unittest

import torch

from backend.kt.experiment import load_students, prepare, split_students
from backend.kt.train import dkt_plus_regularizers


class ProtocolTests(unittest.TestCase):
    def test_split_disjoint_complete_and_independent_of_input_order(self):
        ids = [str(i) for i in range(30)]
        first = split_students(ids, 42)
        self.assertEqual(first, split_students(reversed(ids), 42))
        self.assertNotEqual(first, split_students(ids, 43))
        flattened = sum(first.values(), [])
        self.assertEqual(len(flattened), len(set(flattened)))
        self.assertEqual(set(flattened), set(ids))

    def test_manifest_detects_csv_changes_and_strict_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.csv'
            with path.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['user_id','skill_name','correct','order_id'])
                for user in range(20):
                    writer.writerow([user,'skill',1,2])
                    writer.writerow([user,'skill',0,1])
                writer.writerow([0,'skill',.5,3])
                writer.writerow([0,'skill',1,2])  # dedup sem criar novo passo temporal
            students, audit = load_students(path)
            self.assertEqual([x[0] for x in students['0']], [1,2])
            self.assertEqual(audit['duplicates_removed'], 1)
            self.assertEqual(audit['invalid_label_or_order'], 1)
            manifest, sequences = prepare(path, Path(tmp)/'out', 42)
            same, _ = prepare(path, Path(tmp)/'out', 42)
            self.assertEqual(manifest, same)
            with path.open('a') as f:
                f.write('0,skill,1,4\n')
            with self.assertRaises(ValueError):
                prepare(path, Path(tmp)/'out', 42)

    def test_regularization_includes_last_real_step_and_ignores_padding(self):
        output = torch.tensor([[[.2],[.8],[.99]]], requires_grad=True)
        mask = torch.tensor([[True,True,False]])
        skills = torch.zeros((1,3),dtype=torch.long)
        correct = torch.tensor([[0.,1.,0.]])
        r,w1,w2 = dkt_plus_regularizers(output,skills,correct,mask)
        self.assertAlmostEqual(r.item(), -__import__('math').log(.8),places=6)
        self.assertAlmostEqual(w1.item(), .6,places=6)
        self.assertAlmostEqual(w2.item(), .36,places=6)
        (r+w1+w2).backward()
        self.assertEqual(output.grad[0,2,0].item(), 0.)
        self.assertNotEqual(output.grad[0,1,0].item(), 0.)

    def test_unknown_heldout_skill_does_not_expand_training_vocabulary(self):
        ids = [str(i) for i in range(20)]
        heldout = split_students(ids, 42)['validation'][0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.csv'
            with path.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['user_id','skill_name','correct','order_id'])
                for uid in ids:
                    writer.writerow([uid,'known',0,1])
                    writer.writerow([uid,'heldout_only' if uid==heldout else 'known',1,2])
            with self.assertRaisesRegex(ValueError, 'fora do vocabulário'):
                prepare(path, Path(tmp)/'out', 42)

    def test_conflicting_interaction_cannot_become_two_training_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.csv'
            path.write_text('user_id,skill_name,correct,order_id\n1,skill,0,1\n1,skill,1,1\n')
            with self.assertRaisesRegex(ValueError, 'ambígua'):
                load_students(path)


if __name__ == '__main__':
    unittest.main()
