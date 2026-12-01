import os
import tempfile
import unittest

from ai_engine import (
    calculate_risk_score,
    classify_complaint,
    find_similar_complaints,
)
from database import fetch_all, get_connection, initialize_database, insert_complaint
from sample_data import build_synthetic_submission, generate_demo_data


class GrievanceIQTests(unittest.TestCase):
    def setUp(self):
        handle, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(handle)
        os.unlink(self.db_path)
        initialize_database(self.db_path)

    def tearDown(self):
        if os.path.exists(self.db_path):
            os.unlink(self.db_path)

    def test_complaint_registration_validation_and_persistence(self):
        record = {
            "id": "TEST-001",
            "title": "Wi-Fi not working",
            "description": "Internet is disconnected in Block A.",
            "department": "IT and Network",
            "location": "Block A",
            "complaint_date": "2026-12-01",
            "is_synthetic": 0,
        }
        insert_complaint(record, self.db_path)
        rows = fetch_all("SELECT * FROM complaints WHERE id=?", ("TEST-001",), self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["department"], "IT and Network")

        with self.assertRaises(ValueError):
            insert_complaint({"id": "TEST-002", "title": "", "description": "", "department": "", "location": "", "complaint_date": ""}, self.db_path)

    def test_similar_complaint_is_found_and_unrelated_text_is_not(self):
        records = [
            {"id": "A", "title": "Wi-Fi unavailable", "description": "Internet and Wi-Fi are unavailable in Block A", "category": "IT and Network", "location": "Block A", "status": "Open"},
            {"id": "B", "title": "Bus late", "description": "The transportation bus arrives late", "category": "Transportation", "location": "Bus Stop", "status": "Resolved"},
        ]
        related = find_similar_complaints("Wi-Fi connection unavailable in Block A", records, threshold=0.05)
        unrelated = find_similar_complaints("Scholarship application status is pending", records, threshold=0.20)
        self.assertTrue(any(match["id"] == "A" for match in related))
        self.assertEqual(unrelated, [])

    def test_classification_and_risk_are_explainable(self):
        analysis = classify_complaint("Fee payment failed", "Money was deducted but the fee payment failed")
        self.assertEqual(analysis["category"], "Finance and Fee Payment")
        self.assertIn(analysis["priority"], {"Medium", "High", "Critical"})

        score, level, reasons = calculate_risk_score(
            {"status": "Open", "priority": "Critical", "complaint_date": "2026-12-01"},
            recent_count=8,
        )
        self.assertGreaterEqual(score, 50)
        self.assertIn(level, {"High", "Critical"})
        self.assertTrue(reasons)

    def test_demo_dataset_persists_160_records(self):
        generate_demo_data(self.db_path, count=160)
        rows = fetch_all("SELECT * FROM complaints", db_path=self.db_path)
        self.assertEqual(len(rows), 160)
        self.assertTrue(all(row["is_synthetic"] == 1 for row in rows))

    def test_corrective_action_tables_persist_updates(self):
        with get_connection(self.db_path) as conn:
            conn.execute(
                "INSERT INTO root_causes(title,status,description,created_at,updated_at)"
                " VALUES ('Network failure','Hypothesis','Test evidence',datetime('now'),datetime('now'))"
            )
            root_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
            conn.execute(
                "INSERT INTO corrective_actions(root_cause_id,title,responsible_department,status,created_at,updated_at)"
                " VALUES (?,?,?,?,datetime('now'),datetime('now'))",
                (root_id, "Inspect routers", "IT and Network", "Planned"),
            )
            conn.commit()
        actions = fetch_all("SELECT * FROM corrective_actions", db_path=self.db_path)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["status"], "Planned")

    def test_public_demo_submission_requires_synthetic_confirmation_and_stores_no_contact(self):
        analysis = {"category": "IT and Network", "priority": "Medium"}
        arguments = (
            "DEMO-001", "Wi-Fi issue", "Wi-Fi is unavailable in a demo classroom",
            "IT and Network", "Block A", "2026-12-01", analysis,
        )
        with self.assertRaises(ValueError):
            build_synthetic_submission(*arguments, confirmed_synthetic=False)

        record = build_synthetic_submission(*arguments, confirmed_synthetic=True)
        self.assertEqual(record["is_synthetic"], 1)
        self.assertIsNone(record["contact"])
        self.assertIsNone(record["attachment"])


if __name__ == "__main__":
    unittest.main()
