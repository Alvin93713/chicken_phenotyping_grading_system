import io
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import database  # noqa: E402
from grading import grade_and_store_with_latest_config  # noqa: E402

PASS = {"weight_g": 2500}
STANDBY = {"weight_g": 2000}


class AgeTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.db_path = Path(self.folder.name) / "grading.db"
        self.db = patch.object(database, "DB_PATH", self.db_path)
        self.db.start()

    def tearDown(self):
        self.db.stop()
        self.folder.cleanup()

    def test_no_preset_age_and_add_list_delete(self):
        self.assertEqual(database.list_ages(), [])
        self.assertIsNone(database.get_current_age())
        database.add_age(30)
        database.add_age("20")
        self.assertEqual(database.list_ages(), [20, 30])
        with self.assertRaises(ValueError):
            database.add_age(20)
        for bad in (0, -3, 1.5, "abc", ""):
            with self.assertRaises(ValueError):
                database.add_age(bad)
        database.set_current_age(20)
        self.assertEqual(database.get_current_age(), 20)
        database.add_chicken("A1", 3000, 10, 1, 9)
        database.add_chicken("A2", 3000, 10, 1, 9, age=30)
        self.assertEqual(database.delete_age(20), 1)
        self.assertIsNone(database.get_chicken("A1"))
        self.assertIsNotNone(database.get_chicken("A2"))
        self.assertIsNone(database.get_current_age())  # current falls back to "not set"
        self.assertEqual(database.list_ages(), [30])

    def test_chickens_get_current_age_and_update_keeps_it(self):
        database.add_chicken("N1", 3000, 10, 1, 9)  # no age yet
        database.add_age(20)
        database.set_current_age(20)
        database.add_chicken("C1", 3000, 10, 1, 9)
        self.assertIsNone(database.get_chicken("N1")["age_weeks"])
        self.assertEqual(database.get_chicken("C1")["age_weeks"], 20)
        database.update_chicken("C1", 3100, 10, 1, 9)
        self.assertEqual(database.get_chicken("C1")["age_weeks"], 20)
        database.update_chicken("C1", 3100, 10, 1, 9, age=None)
        self.assertIsNone(database.get_chicken("C1")["age_weeks"])
        self.assertEqual([r["chicken_id"] for r in database.get_all_chickens(age=None)], ["C1", "N1"])
        self.assertEqual(len(database.get_all_chickens()), 2)

    def test_thresholds_are_kept_per_breed_and_age(self):
        breed = database.DEFAULT_BREED
        database.save_breed_thresholds(breed, ["weight_g"], PASS, STANDBY, age=None)
        database.add_age(20)
        self.assertIsNone(database.get_latest_grading_config(breed, 20))
        database.save_breed_thresholds(breed, ["weight_g"], {"weight_g": 1000}, {"weight_g": 500}, age=20)
        self.assertEqual(database.get_latest_grading_config(breed, None)[1]["weight_g"], 2500)
        self.assertEqual(database.get_latest_grading_config(breed, 20)[1]["weight_g"], 1000)
        self.assertEqual(len(database.breed_threshold_history(breed, age=20)), 1)
        # Grading uses the chicken's own age group.
        database.add_chicken("Y1", 1200, 1, 1, 1, age=20)
        database.add_chicken("O1", 1200, 1, 1, 1, age=None)
        self.assertEqual(grade_and_store_with_latest_config(database.get_chicken("Y1"))[0], "通過")
        self.assertEqual(grade_and_store_with_latest_config(database.get_chicken("O1"))[0], "不通過")

    def test_legacy_thresholds_belong_to_age_not_set(self):
        database.init_db()
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT INTO breed_thresholds (breed, selected_features, weight_threshold, saved_at) "
                     "VALUES (?, 'weight_g', 2800, 't')", (database.DEFAULT_BREED,))
        conn.commit()
        conn.close()
        self.assertEqual(database.get_latest_grading_config()[1]["weight_g"], 2800)

    def test_mismatch_message_on_age(self):
        database.add_age(20)
        database.add_chicken("R1", 3000, 10, 1, 9)  # age not set
        self.assertEqual(database.breed_mismatch_message("R1"), "")
        database.set_current_age(20)
        self.assertIn("週齡", database.breed_mismatch_message("R1"))

    def test_import_and_export_age_column(self):
        database.add_chicken("E1", 3000, 10, 1, 9)
        csv = io.StringIO("chicken_id,weight_g,comb_area_cm2,shank_width_cm,age_weeks\n"
                          "E1,3000,10,1,24\nE2,2000,5,1,\nE3,2000,5,1,18\n")
        database.import_csv(csv)
        self.assertEqual(database.get_chicken("E1")["age_weeks"], 24)
        self.assertIsNone(database.get_chicken("E2")["age_weeks"])  # blank = current age (not set)
        self.assertEqual(database.list_ages(), [18, 24])  # new ages are added
        exported = database.export_csv_bytes().decode("utf-8-sig")
        self.assertIn("age_weeks", exported.splitlines()[0])
        bad = io.StringIO("chicken_id,weight_g,comb_area_cm2,shank_width_cm,age_weeks\nE4,1,1,1,x\n")
        with self.assertRaises(ValueError):
            database.import_csv(bad)

    def test_export_only_the_chosen_breed_and_age(self):
        database.add_breed("黑羽")
        database.add_chicken("R20", 1, 1, 1, 1, age=20)
        database.add_chicken("R00", 1, 1, 1, 1, age=None)
        database.add_chicken("B20", 1, 1, 1, 1, breed="黑羽", age=20)

        def ids(*args):
            lines = database.export_csv_bytes(*args).decode("utf-8-sig").splitlines()[1:]
            return sorted(line.split(",")[0] for line in lines)

        self.assertEqual(ids(), ["B20", "R00", "R20"])
        self.assertEqual(ids(database.DEFAULT_BREED, 20), ["R20"])
        self.assertEqual(ids(database.DEFAULT_BREED, None), ["R00"])
        self.assertEqual(ids(None, 20), ["B20", "R20"])
        self.assertEqual(database.export_filename(), "chicken_data.xlsx")
        self.assertEqual(database.export_filename("黑羽", 20), "chicken_data_黑羽_20w.xlsx")
        self.assertEqual(database.export_filename(None, None), "chicken_data_no-age.xlsx")

    def test_excel_export_round_trips_through_import(self):
        import openpyxl

        database.add_age(20)
        database.add_chicken("007", 3000, 10, 1, 9, age=20)
        database.add_chicken("C2", 2000, 5, 1, 8)
        data = database.export_excel_bytes()
        sheet = openpyxl.load_workbook(io.BytesIO(data)).active
        header = [cell.value for cell in sheet[1]]
        self.assertNotIn("light_result", header)
        self.assertIn("age_weeks", header)
        created = sheet.cell(row=2, column=header.index("created_at") + 1)
        self.assertEqual(created.number_format, database.EXCEL_DATE_FORMAT)
        self.assertEqual(type(created.value).__name__, "datetime")  # a real date, not text
        # Re-import the same file (by name, as Streamlit's uploader gives it): IDs keep leading zeros.
        upload = io.BytesIO(data)
        upload.name = "chicken_data.xlsx"
        database.delete_chicken("007")
        self.assertEqual(database.import_csv(upload), (1, 1))
        self.assertEqual(database.get_chicken("007")["age_weeks"], 20)


if __name__ == "__main__":
    unittest.main()
