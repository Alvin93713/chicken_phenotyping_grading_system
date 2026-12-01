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
        self.assertEqual(database.get_chicken_records("A1"), [])
        self.assertIsNotNone(database.get_chicken("A2", 30))
        self.assertIsNone(database.get_current_age())  # current falls back to "not set"
        self.assertEqual(database.list_ages(), [30])

    def test_one_chicken_has_a_record_per_age(self):
        database.add_chicken("G1", 1000, 1, 1, 1)  # age not set
        database.add_age(10)
        database.add_age(20)
        database.add_chicken("G1", 1500, 2, 1, 2, age=10)
        database.set_current_age(20)
        database.add_chicken("G1", 2500, 3, 1, 3)  # current age 20
        with self.assertRaises(ValueError):  # same chicken, same age
            database.add_chicken("G1", 2600, 3, 1, 3)
        with self.assertRaises(ValueError):  # a chicken keeps one breed
            database.add_breed("黑羽")
            database.add_chicken("G1", 2600, 3, 1, 3, breed="黑羽", age=None)
        self.assertEqual([r["age_weeks"] for r in database.get_chicken_records("G1")], [10, 20, None])
        self.assertEqual(database.get_chicken("G1")["weight_g"], 2500)  # current age
        self.assertEqual(database.get_chicken("G1", 10)["weight_g"], 1500)
        database.update_chicken("G1", 2550, 3, 1, 3)  # the current-age record only
        self.assertEqual(database.get_chicken("G1", 10)["weight_g"], 1500)
        self.assertEqual(database.get_chicken("G1")["weight_g"], 2550)
        record = database.get_chicken("G1", 10)
        with self.assertRaises(ValueError):  # moving onto an age the chicken already has
            database.update_record(record["id"], 1500, 2, 1, 2, age=20)
        database.update_record(record["id"], 1500, 2, 1, 2, breed="黑羽")  # breed applies to every record
        self.assertEqual({r["breed"] for r in database.get_chicken_records("G1")}, {"黑羽"})
        database.delete_record(record["id"])
        self.assertEqual(len(database.get_chicken_records("G1")), 2)
        self.assertEqual(database.breed_mismatch_message("G1", breed="黑羽"), "")  # another age is not a mismatch

    def test_legacy_unique_chicken_id_table_is_migrated(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""CREATE TABLE chickens (id INTEGER PRIMARY KEY AUTOINCREMENT, chicken_id TEXT UNIQUE NOT NULL,
            weight_g REAL, comb_area_cm2 REAL, shank_width_cm REAL, shank_length_cm REAL, selected_features TEXT,
            weight_threshold REAL, comb_area_threshold REAL, shank_width_threshold REAL, shank_length_threshold REAL,
            weight_standby_threshold REAL, comb_area_standby_threshold REAL, shank_width_standby_threshold REAL,
            shank_length_standby_threshold REAL, grade_result TEXT, light_result TEXT, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, graded_at TEXT, final_scanned_at TEXT)""")
        conn.execute("INSERT INTO chickens (chicken_id, weight_g, created_at, updated_at) VALUES ('OLD', 2000, 't', 't')")
        conn.commit()
        conn.close()
        database.add_age(12)
        database.add_chicken("OLD", 900, 1, 1, 1, age=12)
        self.assertEqual(len(database.get_chicken_records("OLD")), 2)
        self.assertEqual(database.get_chicken("OLD", None)["weight_g"], 2000)

    def test_chickens_get_current_age(self):
        database.add_chicken("N1", 3000, 10, 1, 9)  # no age yet
        database.add_age(20)
        database.set_current_age(20)
        database.add_chicken("C1", 3000, 10, 1, 9)
        self.assertIsNone(database.get_chicken("N1", None)["age_weeks"])
        self.assertEqual(database.get_chicken("C1")["age_weeks"], 20)
        self.assertEqual([r["chicken_id"] for r in database.get_all_chickens(age=None)], ["N1"])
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
        self.assertEqual(database.threshold_groups(), [(breed, 20), (breed, None)])
        # Grading uses the record's own age group; the same chicken at two ages gets two grades.
        database.add_chicken("Y1", 1200, 1, 1, 1, age=20)
        database.add_chicken("Y1", 1200, 1, 1, 1, age=None)
        self.assertEqual(grade_and_store_with_latest_config(database.get_chicken("Y1", 20))[0], "通過")
        self.assertEqual(grade_and_store_with_latest_config(database.get_chicken("Y1", None))[0], "不通過")
        self.assertEqual(database.get_chicken("Y1", 20)["grade_result"], "通過")

    def test_legacy_thresholds_belong_to_age_not_set(self):
        database.init_db()
        conn = sqlite3.connect(self.db_path)
        conn.execute("INSERT INTO breed_thresholds (breed, selected_features, weight_threshold, saved_at) "
                     "VALUES (?, 'weight_g', 2800, 't')", (database.DEFAULT_BREED,))
        conn.commit()
        conn.close()
        self.assertEqual(database.get_latest_grading_config()[1]["weight_g"], 2800)

    def test_import_and_export_age_column(self):
        database.add_chicken("E1", 3000, 10, 1, 9)
        csv = io.StringIO("chicken_id,weight_g,comb_area_cm2,shank_width_cm,age_weeks\n"
                          "E1,3100,10,1,24\nE1,3050,10,1,\nE2,2000,5,1,\nE3,2000,5,1,18\n")
        self.assertEqual(database.import_csv(csv), (3, 1))
        self.assertEqual(database.get_chicken("E1", 24)["weight_g"], 3100)  # new age = new record
        self.assertEqual(database.get_chicken("E1", None)["weight_g"], 3050)  # blank = current age (not set)
        self.assertIsNotNone(database.get_chicken("E2", None))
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

    def test_excel_export_has_summary_and_round_trips_through_import(self):
        import openpyxl

        database.add_age(20)
        database.add_chicken("007", 3000, 10, 1, 9, age=20)
        database.add_chicken("C2", 2000, 5, 1, 8)
        database.update_grading_results([("007", "通過", "GREEN")], ["weight_g"], PASS, STANDBY, age=20)
        data = database.export_excel_bytes()
        book = openpyxl.load_workbook(io.BytesIO(data))
        self.assertEqual(book.sheetnames, ["摘要", "chickens"])
        summary = [[cell.value for cell in row] for row in book["摘要"].iter_rows()]
        self.assertEqual(summary[0][:4], ["品系", "週齡", "隻數", "通過率 (%)"])
        self.assertEqual(summary[1][1:4], ["20 週", 1, 100])
        self.assertEqual(summary[2][1:4], ["未指定週齡", 1, None])  # nothing graded: no pass rate
        sheet = book["chickens"]
        header = [cell.value for cell in sheet[1]]
        self.assertNotIn("light_result", header)
        self.assertIn("age_weeks", header)
        created = sheet.cell(row=2, column=header.index("created_at") + 1)
        self.assertEqual(created.number_format, database.EXCEL_DATE_FORMAT)
        self.assertEqual(type(created.value).__name__, "datetime")  # a real date, not text
        # Re-import the same file (by name, as Streamlit's uploader gives it): the data sheet is found and IDs
        # keep leading zeros.
        upload = io.BytesIO(data)
        upload.name = "chicken_data.xlsx"
        database.delete_chicken("007")
        self.assertEqual(database.import_csv(upload), (1, 1))
        self.assertEqual(database.get_chicken("007", 20)["weight_g"], 3000)


class BackupAndLogTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.db_path = Path(self.folder.name) / "grading.db"
        self.db = patch.object(database, "DB_PATH", self.db_path)
        self.db.start()

    def tearDown(self):
        self.db.stop()
        self.folder.cleanup()

    def test_daily_backup_once_per_day_and_before_delete(self):
        self.assertIsNone(database.ensure_daily_backup())  # no database yet
        database.add_chicken("B1", 1, 1, 1, 1)
        first = database.ensure_daily_backup()
        self.assertTrue(first.exists())
        self.assertEqual(database.ensure_daily_backup(), first)  # not twice a day
        database.add_age(10)
        database.delete_age(10)
        names = [b["name"] for b in database.list_backups()]
        self.assertTrue(any("before-delete" in name for name in names))
        copy = sqlite3.connect(first)
        self.assertEqual(copy.execute("SELECT chicken_id FROM chickens").fetchone()[0], "B1")
        copy.close()

    def test_old_backups_are_pruned(self):
        database.add_chicken("B1", 1, 1, 1, 1)
        folder = database.backup_dir()
        folder.mkdir(parents=True)
        for day in range(1, 41):
            (folder / f"chicken_phenotype_202601{day:02d}.db").write_bytes(b"")
        database.backup_database("manual")
        daily = list(folder.glob("chicken_phenotype_????????.db"))
        self.assertEqual(len(daily), database.BACKUP_KEEP_DAILY)
        self.assertNotIn("chicken_phenotype_20260101.db", [f.name for f in daily])

    def test_change_log_records_changes(self):
        database.add_chicken("L1", 1000, 1, 1, 1)
        database.update_chicken("L1", 1100, 1, 1, 1)
        database.update_chicken("L1", 1100, 1, 1, 1)  # nothing changed: no entry
        database.save_breed_thresholds(database.DEFAULT_BREED, ["weight_g"], PASS, STANDBY, graded_count=1)
        database.delete_chicken("L1")
        actions = [entry["action"] for entry in database.change_log()]
        self.assertEqual(actions, ["刪除雞隻", "設定門檻", "修改雞隻", "新增雞隻"])
        edit = database.change_log()[2]
        self.assertEqual(edit["target"], "L1")
        self.assertEqual(edit["details"]["changes"], {"weight_g": [1000, 1100]})


if __name__ == "__main__":
    unittest.main()
