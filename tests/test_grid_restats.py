import json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import grid_restats as r,basket_grid_six as six

class Restats(unittest.TestCase):
    def grid(self,path,book,paper=True):
        g=SimpleNamespace(path=path,book=book,conn=SimpleNamespace(paper=paper))
        g.save=lambda: path.write_text(json.dumps(g.book))
        return g

    def test_archive_and_clean_new_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"book.json"
            original=dict(cash=298.77,legs={},closed=14,history=[{"net":-.2}],results={"w":9},cooldown=999,restats_pending=r.RESET_EPOCH)
            g=self.grid(path,original)
            note=r.reset(g,r.RESET_EPOCH,100.,six.NAMES)
            self.assertIn("previous_balance=298.7700 closed=14",note)
            self.assertEqual(g.book["cash"],300)
            self.assertEqual(g.book["closed"],0)
            self.assertEqual(g.book["history"],[])
            self.assertEqual(g.book["engines"],{})
            self.assertEqual(g.book["auto_reset_epoch"],r.RESET_EPOCH)
            self.assertNotIn("restats_pending",g.book)
            self.assertEqual(json.loads((path.parent/g.book["previous_archive"]).read_text()),original)
            self.assertEqual(json.loads(path.read_text()),g.book)

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"book.json"
            for book,paper in ((dict(legs={"1":1}),True),(dict(legs={},basket={"fills":[1]}),True),(dict(legs={}),False)):
                g=self.grid(path,book,paper)
                with self.assertRaises(RuntimeError):r.reset(g,r.RESET_EPOCH,100.,six.NAMES)
            self.assertEqual(list(path.parent.iterdir()),[])

    def test_save_failure_keeps_book(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"book.json"
            original=dict(cash=298.,legs={},closed=14)
            g=self.grid(path,original)
            def fail():raise OSError("disk full")
            g.save=fail
            with self.assertRaises(OSError):r.reset(g,r.RESET_EPOCH,100.,six.NAMES)
            self.assertIs(g.book,original)
            self.assertEqual(len(list(path.parent.glob("*.json"))),1)

if __name__=="__main__":unittest.main()
