"""Contract tests for the released matrix and independently derived metrics."""
import sys
from pathlib import Path
from unittest import TestCase
from collections import Counter
import gzip
import json
from ablation import design, matrix

sys.path.insert(0,str(Path('scripts').resolve()))
from report import flatten, paired, validate
sys.path.pop(0)


class AblationTests(TestCase):
    def test_balanced_design(self):
        keys=list(matrix())
        self.assertEqual(len(keys),400)
        self.assertEqual(len(set(keys)),400)
        totals=Counter(v for v,p,s in keys)
        self.assertEqual(totals['main'],180)
        self.assertEqual(totals['offset']+totals['slip'],64)
        for key in keys:
            variant,policy,seed=key
            d=design(key)
            self.assertIn((variant,policy,seed^1),set(keys))
            if variant in ('once','no-memory','neither','no-diagnosis'):
                self.assertEqual(d['fault'],'drop')
            if variant=='no-guard':
                self.assertIsNone(d['expected'])
                self.assertFalse(d['config']['guard'])

    def test_interval_preserves_layout_pairs(self):
        win={'success':True}
        lose={'success':False}
        a=paired([win,lose,lose,win],[lose,win,win,lose])
        self.assertEqual(a['interval'],[0,0])
        self.assertEqual(a['wins'],a['losses'])
        self.assertEqual(paired([win,win],[lose,lose])['pp'],100)

    def test_reject_partial_run(self):
        with self.assertRaises(ValueError):
            validate([])

    def test_released_measurements(self):
        path=Path('reports/episodes.jsonl.gz')
        if not path.is_file():
            self.skipTest('no released measurements in this checkout')
        with gzip.open(path,'rt',encoding='utf8') as stream:
            rows=[json.loads(line) for line in stream]
        data=validate(rows)
        with self.assertRaises(ValueError):
            validate(rows+[rows[0]])
        for r in data.values():
            f=flatten(r)
            if r['expected'] and r['success']:
                self.assertTrue(f['lift'] and f['grasp'])
                self.assertFalse(f['wrong_bin'])
            if f['reclose']:
                self.assertTrue(f['retry'])
                self.assertFalse(f['reobserve'])
            if not r['expected']:
                self.assertFalse(f['grasp'] or f['lift'])
