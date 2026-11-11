"""Catalog contract and provenance tests using synthetic archives, no model assets."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from jsonschema import Draft202012Validator, ValidationError
from amass_tools import NAMES, EDGES
from data_catalog.generate import generate, checksum, SCHEMA_PATH


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw = self.root/'source'
        self.processed = self.root/'cache'
        self.hub = self.root/'hub'
        self.path = self.raw/'01/take_poses.npz'
        self.path.parent.mkdir(parents=True)
        np.savez(self.path, poses=np.zeros((120,156)), trans=np.zeros((120,3)),
                 betas=np.zeros(16), gender=np.array('male'), mocap_framerate=np.array(60.))
        self.meta = dict(source='CMU/01/take_poses.npz', subject='01', source_sha256=checksum(self.path),
            source_frames=120, source_fps=60., names=NAMES, edges=[list(e) for e in EDGES],
            fps=30., frames=45, units='meters', layout='common14_v1', schema='common14_30fps_v1',
            gender='male', discarded_start_frames=15, split=None, window_eligible=True,
            filter='causal_butter4_cutoff_12Hz; delay retained', resampling='latest source sample; no upsampling',
            source_model='smplh_16betas_no_dmpl', model_sha256='1'*64)

    def cache(self, meta=None, orphan=False):
        path=self.processed/('99/orphan_poses.npz' if orphan else '01/take_poses.npz')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, joints=np.zeros((45,14,3),np.float32), relative=np.zeros((45,14,3),np.float32),
                 roots=np.zeros((45,1,3),np.float32), timestamps_s=(np.arange(45)+15)/30,
                 metadata_json=np.array(json.dumps(meta or self.meta)))
        return path

    def rows(self):
        return [json.loads(line) for line in (self.hub/'metadata/recordings.jsonl').read_text().splitlines()]

    def test_full_catalog_portable_paths_and_deterministic_rerun(self):
        self.cache()
        before=checksum(self.path)
        summary=generate({'CMU':self.raw},{'CMU':self.processed},self.hub)
        self.assertEqual(summary['errors'],0)
        self.assertEqual(summary['processed_recordings'],1)
        row=self.rows()[0]
        self.assertEqual(row['recording_id'],'CMU/01/take')
        self.assertEqual(row['split_group_id'],'subject:CMU/01')
        self.assertIsNone(row['split'])
        self.assertTrue((self.hub/row['raw']['path']).samefile(self.path))
        self.assertTrue((self.hub/row['processed']['path']).exists())
        self.assertEqual(checksum(self.path),before)
        content=(self.hub/'metadata/recordings.jsonl').read_bytes()
        generate({'CMU':self.raw},{'CMU':self.processed},self.hub)
        self.assertEqual(content,(self.hub/'metadata/recordings.jsonl').read_bytes())
        validator=Draft202012Validator(json.loads(SCHEMA_PATH.read_text()))
        validator.validate(row)
        row['processed']['fps']=60
        with self.assertRaises(ValidationError):validator.validate(row)

    def test_subject_keys_namespace_collections_and_reviewed_aliases(self):
        generate({'CMU':self.raw,'HumanEva':self.raw},{},self.hub)
        rows=self.rows()
        self.assertNotEqual(rows[0]['split_group_id'],rows[1]['split_group_id'])
        aliases=self.root/'people.csv'
        aliases.write_text('collection,subject_id,person_id\nCMU,01,reviewed_p1\nHumanEva,01,reviewed_p1\n')
        generate({'CMU':self.raw,'HumanEva':self.raw},{},self.hub,aliases)
        self.assertEqual({r['split_group_id'] for r in self.rows()},{'person:reviewed_p1'})
        self.assertTrue(all(r['processed'] is None for r in self.rows()))

    def test_bad_processed_provenance_is_reported(self):
        for key,value in [('source_sha256','0'*64),('subject','02'),('source','HumanEva/01/take_poses.npz'),
                          ('source_frames',121),('names',list(reversed(NAMES))),('split','train'),
                          ('model_sha256','invalid-digest')]:
            with self.subTest(field=key):
                self.cache(dict(self.meta,**{key:value}))
                result=generate({'CMU':self.raw},{'CMU':self.processed},self.hub)
                self.assertEqual(result['errors'],1)
                self.assertIsNone(self.rows()[0]['processed'])

    def test_missing_and_orphan_processed_files_are_visible(self):
        self.cache(orphan=True)
        result=generate({'CMU':self.raw},{'CMU':self.processed},self.hub)
        self.assertEqual(result['errors'],2)
        self.assertEqual(result['recordings'],1)

    def test_corrupt_raw_is_not_silently_cataloged(self):
        bad=self.raw/'01/bad_poses.npz';bad.write_bytes(b'not an npz')
        result=generate({'CMU':self.raw},{},self.hub)
        self.assertEqual(result['errors'],1)
        self.assertEqual(result['recordings'],1)

    def test_refuses_to_replace_existing_directory(self):
        (self.hub/'raw/CMU').mkdir(parents=True)
        with self.assertRaises(FileExistsError):generate({'CMU':self.raw},{},self.hub)


if __name__=='__main__':
    unittest.main()
