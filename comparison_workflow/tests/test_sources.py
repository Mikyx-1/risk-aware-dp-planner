"""Pinned source bootstrap must work without storing author code in Git."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from comparison_workflow import sources


DATA = b'# synthetic source fixture\nVALUE = 17\n'
PIN = {'relative_path': 'fixture/input.py', 'commit': 'a'*40,
       'repository_path': 'input.py', 'sha256': hashlib.sha256(DATA).hexdigest()}
URL = 'https://raw.githubusercontent.com/GitAB2/Path_planning_mprl/'+'a'*40+'/input.py'


class Response:
    def __init__(self, data=DATA, url=URL):
        self.data, self.url = data, url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def geturl(self):
        return self.url

    def read(self, limit):
        return self.data[:limit]


class SourceBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.specs = patch.dict(sources.SOURCE_SPECS, {'fixture': PIN})
        self.specs.start()

    def tearDown(self):
        self.specs.stop()
        self.directory.cleanup()

    def test_missing_input_check_never_fetches_implicitly(self):
        with patch.object(sources, 'urlopen', side_effect=AssertionError('Network used')):
            with self.assertRaises(FileNotFoundError):
                sources.source_path('fixture', self.root)
            self.assertFalse(sources.source_availability(self.root, ['fixture'])['fixture']['available'])

    def test_paper_map_sizes_are_distinct_pinned_fetch_inputs(self):
        roles = ['warehouse_map_10', 'warehouse_map_20', 'warehouse_map']
        records = []
        for role in roles:
            try:
                records.append(sources.source_record(role))
            except FileNotFoundError:
                self.skipTest('Fetch pinned maps before running the map-fetch integration check')
        data = {record['repository_path']: Path(record['local_path']).read_bytes()
                for record in records}
        with patch.object(sources, '_download',
                          side_effect=lambda spec: data[spec['repository_path']]) as download:
            fetched = sources.fetch_sources(self.root, roles=roles)
        self.assertEqual(download.call_count, 3)
        self.assertEqual([record['role'] for record in fetched], roles)
        self.assertEqual([record['sha256'] for record in fetched],
                         [sources.SOURCE_SPECS[role]['sha256'] for role in roles])

    def test_download_is_verified_before_atomic_cache_publication(self):
        with patch.object(sources, 'urlopen', return_value=Response()) as request:
            path = sources.source_path('fixture', self.root, fetch=True)
            self.assertEqual(path.read_bytes(), DATA)
            self.assertEqual(sources.source_path('fixture', self.root, fetch=True), path)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.args[0].full_url, URL)
        record = sources.source_record('fixture', self.root)
        self.assertEqual(record['sha256'], PIN['sha256'])
        self.assertEqual(record['commit'], 'a'*40)
        self.assertFalse(list(path.parent.glob('.source-*')))

    def test_corrupt_download_never_creates_a_source_file(self):
        with patch.object(sources, 'urlopen', return_value=Response(b'corrupt')):
            with self.assertRaisesRegex(ValueError, 'Downloaded source hash differs'):
                sources.source_path('fixture', self.root, fetch=True)
        self.assertFalse((self.root/PIN['relative_path']).exists())

    def test_modified_existing_input_is_preserved_and_rejected(self):
        path = self.root/PIN['relative_path']
        path.parent.mkdir(parents=True)
        path.write_bytes(b'local edits')
        with patch.object(sources, 'urlopen', side_effect=AssertionError('Bad cache overwritten')):
            with self.assertRaisesRegex(ValueError, 'will not overwrite'):
                sources.source_path('fixture', self.root, fetch=True)
        self.assertEqual(path.read_bytes(), b'local edits')

    def test_untrusted_redirect_and_oversize_response_are_rejected(self):
        for response in (Response(url='https://example.com/input.py'),
                         Response(data=b'x'*(sources.MAX_SOURCE_BYTES+1))):
            with self.subTest(url=response.url, length=len(response.data)):
                with patch.object(sources, 'urlopen', return_value=response):
                    with self.assertRaises(ValueError):
                        sources.source_path('fixture', self.root, fetch=True)
        self.assertFalse((self.root/PIN['relative_path']).exists())

    def test_unknown_role_is_rejected_before_any_partial_fetch(self):
        with patch.object(sources, 'urlopen', side_effect=AssertionError('Partial fetch')):
            with self.assertRaisesRegex(ValueError, 'Unknown pinned source'):
                sources.fetch_sources(self.root, roles=['fixture', 'unknown'])

    def test_concurrent_verified_cache_writer_is_retained(self):
        def another_writer(temporary, target):
            target.write_bytes(DATA)
            raise FileExistsError(target)

        with patch.object(sources, 'urlopen', return_value=Response()):
            with patch.object(sources.os, 'link', side_effect=another_writer):
                result = sources.source_path('fixture', self.root, fetch=True)
        self.assertEqual(result.read_bytes(), DATA)
        self.assertFalse(list(result.parent.glob('.source-*')))


if __name__ == '__main__':
    unittest.main()
