from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from rua_bench import make_policy
from rua_policy import Candidate, OfflineVLM
from vlm_bench import metrics, MODELS


class VLM(TestCase):
    def test_matched_local_backends(self):
        for name in MODELS:
            with self.subTest(backend=name):
                policy=make_policy(name)
                self.assertIsInstance(policy,OfflineVLM)
                with patch('rua_policy.subprocess.run') as launch:
                    launch.return_value=SimpleNamespace(stdout=b'R',stderr=b'image slice encoded',returncode=0)
                    self.assertEqual(policy(b'png','pick'),'R')
                    args=launch.call_args.args[0]
                    self.assertIn('--offline',args)
                    self.assertNotIn('HTTP_PROXY',launch.call_args.kwargs['env'])
                    for flag in ('-m','--mmproj'):
                        path=Path(args[args.index(flag)+1])
                        self.assertEqual(path.parent,Path('assets')/policy.folder)
                        self.assertTrue(path.is_file())
                    self.assertFalse(Path(args[args.index('--image')+1]).exists())

    def test_image_required_and_tool_constraints(self):
        model=make_policy('internvl')
        with patch('rua_policy.subprocess.run') as launch:
            result=SimpleNamespace(stdout=b'L',stderr=b'',returncode=0)
            launch.return_value=result
            with self.assertRaises(RuntimeError):
                model(b'png','question')
            result.stderr=b'image slice encoded'
            with self.assertRaises(ValueError):
                model.infer(b'png','place','PS')

    def test_grounding(self):
        objs={'L':Candidate('red',[1,2],[0,0,0]),'R':Candidate('white',[5,2],[0,0,0])}
        for name in ('internvl-rgb','qwen-rgb'):
            model=make_policy(name)
            with patch.object(model,'infer',return_value='L') as infer:
                self.assertEqual(model.select(b'png','抓红色',objs,None),'L')
                _,text,grammar=infer.call_args.args
                self.assertIn('L 是红色纸团',text)
                self.assertIn('R 是白色纸团',text)
                self.assertNotIn('expected',text)
                self.assertEqual(grammar,'LRS')

    def test_partial_benchmark_rejected(self):
        with self.assertRaises(ValueError):
            metrics([])
