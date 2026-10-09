"""CPU regressions for release evaluation; no downloads or API calls."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from negation import llm_judge, eval_criteria
from negation.common import load_native_pairs, TRANSLATION_TARGETS


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rescore = load_script('rescore_intervention_llm')
sae = load_script('sae_intervention_eval')


class ReleaseTests(unittest.TestCase):
    def test_judge_ignores_collateral_but_requires_polarity_and_meaning(self):
        verdict = dict(main_clause_polarity_A='affirmative',
                       main_clause_polarity_B='negated', meaning_preserved='yes',
                       n_other_flipped=2)
        self.assertEqual(llm_judge.derive_flip(verdict, 'addition'), (True, True))
        self.assertEqual(llm_judge.derive_flip(dict(verdict, meaning_preserved='no'),
                                             'addition'), (True, False))
        self.assertEqual(llm_judge.derive_flip(verdict, 'removal'), (False, False))
        prompt = llm_judge._prompt_b_user('source', 'clause', 'English', 'A', 'B')
        self.assertNotIn('n_other_flipped', prompt)
        self.assertNotIn('n_clauses', prompt)
        with patch.object(llm_judge, 'judge_intervention_flip', return_value=verdict), \
             patch.object(eval_criteria, 'score_criteria2', return_value={'criteria2_pass': True}), \
             patch.object(eval_criteria, 'score_criteria3', return_value={'criteria3_pass': True}), \
             patch.object(eval_criteria, 'score_criteria4', return_value={'criteria4_pass': False}):
            result = eval_criteria.score_example_llm(
                example_id='x', direction='addition', source='A', main_clause='A',
                baseline='A', intervened='Not A', opposite_baseline='Not A', target_lang='en')
        self.assertTrue(result.flip)
        self.assertNotIn('collateral_flip_rate', eval_criteria.aggregate_results([result]))

    def test_flores_sae_uses_separate_discovery_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = sae.build_parser().parse_args([
                '--layers', '4', '--intervention', 'dec_vec_weighted', '--scales', '14',
                '--data_root', str(ROOT / 'data/flores-minus-4'),
                '--discovery_data_root', str(ROOT / 'data/mini-minus-4'),
                '--feature_lang', 'en', '--source_lang', 'vi', '--n_eval', '216',
                '--output_root', tmp,
            ])
            with patch.object(sae, 'load_model', return_value=SimpleNamespace(model=None, tokenizer=None)), \
                 patch.object(sae, 'get_decoder_layers', return_value=[]), \
                 patch.object(sae, 'load_or_compute_baselines', return_value={}):
                ctx = sae.setup_context(args)
            self.assertEqual(len(ctx.extract_pairs), 150)
            self.assertEqual(len(ctx.eval_pairs), 216)
            self.assertTrue(all(p.lang == 'en' and p.split == 'extract' for p in ctx.extract_pairs))
            self.assertTrue(all(p.lang == 'vi' for p in ctx.eval_pairs))

    def test_unseen_data_loads_and_targets_english(self):
        for lang in ('ru', 'hi', 'ar', 'id'):
            path = ROOT / 'data/mini-minus-4' / lang / 'test.jsonl'
            self.assertTrue(path.is_file())
            pairs = load_native_pairs(lang, 'test', str(ROOT / 'data/mini-minus-4'))
            self.assertEqual(len(pairs), 100)
            self.assertTrue(all(p.lang == lang and p.positive and p.negative for p in pairs))
            self.assertEqual(TRANSLATION_TARGETS[lang], 'en')

    def test_rescore_keeps_layers_separate_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'results_en.jsonl'
            row = dict(example_id='en_eval_0000', layer=4, scale=2,
                       position_type='main_verb', direction='addition', condition='source_region',
                       source='It works.', baseline='It works.', intervened='It does not work.')
            rows = [row, dict(row, layer=7)]
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            verdicts = [dict(main_clause_polarity_A='affirmative', main_clause_polarity_B='negated',
                             meaning_preserved=meaning) for meaning in ('yes', 'no')]
            args = (path, 'en', 'en', str(ROOT / 'data/flores-minus-4'),
                    llm_judge.DEFAULT_INTERVENTION_JUDGE_MODEL, '', 'eval')
            with patch.object(rescore, 'judge_intervention_flip', side_effect=verdicts) as judge, \
                 patch.object(rescore, 'score_criteria2', return_value={'criteria2_pass': True}), \
                 patch.object(rescore, 'score_criteria3', return_value={'criteria3_pass': True}):
                rescore.rescore(*args)
                self.assertEqual(judge.call_count, 2)
                rescore.rescore(*args)
                self.assertEqual(judge.call_count, 2)
            summaries = json.loads((Path(tmp) / 'summaries_en_llm_v4.json').read_text())
            self.assertEqual({r['layer']: r['flip_rate'] for r in summaries}, {4: 100.0, 7: 0.0})
            self.assertNotEqual(rescore._key(row), rescore._key(dict(row, direction='removal')))
            self.assertNotEqual(rescore._key(row), rescore._key(dict(row, condition='clause_only')))

    def test_gaussian_cli_deterministic_norm_matched_and_loadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = torch.arange(1, 65, dtype=torch.float32)
            key = '10_main_verb'
            torch.save({key: reference}, root / 'directions_en.pt')
            cmd = [sys.executable, str(ROOT / 'scripts/ablations/build_gaussian_dirs.py'),
                   '--activations_root', tmp, '--lang', 'en', '--layer', '10']
            subprocess.run(cmd, check=True, capture_output=True)
            manifest = json.loads((root / 'gauss_manifest_en_L10_main_verb.json').read_text())
            self.assertEqual(manifest['seeds'], list(range(5)))
            vectors = [torch.load(root / f'directions_en_gauss_seed{s:04d}.pt', weights_only=True)[key]
                       for s in range(5)]
            for vector in vectors:
                torch.testing.assert_close(vector.norm(), reference.norm())
            self.assertFalse(torch.equal(vectors[0], vectors[1]))
            subprocess.run(cmd, check=True, capture_output=True)
            actual = torch.load(root / 'directions_en_gauss_seed0000.pt', weights_only=True)[key]
            torch.testing.assert_close(actual, vectors[0], rtol=0, atol=0)


if __name__ == '__main__':
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main()
