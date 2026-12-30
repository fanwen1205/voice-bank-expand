import unittest

from pipeline.src.stages.s11_similarity import passes_sim, statistics50


class VoiceSimilarity(unittest.TestCase):
    def test_population_and_lower_tail(self):
        stats = statistics50([.8, .4] * 25)
        for key, expected in dict(sim_mean=.6, sim_std=.2, sim_bottom5_mean=.4,
                                  sim_gap=.2, sim_min=.4, sim_max=.8).items():
            self.assertAlmostEqual(stats[key], expected)
        self.assertAlmostEqual(statistics50([.9]*45 + [.6]*5)['sim_bottom5_mean'], .6)

    def test_independent_inclusive_limits(self):
        stats = statistics50([.75]*50)
        self.assertTrue(passes_sim(stats, {}))
        self.assertTrue(passes_sim(stats, dict(min_sim_mean=.75, max_sim_std=0, min_sim_bottom5_mean=.75)))
        self.assertFalse(passes_sim(stats, dict(min_sim_mean=.76)))
        self.assertFalse(passes_sim(stats, dict(min_sim_bottom5_mean=.8)))
        self.assertFalse(passes_sim(statistics50([.8]*49+[.2]), dict(max_sim_std=.01)))

    def test_no_partial_or_invalid_averages(self):
        for values in ([.1]*49, [.1]*51, *([.2]*49+[x] for x in (None, True, float('nan'), 1.1, -1.1))):
            with self.assertRaises(ValueError):
                statistics50(values)

    def test_historical_scores_are_bound_to_audio(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import numpy as np
        from pipeline.src.shared.common import sha256
        from pipeline.src.stages import s11_similarity as sim

        with TemporaryDirectory() as tmp:
            stage = Path(tmp)
            ref = stage/'ref.wav'
            ref.write_bytes(b'ref')
            voice = dict(voice_id='v', language='ja', reference_audio_path=str(ref),
                         reference_sha256=sha256(ref), utterances=[])
            folder = stage/'generated/v'
            folder.mkdir(parents=True)
            scores = {}
            for i in range(50):
                uid = f'v_{i}'
                item = dict(voice_id='v', utt_id=uid, target_text=str(i))
                voice['utterances'].append(item)
                wav = folder/(uid+'.wav')
                wav.write_bytes(uid.encode())
                scores[uid] = dict(item, language='ja', audio_sha256=sha256(wav), status='scored')
            with patch.object(sim, 'reference', return_value=np.array([1., 0.])), \
                    patch.object(sim, 'generated_vector', return_value=np.array([.6, .8])):
                rows = sim.score(stage, voice, scores, None, None, True)
                self.assertEqual([r['sim'] for r in rows], [.6]*50)
                wav.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    sim.score(stage, voice, scores, None, None, True)
                ref.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'invalid REF'):
                    sim.score(stage, voice, scores, None, None, True)
