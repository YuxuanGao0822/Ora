"""CPU checks with the real HFSession loop and Transformers hybrid cache."""
import importlib.util
import json
from types import SimpleNamespace as NS
import unittest

POLICY_ENV = all(importlib.util.find_spec(pkg) for pkg in ("torch", "transformers"))
if POLICY_ENV:
    import numpy as np
    import torch

    from research.lifelong_memory.fsq_candidates import install
    from research.ora_sim.hf_session import HFSession


class TinyEngine:
    """Slot zero is uniform. Later slots depend on the previous row's token."""
    training = False
    observations = 0
    calls = 0
    done = False

    def __init__(self):
        self.config = NS(layer_types=["full_attention", "linear_attention"], per_layer_config=[None, None])
        self.config.get_text_config = lambda decoder: self.config

    def get_input_embeddings(self):
        return NS(weight=torch.zeros(1))

    def __call__(self, input_ids, position_ids, past_key_values, pixel_values=None, **kwargs):
        self.calls += 1
        kv, gdn = past_key_values.layers
        rows = len(input_ids)
        x = input_ids.float().view(rows, 1, 1)
        kv.update(x.unsqueeze(1), x.unsqueeze(1))
        if gdn.conv_states[0] is None:
            gdn.update_conv_state(x)
            gdn.update_recurrent_state(x)
        else:
            gdn.conv_states[0].add_(x)
            gdn.recurrent_states[0].add_(x)
        logits = torch.full((rows, 1, 128), -100.)
        if pixel_values is not None:
            self.observations += 1
            logits[:, 0, 1:17] = 0
            if self.done:
                logits[:, 0, 83] = 1
        else:
            if not torch.all(position_ids == 7 + kv.get_seq_length() - 1):
                raise AssertionError("Wrong M-RoPE offset")
            logits.scatter_(2, input_ids.unsqueeze(-1) + 16, 0.)
        return NS(logits=logits, past_key_values=past_key_values)


@unittest.skipUnless(POLICY_ENV, "requires the policy environment")
class CandidateTest(unittest.IsolatedAsyncioTestCase):
    async def session(self):
        slots = [range(1 + 16*i, 17 + 16*i) for i in range(5)]
        protocol = NS(action_schedule=slots, route=NS(allowed_token_ids=[*slots[0], 83]),
                      stop_token_id=81, done_token_id=83, vocabulary_size=128)
        cfg = NS(max_context_tokens=128, max_text_tokens=16, newline_token_id=82)
        hf = HFSession(TinyEngine(), cfg, protocol, None, (85, 86), "test", 13)
        await hf.open()
        self.addAsyncCleanup(hf.close)
        return hf

    def turn(self, hf):
        obs = NS(input_ids=torch.tensor([87]), position_ids=torch.full((3, 1), 7),
                 pixel_values=torch.zeros(1), image_grid_thw=torch.ones(1))
        return hf.generate(obs, [0., 10, .05, 25], guard=[0, 1, 17, 33, 49, 65])

    def install(self, hf):
        decoder = NS(decode=lambda row: np.tile(np.asarray(row)[:, None], (1, 20)))
        return install(NS(session=hf, backend=NS(policy=NS(decoder=decoder))), batch_size=4)

    async def test_only_selected_branch_is_committed(self):
        baseline = await self.turn(await self.session())
        hf = await self.session()
        control = self.install(hf)

        def rank(actions, logp):
            self.assertEqual(actions.shape, (8, 5, 20))
            np.testing.assert_allclose(logp, -np.log(16), atol=1e-5)
            return actions[:, 0, 0], {}

        control.reranker = rank
        kind, actual, fired = await self.turn(hf)
        record = control.last
        json.dumps(record, allow_nan=False)
        self.assertEqual(hf.engine.observations, 1)
        self.assertEqual(hf.engine.calls, 8 + 3 * 4)
        self.assertEqual((kind, record["token_ids"][0], record["guard_fired"][0]), baseline)
        for row in record["token_ids"]:
            self.assertIn(row[0], range(2, 17))
            self.assertEqual(row, [row[0] + 16*i for i in range(5)])
        self.assertEqual(actual, max(record["token_ids"]))
        self.assertEqual(fired, record["guard_fired"][record["selected"]])
        self.assertEqual(hf._kv[0].get_seq_length(), 0)
        gdn = hf.cache.layers[1]
        for state in (gdn.conv_states, gdn.recurrent_states):
            self.assertEqual(state[0].item(), 87 + sum(actual) + 81 + 82)
        hf.engine.done = True
        self.assertEqual((await self.turn(hf))[0], "done")
        self.assertIsNone(control.last)

    async def test_disabled_is_native(self):
        hf = await self.session()
        control = self.install(hf)
        self.assertEqual(await self.turn(hf), await self.turn(await self.session()))
        self.assertEqual(hf.engine.calls, 8)
        self.assertIsNone(control.last)
