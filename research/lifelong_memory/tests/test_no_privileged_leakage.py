"""The station and the policy share only the three JPEGs and measured 20-D state."""
import unittest

from research.lifelong_memory.policy import policy_input


class PolicyBoundaryTest(unittest.TestCase):
    def test_privileged_fields_and_episode_identity_do_not_cross(self):
        frames = [b"base", b"left wrist", b"right wrist"]
        state = [i / 20 for i in range(20)]
        expected = {"images": frames, "state": state}
        for i in (0, 1):
            capture = dict(
                jpegs=frames, images=[f"depth-{i}"], state=state, q=[i] * 14,
                metrics={"success": bool(i), "progress": i}, qpos=[i], contact=i,
                info={"physics_profile": i}, mass=i + 1, friction=i + 1, depth=i,
                prompt=f"condition {i}", seed=i, policy_seed=i, stream_id=i, path=f"/P{i}",
                t_copy=i, action_temperature=i, proprioception_noise=bool(i),
            )
            self.assertEqual(policy_input(capture), expected)
        self.assertEqual(policy_input(expected), expected)

    def test_projection_copies_the_station_buffers(self):
        capture = {"jpegs": [b"a", b"b", b"c"], "state": [0.0] * 20}
        observed = policy_input(capture)
        capture["state"][0] = 1.0
        capture["jpegs"][0] = b"next"
        self.assertEqual(observed["images"][0], b"a")
        self.assertEqual(observed["state"][0], 0.0)
        self.assertNotEqual(observed, policy_input(capture))

    def test_no_extra_camera_or_state_channel(self):
        for cameras, dimensions in ((4, 20), (3, 21)):
            with self.assertRaises(ValueError):
                policy_input({"images": [b"jpeg"] * cameras, "state": [0.0] * dimensions})


if __name__ == "__main__":
    unittest.main()
