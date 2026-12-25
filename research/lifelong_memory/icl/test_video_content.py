"""Amax CPU tests: byte parity with official decoder using an explicit frame source.

This checks the sampling/resize adapter, not equivalence to a lossy video codec.
"""
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .video_content import FPS, frame_video


class FrameParity(unittest.TestCase):
    def test_official_strict_decoder_byte_parity(self):
        # Import before patch.dict restores sys.modules: native torch operator
        # registrations cannot be undone by dropping imported module entries.
        from torchvision.transforms.v2.functional import resize
        from ora.inference.qwen3_5_video_chat import decode_chat_video
        class Estimator:
            temporal_patch_size = 2
            patch_size = 16
            spatial_merge_size = 2
            max_pixels = 10**9
            def video_tokens(self, frames, height, width):
                return ((frames+1)//2)*(height//32)*(width//32)
            def resized_size(self, frames, height, width):
                return height, width
        cfg = SimpleNamespace(video_token_estimator=lambda: Estimator())
        src = (torch.arange(19*3*64*96) % 251).to(torch.uint8).reshape(19, 3, 64, 96)
        class Decoder:
            def __init__(self, *args, **kwargs):
                self.metadata = SimpleNamespace(duration_seconds=len(src)/FPS, average_fps=FPS,
                    begin_stream_seconds=0., width=96, height=64, num_frames=len(src))
            def get_frames_in_range(self, a, b):
                return SimpleNamespace(data=src[a:b], pts_seconds=torch.arange(a, b, dtype=torch.float64)/FPS)
            def get_frames_played_at(self, seconds):
                idx = np.searchsorted(np.arange(len(src))/FPS, seconds, side="right")-1
                return SimpleNamespace(data=src[idx], pts_seconds=torch.tensor(idx, dtype=torch.float64)/FPS)
        codec, decoders = ModuleType("torchcodec"), ModuleType("torchcodec.decoders")
        decoders.VideoDecoder = Decoder
        with patch.dict(sys.modules, {"torchcodec": codec, "torchcodec.decoders": decoders}):
            for budget, resolution in ((1000, None), (12, None), (6, None), (1000, (64,32))):
                with self.subTest(budget=budget, resolution=resolution):
                    actual, _ = frame_video(src, cfg, token_budget=budget, max_resolution=resolution)
                    expected = decode_chat_video("synthetic", cfg, token_budget=budget,
                        strict_video_token_budget=True, max_fps=FPS, max_resolution=resolution)
                    for field in ("frames", "timestamps"):
                        self.assertTrue(torch.equal(actual[field], expected[field]), field)
                    for field in ("window", "fps", "type"):
                        self.assertEqual(actual[field], expected[field])

    def test_rejects_wrong_frame_layout(self):
        with self.assertRaises(ValueError):
            frame_video(torch.zeros(3,64,64,3, dtype=torch.uint8), None)


if __name__ == "__main__":
    unittest.main()
