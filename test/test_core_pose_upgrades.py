import importlib.util
import sys
import types
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).parents[1]


def _load_clip_helpers():
    """Load sd_hijack_clip with lightweight stubs so tests run without booting WebUI."""
    saved = {}
    stub_names = ('modules', 'modules.prompt_parser', 'modules.devices', 'modules.sd_hijack', 'modules.sd_emphasis', 'modules.shared')
    for name in stub_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]

    modules_pkg = types.ModuleType('modules')
    modules_pkg.prompt_parser = types.ModuleType('modules.prompt_parser')
    modules_pkg.devices = types.SimpleNamespace(device=torch.device('cpu'), torch_npu_set_device=lambda: None)
    modules_pkg.sd_hijack = types.SimpleNamespace(model_hijack=types.SimpleNamespace(extra_generation_params={}))
    modules_pkg.sd_emphasis = types.ModuleType('modules.sd_emphasis')
    modules_pkg.shared = types.SimpleNamespace(opts=types.SimpleNamespace(sdxl_multi_chunk_pooled=True, emphasis='Original', comma_padding_backtrack=20))

    sys.modules['modules'] = modules_pkg
    sys.modules['modules.prompt_parser'] = modules_pkg.prompt_parser
    sys.modules['modules.devices'] = modules_pkg.devices
    sys.modules['modules.sd_hijack'] = modules_pkg.sd_hijack
    sys.modules['modules.sd_emphasis'] = modules_pkg.sd_emphasis
    sys.modules['modules.shared'] = modules_pkg.shared

    try:
        spec = importlib.util.spec_from_file_location('test_sd_hijack_clip_mod', ROOT / 'modules' / 'sd_hijack_clip.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for name in stub_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def _load_samplers_cfg_helpers():
    """Extract the SDXL pose-preserving CFG functions from ldm_patched/modules/samplers.py."""
    source_path = ROOT / 'ldm_patched' / 'modules' / 'samplers.py'
    source = source_path.read_text(encoding='utf-8')
    start_idx = source.index('def _sigma_pose_ramp(')
    end_idx = source.index('def cfg_function(')
    snippet = source[start_idx:end_idx]
    namespace = {
        'torch': torch,
        'shared': types.SimpleNamespace(
            opts=types.SimpleNamespace(data={}),
            sd_model=types.SimpleNamespace(is_sdxl=True),
        ),
    }
    exec(compile(snippet, str(source_path), 'exec'), namespace)
    return namespace


class CorePoseUpgradesTest(unittest.TestCase):
    def test_multi_chunk_pooled_preserves_single_chunk_exact(self):
        clip_mod = _load_clip_helpers()
        p0 = torch.randn(2, 1280)
        p1 = torch.randn(2, 1280)
        # Batch item 0 and 1 have zero content tokens in chunk 1 -> exact p0 returned.
        out = clip_mod.aggregate_pooled_chunks([p0, p1], [[40.0, 25.0], [0.0, 0.0]], enabled=True)
        self.assertIs(out, p0)

    def test_multi_chunk_pooled_recovers_later_chunk_semantics_and_preserves_norm(self):
        clip_mod = _load_clip_helpers()
        torch.manual_seed(42)
        p_quality = torch.randn(1, 1280)
        p_pose = torch.randn(1, 1280)
        p_quality = p_quality / p_quality.norm(dim=-1, keepdim=True) * 22.0
        p_pose = p_pose / p_pose.norm(dim=-1, keepdim=True) * 22.0

        # Chunk 0 has 70 quality/character tokens; Chunk 1 has 70 pose/camera tokens; Chunk 2 is empty padding.
        p_pad = torch.randn(1, 1280) * 50.0
        c0 = types.SimpleNamespace(tokens=[49406] + [111] * 70 + [49407] * 6, multipliers=[1.0] * 77)
        c1 = types.SimpleNamespace(tokens=[49406] + [222] * 70 + [49407] * 6, multipliers=[1.0] * 77)
        c2 = types.SimpleNamespace(tokens=[49406] + [49407] * 76, multipliers=[1.0] * 77)

        w0 = clip_mod.chunk_pooled_weight(c0, 49407)
        w1 = clip_mod.chunk_pooled_weight(c1, 49407)
        w2 = clip_mod.chunk_pooled_weight(c2, 49407)
        self.assertAlmostEqual(w0, 70.0)
        self.assertAlmostEqual(w1, 70.0)
        self.assertAlmostEqual(w2, 0.0)

        merged = clip_mod.aggregate_pooled_chunks([p_quality, p_pose, p_pad], [[w0], [w1], [w2]], enabled=True)
        # Norm must remain on the exact 22.0 sphere expected by SDXL label_emb.
        self.assertAlmostEqual(float(merged.norm().item()), 22.0, places=4)
        # Merged vector must align positively with BOTH chunk 0 and chunk 1 (pose) and ignore chunk 2 padding.
        cos_q = float(torch.nn.functional.cosine_similarity(merged, p_quality).item())
        cos_p = float(torch.nn.functional.cosine_similarity(merged, p_pose).item())
        self.assertGreater(cos_q, 0.65)
        self.assertGreater(cos_p, 0.65)

    def test_orthogonal_cfg_preserves_full_guidance_at_high_sigma_and_damps_parallel_at_low_sigma(self):
        ns = _load_samplers_cfg_helpers()
        apply_cfg = ns['apply_sdxl_pose_preserving_cfg']
        rescale_cfg = ns['_sdxl_cfg_rescale_post_cfg']

        torch.manual_seed(7)
        uncond = torch.randn(1, 4, 32, 32) * 0.8
        # Build diff with both a parallel component (along cond) and an orthogonal pose component.
        cond = uncond + torch.randn(1, 4, 32, 32) * 0.25
        perf_opts = {
            'sdxl_cfg_pose_protect_sigma': 3.5,
            'sdxl_cfg_parallel_eta': 0.35,
            'sdxl_cfg_outlier_clamp': 10.0,  # disable clamp to isolate projection math
            'sdxl_cfg_rescale': 0.3,
            'sdxl_cfg_rescale_min_cfg': 5.0,
            'sdxl_orthogonal_cfg_enabled': True,
            'is_sdxl': True,
        }
        w = 5.5
        standard = uncond + w * (cond - uncond)

        # At sigma = 8.0 (early pose formation >= 3.5): 100% full standard CFG & zero std-rescale shrinkage.
        high_sigma_out = apply_cfg(cond, uncond, w, torch.tensor([8.0]), perf_opts)
        high_sigma_rescaled = rescale_cfg(high_sigma_out, cond, w, timestep=torch.tensor([8.0]), perf_opts=perf_opts)
        self.assertTrue(torch.allclose(high_sigma_out, standard, atol=1e-5))
        self.assertTrue(torch.allclose(high_sigma_rescaled, standard, atol=1e-5))

        # At sigma = 0.4 (late detail rendering <= 1.0): orthogonal component stays 100%, parallel component drops to 0.35.
        low_sigma_out = apply_cfg(cond, uncond, w, torch.tensor([0.4]), perf_opts)
        delta_low = low_sigma_out - cond
        delta_std = standard - cond
        c_unit = cond / torch.linalg.vector_norm(cond)
        orth_low = delta_low - (delta_low * c_unit).sum() * c_unit
        orth_std = delta_std - (delta_std * c_unit).sum() * c_unit
        par_low = (delta_low * c_unit).sum()
        par_std = (delta_std * c_unit).sum()
        self.assertTrue(torch.allclose(orth_low, orth_std, atol=1e-4))
        self.assertAlmostEqual(float((par_low / par_std).item()), 0.35, places=4)

    def test_outlier_rms_clamp_is_resolution_invariant_and_stops_runaway_spikes(self):
        ns = _load_samplers_cfg_helpers()
        apply_cfg = ns['apply_sdxl_pose_preserving_cfg']
        perf_opts = {
            'sdxl_cfg_pose_protect_sigma': 3.5,
            'sdxl_cfg_parallel_eta': 1.0,
            'sdxl_cfg_outlier_clamp': 2.25,
        }
        torch.manual_seed(99)
        for h, w_px in ((64, 64), (104, 152), (168, 216)):
            cond = torch.randn(1, 4, h, w_px) * 1.0
            # Simulate a catastrophic 8x conflicting-basin spike.
            uncond = cond - torch.randn(1, 4, h, w_px) * 2.5
            guided = apply_cfg(cond, uncond, 5.5, torch.tensor([6.0]), perf_opts)
            update_rms = float((guided - cond).pow(2).mean().sqrt().item())
            cond_rms = max(float(cond.pow(2).mean().sqrt().item()), 0.75)
            self.assertLessEqual(update_rms, 2.25 * cond_rms + 1e-3)


if __name__ == '__main__':
    unittest.main()
