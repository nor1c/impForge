import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace


SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "prompts_from_file.py"


def _load_prompts_from_file(monkeypatch):
    captured = []

    class FakeScript:
        def elem_id(self, item_id):
            return f"prompts_from_file_{item_id}"

    class FakeProcessed:
        def __init__(self, p, images, seed, info, all_prompts=None, infotexts=None):
            self.p = p
            self.images = images
            self.seed = seed
            self.info = info
            self.all_prompts = all_prompts or []
            self.infotexts = infotexts or []

    def fake_process_images(copy_p):
        captured.append(copy_p)
        return FakeProcessed(
            copy_p,
            images=[f"img:{copy_p.prompt}"],
            seed=copy_p.seed,
            info="",
            all_prompts=[copy_p.prompt],
            infotexts=[copy_p.prompt],
        )

    fake_state = SimpleNamespace(job_count=0, job_no=0, job="")

    fake_modules = types.ModuleType("modules")
    fake_scripts = types.ModuleType("modules.scripts")
    fake_scripts.Script = FakeScript
    fake_sd_samplers = types.ModuleType("modules.sd_samplers")
    fake_sd_samplers.samplers_map = {}
    fake_errors = types.ModuleType("modules.errors")
    fake_errors.report = lambda *args, **kwargs: None
    fake_sd_models = types.ModuleType("modules.sd_models")
    fake_sd_models.get_closet_checkpoint_match = lambda tag: SimpleNamespace(name=tag)
    fake_processing = types.ModuleType("modules.processing")
    fake_processing.Processed = FakeProcessed
    fake_processing.process_images = fake_process_images
    fake_shared = types.ModuleType("modules.shared")
    fake_shared.state = fake_state

    fake_modules.scripts = fake_scripts
    fake_modules.sd_samplers = fake_sd_samplers
    fake_modules.errors = fake_errors
    fake_modules.sd_models = fake_sd_models
    fake_modules.processing = fake_processing
    fake_modules.shared = fake_shared

    monkeypatch.setitem(sys.modules, "modules", fake_modules)
    monkeypatch.setitem(sys.modules, "modules.scripts", fake_scripts)
    monkeypatch.setitem(sys.modules, "modules.sd_samplers", fake_sd_samplers)
    monkeypatch.setitem(sys.modules, "modules.errors", fake_errors)
    monkeypatch.setitem(sys.modules, "modules.sd_models", fake_sd_models)
    monkeypatch.setitem(sys.modules, "modules.processing", fake_processing)
    monkeypatch.setitem(sys.modules, "modules.shared", fake_shared)

    if "gradio" not in sys.modules:
        fake_gr = types.ModuleType("gradio")
        monkeypatch.setitem(sys.modules, "gradio", fake_gr)

    spec = importlib.util.spec_from_file_location("prompts_from_file_under_test", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, captured


def _make_p(prompt="", negative_prompt="", hr_prompt="", hr_negative_prompt=""):
    return SimpleNamespace(
        prompt=prompt,
        negative_prompt=negative_prompt,
        hr_prompt=hr_prompt,
        hr_negative_prompt=hr_negative_prompt,
        n_iter=1,
        batch_size=1,
        seed=42,
        do_not_save_grid=False,
        override_settings={},
    )


def test_combine_prompt_replaces_default_placeholder_in_middle(monkeypatch):
    mod, _ = _load_prompts_from_file(monkeypatch)
    base = "prompt1, prompt2,\n[prompt],\nprompt3, prompt4,"
    result = mod.combine_prompt(base, "looking at viewer", prompt_position="end")
    assert result == "prompt1, prompt2,\nlooking at viewer,\nprompt3, prompt4,"


def test_combine_prompt_replaces_multiple_occurrences(monkeypatch):
    mod, _ = _load_prompts_from_file(monkeypatch)
    base = "a [prompt] wearing [prompt] hat"
    assert mod.combine_prompt(base, "red", prompt_position="start") == "a red wearing red hat"


def test_combine_prompt_custom_placeholder_and_trimming(monkeypatch):
    mod, _ = _load_prompts_from_file(monkeypatch)
    base = "prompt1, {insert}, prompt2"
    assert mod.combine_prompt(base, "smiling", prompt_position="end", placeholder=" {insert} ") == "prompt1, smiling, prompt2"


def test_combine_prompt_falls_back_to_start_or_end_when_placeholder_absent_or_blank(monkeypatch):
    mod, _ = _load_prompts_from_file(monkeypatch)
    assert mod.combine_prompt("prompt1, prompt2", "looking at viewer", "start") == "looking at viewer prompt1, prompt2"
    assert mod.combine_prompt("prompt1, prompt2", "looking at viewer", "end") == "prompt1, prompt2 looking at viewer"
    assert mod.combine_prompt("prompt1, [prompt], prompt2", "looking at viewer", "end", placeholder="") == "prompt1, [prompt], prompt2 looking at viewer"


def test_run_replaces_placeholder_across_multiple_lines(monkeypatch):
    mod, captured = _load_prompts_from_file(monkeypatch)
    script = mod.Script()
    p = _make_p(prompt="prompt1, prompt2,\n[prompt],\nprompt3, prompt4,")

    res = script.run(p, False, False, "end", "looking at viewer\nsmiling")

    assert [c.prompt for c in captured] == [
        "prompt1, prompt2,\nlooking at viewer,\nprompt3, prompt4,",
        "prompt1, prompt2,\nsmiling,\nprompt3, prompt4,",
    ]
    assert res.all_prompts == [
        "prompt1, prompt2,\nlooking at viewer,\nprompt3, prompt4,",
        "prompt1, prompt2,\nsmiling,\nprompt3, prompt4,",
    ]


def test_run_handles_negative_and_hires_prompts_and_missing_prompt_arg(monkeypatch):
    mod, captured = _load_prompts_from_file(monkeypatch)
    script = mod.Script()
    p = _make_p(
        prompt="base, [prompt], tail",
        negative_prompt="lowres, [prompt], blurry",
        hr_prompt="hr_base, [prompt], hr_tail",
        hr_negative_prompt="hr_neg, [prompt]",
    )

    lines = '\n'.join([
        '--prompt "looking at viewer" --negative_prompt "bad hands"',
        '--seed 99',
    ])
    script.run(p, False, False, "end", lines, "[prompt]")

    assert captured[0].prompt == "base, looking at viewer, tail"
    assert captured[0].negative_prompt == "lowres, bad hands, blurry"
    assert captured[0].hr_prompt == "hr_base, looking at viewer, hr_tail"
    assert captured[0].hr_negative_prompt == "hr_neg, bad hands"

    # Line without --prompt / --negative_prompt strips the placeholder instead of passing literal [prompt]
    assert captured[1].prompt == "base, , tail"
    assert captured[1].negative_prompt == "lowres, , blurry"
    assert captured[1].hr_prompt == "hr_base, , hr_tail"
    assert captured[1].hr_negative_prompt == "hr_neg, "


def test_run_preserves_existing_behavior_without_placeholder_and_empty_base(monkeypatch):
    mod, captured = _load_prompts_from_file(monkeypatch)
    script = mod.Script()

    p_no_placeholder = _make_p(prompt="prompt1, prompt2")
    script.run(p_no_placeholder, False, False, "end", "looking at viewer")
    assert captured[-1].prompt == "prompt1, prompt2 looking at viewer"

    p_empty = _make_p(prompt="")
    script.run(p_empty, False, False, "end", "looking at viewer")
    assert captured[-1].prompt == "looking at viewer"
