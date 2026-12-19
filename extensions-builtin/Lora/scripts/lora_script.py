import re

import gradio as gr
from fastapi import FastAPI

import network
import networks
import lora  # noqa:F401
import lora_patches
import lbw_engine
import lbw_schedule
import extra_networks_lora
import ui_extra_networks_lora
from modules import script_callbacks, ui_extra_networks, extra_networks, shared


def unload():
    networks.originals.undo()


def apply_lora_step_windows(params):
    """Gate step-limited LoRA patches for the step about to be denoised.

    Registered unconditionally, but returns immediately unless a LoRA in the
    current stack declared start=/stop=/step=.

    The step counter restarts at zero for every sampling run, so a window has to
    be checked against the pass it is running in:

    * ADetailer inpaints a detected face in its own img2img run. That run does
      not decide composition, so muting the character LoRA there only removes
      identity from the fix. Windows are skipped entirely.
    * Hires fix resamples the image at a different step count. A fractional
      window scales to it correctly, but an absolute step index was calibrated
      for the first pass and would delay the LoRA again during the pass that
      builds the final detail, so absolute windows are skipped.
    """
    forge_objects = getattr(getattr(shared, 'sd_model', None), 'forge_objects', None)
    unet = getattr(forge_objects, 'unet', None)
    if unet is None:
        return
    schedule = lbw_schedule.get_schedule(unet)
    if schedule is None:
        return

    p = getattr(getattr(params, 'denoiser', None), 'p', None)
    if lbw_schedule.should_skip_for_pass(unet, p):
        lbw_schedule.restore(unet)
        return

    step, total_steps = lbw_schedule.resolve_denoiser_step(params)
    lbw_schedule.update(unet, step, total_steps)


def before_ui():
    ui_extra_networks.register_page(ui_extra_networks_lora.ExtraNetworksPageLora())

    networks.extra_network_lora = extra_networks_lora.ExtraNetworkLora()
    extra_networks.register_extra_network(networks.extra_network_lora)
    extra_networks.register_extra_network_alias(networks.extra_network_lora, "lyco")


networks.originals = lora_patches.LoraPatches()

script_callbacks.on_model_loaded(networks.assign_network_names_to_compvis_modules)
script_callbacks.on_script_unloaded(unload)
script_callbacks.on_before_ui(before_ui)
script_callbacks.on_infotext_pasted(networks.infotext_pasted)
script_callbacks.on_cfg_denoiser(apply_lora_step_windows, name='lora_step_windows')


shared.options_templates.update(shared.options_section(('extra_networks', "Extra Networks"), {
    "sd_lora": shared.OptionInfo("None", "Add network to prompt", gr.Dropdown, lambda: {"choices": ["None", *networks.available_networks]}, refresh=networks.list_available_networks),
    "lora_preferred_name": shared.OptionInfo("Alias from file", "When adding to prompt, refer to Lora by", gr.Radio, {"choices": ["Alias from file", "Filename"]}),
    "lora_add_hashes_to_infotext": shared.OptionInfo(True, "Add Lora hashes to infotext"),
    "lora_bundled_ti_to_infotext": shared.OptionInfo(True, "Add Lora name as TI hashes for bundled Textual Inversion").info('"Add Textual Inversion hashes to infotext" needs to be enabled'),
    "lora_show_all": shared.OptionInfo(False, "Always show all networks on the Lora page").info("otherwise, those detected as for incompatible version of Stable Diffusion will be hidden"),
    "lora_hide_unknown_for_versions": shared.OptionInfo([], "Hide networks of unknown versions for model versions", gr.CheckboxGroup, {"choices": ["SD1", "SD2", "SDXL"]}),
    "lora_in_memory_limit": shared.OptionInfo(0, "Number of Lora networks to keep cached in memory", gr.Number, {"precision": 0}),
    "lora_not_found_warning_console": shared.OptionInfo(False, "Lora not found warning in console"),
    "lora_not_found_gradio_warning": shared.OptionInfo(False, "Lora not found warning popup in webui"),
    "lora_clamp_effective_weight": shared.OptionInfo(True, "Cap effective LoRA block weight at 1.0").info("role= presets multiply the strength written in the prompt, so 0.9 could apply as 1.03; capping keeps the prompt number honest and stops the LoRA imposing its dataset's posing. Disable to reproduce images made before this was added"),
    "lora_normalize_stack_overload": shared.OptionInfo(True, "Normalize overloaded LoRA stacks per block").info("proportionally scales overlapping LoRAs when their concurrent weight on the same block exceeds the stack ceiling, preventing multi-LoRA pose lock and latent saturation artifacts"),
    "lora_stack_ceiling": shared.OptionInfo(1.25, "Maximum combined LoRA weight per block", gr.Slider, {"minimum": 1.0, "maximum": 2.0, "step": 0.05}).info("used when 'Normalize overloaded LoRA stacks per block' is enabled"),
    "lora_schedule_te": shared.OptionInfo(True, "Gate Text-Encoder (CLIP) conditioning with LoRA step windows").info("pre-encodes clean prompt conditioning for steps outside start=/stop=/step= windows so delayed character LoRAs do not leak solo-portrait CLIP bias into early pose formation"),
}))


shared.options_templates.update(shared.options_section(('compatibility', "Compatibility"), {
    "lora_functional": shared.OptionInfo(False, "Lora/Networks: use old method that takes longer when you have multiple Loras active and produces same results as kohya-ss/sd-webui-additional-networks extension"),
}))


def create_lora_json(obj: network.NetworkOnDisk):
    return {
        "name": obj.name,
        "alias": obj.alias,
        "path": obj.filename,
        "metadata": obj.metadata,
    }


def api_networks(_: gr.Blocks, app: FastAPI):
    @app.get("/sdapi/v1/loras")
    async def get_loras():
        return [create_lora_json(obj) for obj in networks.available_networks.values()]

    @app.post("/sdapi/v1/refresh-loras")
    async def refresh_loras():
        return networks.list_available_networks()


script_callbacks.on_app_started(api_networks)

re_lora = re.compile("<lora:([^:]+):")


def infotext_pasted(infotext, d):
    hashes = d.get("Lora hashes")
    if not hashes:
        return

    hashes = [x.strip().split(':', 1) for x in hashes.split(",")]
    hashes = {x[0].strip().replace(",", ""): x[1].strip() for x in hashes}

    def network_replacement(m):
        alias = m.group(1)
        shorthash = hashes.get(alias)
        if shorthash is None:
            return m.group(0)

        network_on_disk = networks.available_network_hash_lookup.get(shorthash)
        if network_on_disk is None:
            return m.group(0)

        return f'<lora:{network_on_disk.get_alias()}:'

    d["Prompt"] = re.sub(re_lora, network_replacement, d["Prompt"])


script_callbacks.on_infotext_pasted(infotext_pasted)

shared.opts.onchange("lora_in_memory_limit", networks.purge_networks_from_memory)
