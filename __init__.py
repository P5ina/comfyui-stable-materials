"""
ComfyUI-StableMaterials

Generate PBR material maps (basecolor, normal, height, roughness, metallic)
from text or image prompts using StableMaterials.

https://github.com/P5ina/comfyui-stable-materials
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
