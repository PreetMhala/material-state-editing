"""
render_rust_dataset_for_marble.py
=================================

Batch rust dataset renderer for MARBLE rust MLP training.

Input:
    /home/pmhala/rust_render_inputs/glbs/*.glb
    /home/pmhala/rust_render_inputs/hdri/*.exr

Output:
    /home/pmhala/rust_dataset_marble/
        <object_name>/
            view_0/
                <hdri_name>/
                    intensity_0.0.png
                    intensity_0.2.png
                    intensity_0.4.png
                    intensity_0.6.png
                    intensity_0.8.png
                    intensity_1.0.png
                    metadata.json

This preserves the tested camera / normalization / lighting / rust overlay logic
from the old single-object rust renderer, while changing only:
    1. single GLB  -> batch GLBs
    2. single HDRI -> 4 HDRIs
    3. old output  -> MLP-friendly grouped output
"""

import bpy
import os
import math
import json
import re
import traceback
from pathlib import Path
from mathutils import Vector


# =============================================================================
# SERVER PATH CONFIGURATION
# =============================================================================

GLB_DIR = "/home/pmhala/rust_render_inputs/glbs"
HDRI_DIR = "/home/pmhala/rust_render_inputs/hdri"
OUTPUT_ROOT = "/home/pmhala/rust_dataset_marble"

HDRI_PATHS = [
    "/home/pmhala/rust_render_inputs/hdri/ferndale_studio_01_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/ferndale_studio_08_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/qwantani_dusk_2_puresky_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/qwantani_noon_puresky_4k.exr",
]

# Rust levels for paired CLIP-offset training
RUST_LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# Render settings from old tested rust script
RENDER_RES_X = 1024
RENDER_RES_Y = 1024
RENDER_ENGINE = "CYCLES"
CYCLES_SAMPLES = 128
CAMERA_FOCAL_LENGTH = 55

# Target normalized object size
TARGET_OBJECT_SIZE = 2.0

# Camera / view settings from old tested rust script
VIEW_ANGLES_DEGREES = [45, 135, 225, 315]
CAMERA_DISTANCE_MULTIPLIER = 2.8
CAMERA_HEIGHT_MULTIPLIER = 0.35
CAMERA_TARGET_HEIGHT_MULTIPLIER = 0.05

# Per-object rotation correction map.
# Add object-specific corrections here if any uploaded GLB imports sideways.
OBJECT_ROTATION_CORRECTIONS = {
    "019_Templar_Shield.glb": (0, 0, 0),
}

DEFAULT_OBJECT_ROTATION_DEGREES = (0, 0, 0)


# =============================================================================
# BASIC UTILITIES
# =============================================================================

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def safe_name(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem)
    return stem.strip("_")


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    for block in list(bpy.data.meshes):
        if block.users == 0:
            bpy.data.meshes.remove(block)

    for block in list(bpy.data.materials):
        if block.users == 0:
            bpy.data.materials.remove(block)

    for block in list(bpy.data.images):
        if block.users == 0:
            bpy.data.images.remove(block)

    for block in list(bpy.data.cameras):
        if block.users == 0:
            bpy.data.cameras.remove(block)

    for block in list(bpy.data.lights):
        if block.users == 0:
            bpy.data.lights.remove(block)

    for block in list(bpy.data.worlds):
        if block.users == 0:
            bpy.data.worlds.remove(block)


def set_render_settings():
    scene = bpy.context.scene
    scene.render.engine = RENDER_ENGINE

    # Keep this as CPU to match your tested script exactly.
    # Change to GPU later only after verifying outputs.
    scene.cycles.device = "CPU"
    scene.cycles.samples = CYCLES_SAMPLES

    scene.render.resolution_x = RENDER_RES_X
    scene.render.resolution_y = RENDER_RES_Y
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.8
    scene.use_nodes = False

    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True


def load_hdri_environment(hdri_path: str):
    if not os.path.exists(hdri_path):
        raise FileNotFoundError(f"HDRI not found: {hdri_path}")

    world = bpy.context.scene.world
    world.use_nodes = True

    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    coord = nt.nodes.new("ShaderNodeTexCoord")

    env.image = bpy.data.images.load(hdri_path, check_existing=True)
    bg.inputs["Strength"].default_value = 1.0

    nt.links.new(coord.outputs["Generated"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    print(f"  Loaded HDRI: {os.path.basename(hdri_path)}")


def import_glb(glb_path: str):
    bpy.ops.import_scene.gltf(filepath=glb_path)
    mesh_objects = [o for o in bpy.context.selected_objects if o.type == "MESH"]

    if not mesh_objects:
        mesh_objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]

    return mesh_objects


def ensure_material_slots(mesh_objects):
    for obj in mesh_objects:
        if obj.type != "MESH":
            continue

        if len(obj.material_slots) == 0:
            fallback = bpy.data.materials.new(name=f"{obj.name}_AutoMaterial")
            fallback.use_nodes = True
            obj.data.materials.append(fallback)

        for idx, slot in enumerate(obj.material_slots):
            if slot.material is None:
                fallback = bpy.data.materials.new(name=f"{obj.name}_AutoMaterial_{idx}")
                fallback.use_nodes = True
                slot.material = fallback


# =============================================================================
# OBJECT NORMALIZATION — from old tested script
# =============================================================================

def compute_bounds(mesh_objects):
    corners = []

    for obj in mesh_objects:
        for corner in obj.bound_box:
            corners.append(obj.matrix_world @ Vector(corner))

    if not corners:
        return Vector((0, 0, 0)), Vector((1, 1, 1))

    min_c = Vector((
        min(v.x for v in corners),
        min(v.y for v in corners),
        min(v.z for v in corners),
    ))

    max_c = Vector((
        max(v.x for v in corners),
        max(v.y for v in corners),
        max(v.z for v in corners),
    ))

    return min_c, max_c


def normalize_object_upright(mesh_objects, glb_path: str, target_size: float = 2.0):
    """
    1. Apply per-object rotation correction.
    2. Center object at world origin.
    3. Scale so largest bbox dimension == target_size.
    4. Ground object so lowest vertex sits at Z=0.
    """
    glb_name = os.path.basename(glb_path)
    rot_deg = OBJECT_ROTATION_CORRECTIONS.get(glb_name, DEFAULT_OBJECT_ROTATION_DEGREES)
    rot_rad = tuple(math.radians(d) for d in rot_deg)

    for obj in mesh_objects:
        obj.rotation_euler[0] += rot_rad[0]
        obj.rotation_euler[1] += rot_rad[1]
        obj.rotation_euler[2] += rot_rad[2]

    bpy.context.view_layer.update()

    min_c, max_c = compute_bounds(mesh_objects)
    center = (min_c + max_c) * 0.5
    extent = max_c - min_c
    largest_dim = max(extent.x, extent.y, extent.z)
    scale_factor = target_size / max(largest_dim, 1e-6)

    for obj in mesh_objects:
        obj.location -= center
        obj.location *= scale_factor
        obj.scale *= scale_factor

    bpy.context.view_layer.update()

    min_c, _ = compute_bounds(mesh_objects)

    for obj in mesh_objects:
        obj.location.z -= min_c.z

    bpy.context.view_layer.update()

    print(f"  Normalized: scale×{scale_factor:.3f}, rot={rot_deg}")


# =============================================================================
# CAMERA / LIGHTING — from old tested script
# =============================================================================

def look_at(obj, target: Vector):
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_camera() -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("RustCam")
    cam_data.lens = CAMERA_FOCAL_LENGTH

    cam = bpy.data.objects.new("RustCam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    return cam


def set_camera_turntable_view(camera, mesh_objects, view_idx: int, angle_deg: float):
    min_c, max_c = compute_bounds(mesh_objects)
    center = (min_c + max_c) * 0.5
    extent = max_c - min_c

    radius = max(extent.x, extent.y) * CAMERA_DISTANCE_MULTIPLIER
    height = center.z + extent.z * CAMERA_HEIGHT_MULTIPLIER

    target = Vector((
        center.x,
        center.y,
        center.z + extent.z * CAMERA_TARGET_HEIGHT_MULTIPLIER,
    ))

    angle_rad = math.radians(angle_deg)

    camera.location = Vector((
        center.x + radius * math.cos(angle_rad),
        center.y + radius * math.sin(angle_rad),
        height,
    ))

    look_at(camera, target)


def setup_extra_reflection_lights(mesh_objects):
    min_c, max_c = compute_bounds(mesh_objects)
    center = (min_c + max_c) * 0.5
    extent = max_c - min_c
    size = max(extent.x, extent.y, extent.z)

    for name, energy, offset in [
        ("Key", 500, (size * 1.8, -size * 1.4, size * 1.5)),
        ("Fill", 150, (-size * 1.4, -size * 1.0, size * 0.6)),
        ("Rim", 200, (0.0, size * 1.6, size * 1.3)),
    ]:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy

        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)

        lo.location = center + Vector(offset)
        look_at(lo, center)


# =============================================================================
# RUST LAYER — from old tested script
# =============================================================================

def add_rust_layer(material, intensity: float, seed: int = 42):
    intensity = max(0.0, min(1.0, float(intensity)))

    if intensity <= 0.0:
        return None

    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links

    output = _ensure_material_output(nodes)
    original_surface = _find_surface_output(output)
    principled = _find_primary_principled(nodes)

    texcoord = nodes.new("ShaderNodeTexCoord")

    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value[2] = seed * 0.173
    mapping.inputs["Scale"].default_value = (1.6, 1.6, 1.6)
    links.new(texcoord.outputs["Object"], mapping.inputs["Vector"])

    broad_noise = nodes.new("ShaderNodeTexNoise")
    broad_noise.inputs["Scale"].default_value = 4.0
    broad_noise.inputs["Detail"].default_value = 8.0
    broad_noise.inputs["Roughness"].default_value = 0.55
    broad_noise.inputs["Distortion"].default_value = 0.10
    links.new(mapping.outputs["Vector"], broad_noise.inputs["Vector"])

    medium_noise = nodes.new("ShaderNodeTexNoise")
    medium_noise.inputs["Scale"].default_value = 13.0
    medium_noise.inputs["Detail"].default_value = 10.0
    medium_noise.inputs["Roughness"].default_value = 0.68
    medium_noise.inputs["Distortion"].default_value = 0.16
    links.new(mapping.outputs["Vector"], medium_noise.inputs["Vector"])

    fine_noise = nodes.new("ShaderNodeTexNoise")
    fine_noise.inputs["Scale"].default_value = 28.0
    fine_noise.inputs["Detail"].default_value = 12.0
    fine_noise.inputs["Roughness"].default_value = 0.70
    fine_noise.inputs["Distortion"].default_value = 0.20
    links.new(mapping.outputs["Vector"], fine_noise.inputs["Vector"])

    mask_mul = nodes.new("ShaderNodeMath")
    mask_mul.operation = "MULTIPLY"
    links.new(broad_noise.outputs["Fac"], mask_mul.inputs[0])
    links.new(medium_noise.outputs["Fac"], mask_mul.inputs[1])

    mask_add = nodes.new("ShaderNodeMath")
    mask_add.operation = "ADD"
    mask_add.use_clamp = True
    links.new(mask_mul.outputs["Value"], mask_add.inputs[0])
    links.new(fine_noise.outputs["Fac"], mask_add.inputs[1])

    rust_field = nodes.new("ShaderNodeMath")
    rust_field.operation = "MULTIPLY"
    rust_field.inputs[1].default_value = 0.65
    links.new(mask_add.outputs["Value"], rust_field.inputs[0])

    dark_bias = _build_dark_surface_bias(nodes, links, principled)
    metallic_bias = _build_metallic_bias(nodes, links, principled)
    ao_bias = _build_ao_bias(nodes, links)

    combined_bias = nodes.new("ShaderNodeMath")
    combined_bias.operation = "MULTIPLY"
    links.new(dark_bias, combined_bias.inputs[0])
    links.new(metallic_bias, combined_bias.inputs[1])

    combined_bias_ao = nodes.new("ShaderNodeMath")
    combined_bias_ao.operation = "ADD"
    combined_bias_ao.use_clamp = True
    links.new(combined_bias.outputs["Value"], combined_bias_ao.inputs[0])
    links.new(ao_bias, combined_bias_ao.inputs[1])

    rust_mask = nodes.new("ShaderNodeMath")
    rust_mask.operation = "MULTIPLY"
    links.new(rust_field.outputs["Value"], rust_mask.inputs[0])
    links.new(combined_bias_ao.outputs["Value"], rust_mask.inputs[1])

    intensity_value = nodes.new("ShaderNodeValue")
    intensity_value.outputs["Value"].default_value = intensity

    coverage_bias = nodes.new("ShaderNodeMath")
    coverage_bias.operation = "MULTIPLY"
    coverage_bias.inputs[1].default_value = 0.55
    links.new(intensity_value.outputs["Value"], coverage_bias.inputs[0])

    rust_coverage = nodes.new("ShaderNodeMath")
    rust_coverage.operation = "ADD"
    rust_coverage.use_clamp = True
    links.new(rust_mask.outputs["Value"], rust_coverage.inputs[0])
    links.new(coverage_bias.outputs["Value"], rust_coverage.inputs[1])

    rust_coverage_ramp = nodes.new("ShaderNodeValToRGB")
    rust_coverage_ramp.color_ramp.elements[0].position = 0.58
    rust_coverage_ramp.color_ramp.elements[1].position = 0.82
    links.new(rust_coverage.outputs["Value"], rust_coverage_ramp.inputs["Fac"])

    opacity_scale = nodes.new("ShaderNodeMath")
    opacity_scale.operation = "MULTIPLY"
    opacity_scale.inputs[1].default_value = 0.58
    links.new(intensity_value.outputs["Value"], opacity_scale.inputs[0])

    rust_opacity = nodes.new("ShaderNodeMath")
    rust_opacity.operation = "MULTIPLY"
    links.new(rust_coverage_ramp.outputs["Color"], rust_opacity.inputs[0])
    links.new(opacity_scale.outputs["Value"], rust_opacity.inputs[1])

    rust_color_noise = nodes.new("ShaderNodeTexNoise")
    rust_color_noise.inputs["Scale"].default_value = 9.0
    rust_color_noise.inputs["Detail"].default_value = 9.0
    rust_color_noise.inputs["Roughness"].default_value = 0.50
    rust_color_noise.inputs["Distortion"].default_value = 0.05
    links.new(mapping.outputs["Vector"], rust_color_noise.inputs["Vector"])

    rust_color = nodes.new("ShaderNodeValToRGB")
    rust_color.color_ramp.elements[0].position = 0.18
    rust_color.color_ramp.elements[1].position = 0.82
    rust_color.color_ramp.elements[0].color = (0.07, 0.025, 0.012, 1.0)
    rust_color.color_ramp.elements[1].color = (0.34, 0.12, 0.035, 1.0)
    links.new(rust_color_noise.outputs["Fac"], rust_color.inputs["Fac"])

    rust_bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(rust_color.outputs["Color"], rust_bsdf.inputs["Base Color"])
    rust_bsdf.inputs["Roughness"].default_value = 0.96
    rust_bsdf.inputs["Metallic"].default_value = 0.02

    if "Specular IOR Level" in rust_bsdf.inputs:
        rust_bsdf.inputs["Specular IOR Level"].default_value = 0.22

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22 * intensity
    bump.inputs["Distance"].default_value = 0.05
    links.new(rust_coverage.outputs["Value"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], rust_bsdf.inputs["Normal"])

    mix = nodes.new("ShaderNodeMixShader")
    links.new(original_surface, mix.inputs[1])
    links.new(rust_bsdf.outputs["BSDF"], mix.inputs[2])
    links.new(rust_opacity.outputs["Value"], mix.inputs["Fac"])

    while output.inputs["Surface"].links:
        links.remove(output.inputs["Surface"].links[0])

    links.new(mix.outputs["Shader"], output.inputs["Surface"])

    return mix


def _build_dark_surface_bias(nodes, links, principled):
    if principled is None:
        val = nodes.new("ShaderNodeValue")
        val.outputs["Value"].default_value = 0.55
        return val.outputs["Value"]

    if "Base Color" not in principled.inputs:
        val = nodes.new("ShaderNodeValue")
        val.outputs["Value"].default_value = 0.55
        return val.outputs["Value"]

    color_src = _get_input_source(nodes, links, principled.inputs["Base Color"], "color")

    rgb_bw = nodes.new("ShaderNodeRGBToBW")
    links.new(color_src, rgb_bw.inputs["Color"])

    dark_map = nodes.new("ShaderNodeMapRange")
    dark_map.inputs["From Min"].default_value = 0.0
    dark_map.inputs["From Max"].default_value = 1.0
    dark_map.inputs["To Min"].default_value = 1.0
    dark_map.inputs["To Max"].default_value = 0.15
    dark_map.clamp = True
    links.new(rgb_bw.outputs["Val"], dark_map.inputs["Value"])

    return dark_map.outputs["Result"]


def _build_metallic_bias(nodes, links, principled):
    if principled is None or "Metallic" not in principled.inputs:
        val = nodes.new("ShaderNodeValue")
        val.outputs["Value"].default_value = 0.7
        return val.outputs["Value"]

    metallic_src = _get_input_source(nodes, links, principled.inputs["Metallic"], "value")

    metal_map = nodes.new("ShaderNodeMapRange")
    metal_map.inputs["From Min"].default_value = 0.0
    metal_map.inputs["From Max"].default_value = 1.0
    metal_map.inputs["To Min"].default_value = 0.7
    metal_map.inputs["To Max"].default_value = 1.0
    metal_map.clamp = True
    links.new(metallic_src, metal_map.inputs["Value"])

    return metal_map.outputs["Result"]


def _build_ao_bias(nodes, links):
    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.45

    invert = nodes.new("ShaderNodeMath")
    invert.operation = "SUBTRACT"
    invert.inputs[0].default_value = 1.0
    links.new(ao.outputs["AO"], invert.inputs[1])

    scale = nodes.new("ShaderNodeMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = 0.55
    links.new(invert.outputs["Value"], scale.inputs[0])

    return scale.outputs["Value"]


def _find_primary_principled(nodes):
    hits = [n for n in nodes if n.type == "BSDF_PRINCIPLED"]
    return hits[0] if hits else None


def _get_input_source(nodes, links, input_socket, socket_type: str):
    if input_socket.links:
        return input_socket.links[0].from_socket

    if socket_type == "color":
        rgb = nodes.new("ShaderNodeRGB")
        v = input_socket.default_value
        rgb.outputs["Color"].default_value = (v[0], v[1], v[2], v[3])
        return rgb.outputs["Color"]

    val = nodes.new("ShaderNodeValue")
    val.outputs["Value"].default_value = float(input_socket.default_value)

    return val.outputs["Value"]


def _ensure_material_output(nodes):
    output = nodes.get("Material Output")
    if output is None:
        output = nodes.new("ShaderNodeOutputMaterial")
    return output


def _find_surface_output(output):
    if output.inputs["Surface"].links:
        return output.inputs["Surface"].links[0].from_socket

    fallback = output.id_data.nodes.new("ShaderNodeBsdfPrincipled")
    return fallback.outputs["BSDF"]


def apply_rust_to_scene(mesh_objects, intensity: float):
    seen = set()

    for obj in mesh_objects:
        for slot in obj.material_slots:
            mat = slot.material

            if mat and mat.name not in seen:
                seen.add(mat.name)
                add_rust_layer(mat, intensity, seed=hash(mat.name) % 256)


# =============================================================================
# OUTPUT / METADATA
# =============================================================================

def render_beauty(out_path: str):
    ensure_dir(os.path.dirname(out_path))
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"      → saved: {out_path}")


def write_metadata(group_dir: str, metadata: dict):
    ensure_dir(group_dir)

    with open(os.path.join(group_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


# =============================================================================
# MAIN BATCH LOOP
# =============================================================================

def render_group(glb_path: str, hdri_path: str, object_name: str, hdri_name: str, view_idx: int, angle_deg: float):
    """
    For one object + one HDRI + one view:
    render intensity_0.0 through intensity_1.0 into the same folder.

    This folder grouping is intentional for MARBLE rust MLP training:
    intensity_0.0 is the clean anchor, and all higher intensities are paired targets.
    """

    group_dir = os.path.join(
        OUTPUT_ROOT,
        object_name,
        f"view_{view_idx}",
        hdri_name,
    )

    write_metadata(
        group_dir,
        {
            "object_name": object_name,
            "glb_path": glb_path,
            "hdri_name": hdri_name,
            "hdri_path": hdri_path,
            "view_idx": view_idx,
            "angle_deg": angle_deg,
            "rust_levels": RUST_LEVELS,
            "camera": {
                "view_angles_degrees": VIEW_ANGLES_DEGREES,
                "camera_distance_multiplier": CAMERA_DISTANCE_MULTIPLIER,
                "camera_height_multiplier": CAMERA_HEIGHT_MULTIPLIER,
                "camera_target_height_multiplier": CAMERA_TARGET_HEIGHT_MULTIPLIER,
                "camera_focal_length": CAMERA_FOCAL_LENGTH,
            },
            "render": {
                "resolution_x": RENDER_RES_X,
                "resolution_y": RENDER_RES_Y,
                "engine": RENDER_ENGINE,
                "cycles_samples": CYCLES_SAMPLES,
                "view_transform": "AgX",
                "exposure": -0.8,
            },
            "expected_files": [f"intensity_{x:.1f}.png" for x in RUST_LEVELS],
        },
    )

    for intensity in RUST_LEVELS:
        out_path = os.path.join(group_dir, f"intensity_{intensity:.1f}.png")

        if os.path.exists(out_path):
            print(f"      → skip exists: {out_path}")
            continue

        clear_scene()
        set_render_settings()
        load_hdri_environment(hdri_path)

        mesh_objects = import_glb(glb_path)

        if not mesh_objects:
            raise RuntimeError(f"No mesh objects found after GLB import: {glb_path}")

        ensure_material_slots(mesh_objects)
        normalize_object_upright(mesh_objects, glb_path, target_size=TARGET_OBJECT_SIZE)
        setup_extra_reflection_lights(mesh_objects)

        camera = setup_camera()
        set_camera_turntable_view(camera, mesh_objects, view_idx, angle_deg)

        if intensity > 0.0:
            apply_rust_to_scene(mesh_objects, intensity)

        print(
            f"  object={object_name} | view_{view_idx} angle={angle_deg}° | "
            f"hdri={hdri_name} | intensity={intensity:.1f}"
        )

        render_beauty(out_path)


def main():
    if not os.path.isdir(GLB_DIR):
        raise FileNotFoundError(f"GLB_DIR not found: {GLB_DIR}")

    for hdri_path in HDRI_PATHS:
        if not os.path.exists(hdri_path):
            raise FileNotFoundError(f"HDRI not found: {hdri_path}")

    ensure_dir(OUTPUT_ROOT)

    glb_paths = sorted(
        os.path.join(GLB_DIR, f)
        for f in os.listdir(GLB_DIR)
        if f.lower().endswith(".glb")
    )

    if not glb_paths:
        raise RuntimeError(f"No .glb files found in {GLB_DIR}")

    total_expected = len(glb_paths) * len(HDRI_PATHS) * len(VIEW_ANGLES_DEGREES) * len(RUST_LEVELS)

    print("\n" + "=" * 80)
    print("Rust dataset renderer for MARBLE MLP training")
    print(f"GLB_DIR      : {GLB_DIR}")
    print(f"HDRI_DIR     : {HDRI_DIR}")
    print(f"OUTPUT_ROOT  : {OUTPUT_ROOT}")
    print(f"GLBs         : {len(glb_paths)}")
    print(f"HDRIs        : {len(HDRI_PATHS)}")
    print(f"Views        : {VIEW_ANGLES_DEGREES}")
    print(f"Rust levels  : {RUST_LEVELS}")
    print(f"Expected PNG : {total_expected}")
    print("=" * 80 + "\n")

    for glb_path in glb_paths:
        object_name = safe_name(os.path.basename(glb_path))

        print("\n" + "-" * 80)
        print(f"OBJECT: {object_name}")
        print("-" * 80)

        for hdri_path in HDRI_PATHS:
            hdri_name = safe_name(os.path.basename(hdri_path))

            for view_idx, angle_deg in enumerate(VIEW_ANGLES_DEGREES):
                render_group(
                    glb_path=glb_path,
                    hdri_path=hdri_path,
                    object_name=object_name,
                    hdri_name=hdri_name,
                    view_idx=view_idx,
                    angle_deg=angle_deg,
                )

    print("\n" + "=" * 80)
    print("Done.")
    print(f"Dataset saved to: {OUTPUT_ROOT}")
    print(f"Expected PNG count: {total_expected}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n!! ERROR: {e}")
        traceback.print_exc()
