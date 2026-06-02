import bpy
import os
import math
import json
import re
import traceback
from pathlib import Path
from mathutils import Vector

# ============================================================
# SERVER PATH CONFIGURATION
# ============================================================

GLB_DIR = "/home/pmhala/rust_render_inputs/glbs"
HDRI_DIR = "/home/pmhala/rust_render_inputs/hdri"
OUTPUT_ROOT = "/home/pmhala/scratch_dataset_marble"

HDRI_PATHS = [
    "/home/pmhala/rust_render_inputs/hdri/ferndale_studio_01_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/ferndale_studio_08_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/qwantani_dusk_2_puresky_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/qwantani_noon_puresky_4k.exr",
]

SCRATCH_LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

RENDER_RES_X = 1024
RENDER_RES_Y = 1024

RENDER_ENGINE = "CYCLES"
CYCLES_SAMPLES = 128

CAMERA_FOCAL_LENGTH = 55

# ============================================================
# OBJECT UPRIGHT NORMALIZATION — MATCHED TO RUST/WET FIXED
# ============================================================

DEFAULT_OBJECT_ROTATION_DEGREES = (0, 0, 0)

# Keep empty by default.
# Add object-specific corrections only after manual visual verification.
OBJECT_ROTATION_CORRECTIONS = {
}

TARGET_OBJECT_SIZE = 2.0

# ============================================================
# TURNTABLE CAMERA SETTINGS — MATCHED TO RUST/WET FIXED
# ============================================================

VIEW_ANGLES_DEGREES = [45, 135, 225, 315]

CAMERA_DISTANCE_MULTIPLIER = 2.8
CAMERA_HEIGHT_MULTIPLIER = 0.35
CAMERA_TARGET_HEIGHT_MULTIPLIER = 0.05

# ============================================================
# SCRATCH SETTINGS
# ============================================================

MAX_SCRATCH_MIX = 0.55

SCRATCH_COLOR = (0.95, 0.93, 0.90, 1.0)
SCRATCH_ROUGHNESS = 0.08

SCRATCH_NOISE_SCALE_X = 28.0
SCRATCH_NOISE_SCALE_Y = 2.5
SCRATCH_NOISE_SCALE_Z = 18.0
SCRATCH_NOISE_DETAIL = 8.0
SCRATCH_NOISE_ROUGHNESS = 0.65

SCRATCH_VORONOI_SCALE = 12.0

SCRATCH_RAMP_LEFT = 0.62
SCRATCH_RAMP_RIGHT = 0.72

SCRATCH_BUMP_STRENGTH = 0.6
SCRATCH_BUMP_DISTANCE = 0.004

# ============================================================
# BASIC UTILITIES
# ============================================================

def safe_name(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", stem)
    return stem.strip("_")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def get_glb_filename(glb_path):
    return os.path.basename(glb_path)


def get_rotation_correction_for_glb(glb_path):
    filename = get_glb_filename(glb_path)
    return OBJECT_ROTATION_CORRECTIONS.get(filename, DEFAULT_OBJECT_ROTATION_DEGREES)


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

    if RENDER_ENGINE == "CYCLES":
        scene.cycles.samples = CYCLES_SAMPLES
        scene.cycles.use_denoising = True
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 4
        scene.cycles.transparent_max_bounces = 8
        scene.cycles.device = "GPU"

        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = "CUDA"
            prefs.get_devices()
            for device in prefs.devices:
                device.use = True
        except Exception as e:
            print(f"[WARN] Could not explicitly enable Blender GPU rendering: {e}")

    scene.render.resolution_x = RENDER_RES_X
    scene.render.resolution_y = RENDER_RES_Y
    scene.render.film_transparent = False

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.8
    scene.view_settings.gamma = 1.0

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.compression = 15


def load_hdri_environment(hdri_path):
    if not os.path.exists(hdri_path):
        raise FileNotFoundError(f"HDRI not found: {hdri_path}")

    world = bpy.context.scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world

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

    print(f"Loaded HDRI: {os.path.basename(hdri_path)}")


def import_glb(glb_path):
    if not os.path.exists(glb_path):
        raise FileNotFoundError(f"GLB not found: {glb_path}")

    bpy.ops.import_scene.gltf(filepath=glb_path)

    mesh_objects = [
        obj for obj in bpy.context.scene.objects
        if obj.type == "MESH"
    ]

    if not mesh_objects:
        raise RuntimeError(f"No mesh objects found after importing GLB: {glb_path}")

    return mesh_objects


# ============================================================
# OBJECT NORMALIZATION — FIXED TO MATCH RUST/WET
# ============================================================

def compute_bounds(mesh_objects):
    corners = []

    for obj in mesh_objects:
        for corner in obj.bound_box:
            corners.append(obj.matrix_world @ Vector(corner))

    if not corners:
        raise RuntimeError("No bounding-box corners found.")

    min_corner = Vector((
        min(v.x for v in corners),
        min(v.y for v in corners),
        min(v.z for v in corners),
    ))

    max_corner = Vector((
        max(v.x for v in corners),
        max(v.y for v in corners),
        max(v.z for v in corners),
    ))

    return min_corner, max_corner


def normalize_object_upright(mesh_objects, glb_path, target_size=2.0):
    """
    Rust/wet-fixed normalization.

    Avoids Object_Root parenting.
    Applies correction, centering, scaling, and grounding directly
    to mesh objects, matching the orientation pattern that worked
    for rust and fixed wetness.
    """
    glb_name = os.path.basename(glb_path)
    rot_deg = OBJECT_ROTATION_CORRECTIONS.get(glb_name, DEFAULT_OBJECT_ROTATION_DEGREES)
    rot_rad = tuple(math.radians(d) for d in rot_deg)

    for obj in mesh_objects:
        obj.rotation_euler[0] += rot_rad[0]
        obj.rotation_euler[1] += rot_rad[1]
        obj.rotation_euler[2] += rot_rad[2]

    bpy.context.view_layer.update()

    min_corner, max_corner = compute_bounds(mesh_objects)
    center = (min_corner + max_corner) * 0.5
    extent = max_corner - min_corner
    largest_dim = max(extent.x, extent.y, extent.z)
    scale_factor = target_size / max(largest_dim, 1e-6)

    for obj in mesh_objects:
        obj.location -= center
        obj.location *= scale_factor
        obj.scale *= scale_factor

    bpy.context.view_layer.update()

    min_corner, _ = compute_bounds(mesh_objects)

    for obj in mesh_objects:
        obj.location.z -= min_corner.z

    bpy.context.view_layer.update()

    print("\nObject upright normalization complete.")
    print(f"GLB: {get_glb_filename(glb_path)}")
    print(f"Applied upright correction: {rot_deg}")
    print(f"Scale factor: {scale_factor:.4f}")

    min_corner, max_corner = compute_bounds(mesh_objects)
    print(f"Final bounds min: {min_corner}")
    print(f"Final bounds max: {max_corner}")


# ============================================================
# CAMERA / LIGHTS — MATCHED TO RUST/WET FIXED
# ============================================================

def look_at(obj, target):
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_camera():
    camera_data = bpy.data.cameras.new("ScratchCamera")
    camera = bpy.data.objects.new("ScratchCamera", camera_data)
    bpy.context.collection.objects.link(camera)

    camera_data.type = "PERSP"
    camera_data.lens = CAMERA_FOCAL_LENGTH
    camera_data.sensor_width = 32
    camera_data.clip_start = 0.01
    camera_data.clip_end = 1000.0

    bpy.context.scene.camera = camera
    return camera


def set_camera_turntable_view(camera, mesh_objects, view_idx, angle_degrees):
    min_corner, max_corner = compute_bounds(mesh_objects)

    center = (min_corner + max_corner) * 0.5
    extent = max_corner - min_corner

    radius = max(extent.x, extent.y) * CAMERA_DISTANCE_MULTIPLIER
    camera_height = center.z + extent.z * CAMERA_HEIGHT_MULTIPLIER

    target = Vector((
        center.x,
        center.y,
        center.z + extent.z * CAMERA_TARGET_HEIGHT_MULTIPLIER,
    ))

    angle_rad = math.radians(angle_degrees)

    camera.location = Vector((
        center.x + radius * math.cos(angle_rad),
        center.y + radius * math.sin(angle_rad),
        camera_height,
    ))

    look_at(camera, target)

    print(f"\nTurntable view {view_idx}")
    print(f"Angle: {angle_degrees}")
    print(f"Camera location: {camera.location}")
    print(f"Target: {target}")


def setup_extra_reflection_lights(mesh_objects):
    min_corner, max_corner = compute_bounds(mesh_objects)
    center = (min_corner + max_corner) * 0.5
    extent = max_corner - min_corner
    size = max(max(extent.x, extent.y, extent.z), 1.0)

    key_data = bpy.data.lights.new("KeyLight", type="AREA")
    key_data.energy = 850
    key_data.shape = "RECTANGLE"
    key_data.size = size * 1.2

    key = bpy.data.objects.new("KeyLight", key_data)
    bpy.context.collection.objects.link(key)
    key.location = center + Vector((size * 2.0, -size * 1.5, size * 1.7))
    look_at(key, center)

    fill_data = bpy.data.lights.new("FillLight", type="AREA")
    fill_data.energy = 180
    fill_data.shape = "RECTANGLE"
    fill_data.size = size * 1.5

    fill = bpy.data.objects.new("FillLight", fill_data)
    bpy.context.collection.objects.link(fill)
    fill.location = center + Vector((-size * 1.5, -size * 1.1, size * 0.7))
    look_at(fill, center)

    rim_data = bpy.data.lights.new("RimLight", type="AREA")
    rim_data.energy = 260
    rim_data.shape = "RECTANGLE"
    rim_data.size = size

    rim = bpy.data.objects.new("RimLight", rim_data)
    bpy.context.collection.objects.link(rim)
    rim.location = center + Vector((0.0, size * 1.8, size * 1.5))
    look_at(rim, center)


# ============================================================
# MATERIAL HELPERS
# ============================================================

def find_material_output(mat):
    if not mat or not mat.use_nodes:
        return None

    for node in mat.node_tree.nodes:
        if node.bl_idname == "ShaderNodeOutputMaterial":
            return node

    return None


def find_principled_nodes(mat):
    if not mat or not mat.use_nodes:
        return []

    return [
        n for n in mat.node_tree.nodes
        if n.bl_idname == "ShaderNodeBsdfPrincipled"
    ]


# ============================================================
# SCRATCH OVERLAY NODE GRAPH
# ============================================================

def create_scratch_overlay_nodes(mat):
    """
    Insert scratch mark overlay nodes into one material.
    The original shader is preserved and mixed with a bright scratch shader.
    """
    if mat is None:
        return None

    if not mat.use_nodes:
        mat.use_nodes = True

    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links

    existing = nodes.get("PHYS_EDIT_SCRATCH_MIX")
    if existing is not None:
        return {
            "mix": existing,
            "intensity": nodes.get("PHYS_EDIT_SCRATCH_INTENSITY"),
            "color_ramp": nodes.get("PHYS_EDIT_SCRATCH_RAMP"),
            "bump": nodes.get("PHYS_EDIT_SCRATCH_BUMP"),
            "voronoi": nodes.get("PHYS_EDIT_SCRATCH_VORONOI"),
        }

    output = find_material_output(mat)
    if output is None:
        output = nodes.new(type="ShaderNodeOutputMaterial")
        output.location = (600, 0)

    surface_input = output.inputs.get("Surface")
    if surface_input is None:
        return None

    if surface_input.is_linked:
        original_link = surface_input.links[0]
        original_from_socket = original_link.from_socket
        links.remove(original_link)
    else:
        base = nodes.new(type="ShaderNodeBsdfPrincipled")
        base.name = "PHYS_EDIT_FALLBACK_ORIGINAL"
        base.location = (-600, 150)
        original_from_socket = base.outputs["BSDF"]

    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    tex_coord.name = "PHYS_EDIT_SCRATCH_COORD"
    tex_coord.location = (-1300, -100)

    mapping = nodes.new(type="ShaderNodeMapping")
    mapping.name = "PHYS_EDIT_SCRATCH_MAPPING"
    mapping.label = "Scratch Direction Stretch"
    mapping.location = (-1100, -100)
    mapping.inputs["Scale"].default_value = (
        SCRATCH_NOISE_SCALE_X,
        SCRATCH_NOISE_SCALE_Y,
        SCRATCH_NOISE_SCALE_Z,
    )

    # Use Object coordinates for robustness across GLBs.
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    noise = nodes.new(type="ShaderNodeTexNoise")
    noise.name = "PHYS_EDIT_SCRATCH_NOISE"
    noise.label = "Scratch Streak Noise"
    noise.location = (-880, -100)
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = SCRATCH_NOISE_DETAIL
    noise.inputs["Roughness"].default_value = SCRATCH_NOISE_ROUGHNESS

    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    ramp = nodes.new(type="ShaderNodeValToRGB")
    ramp.name = "PHYS_EDIT_SCRATCH_RAMP"
    ramp.label = "Scratch Threshold Ramp"
    ramp.location = (-660, -100)
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = SCRATCH_RAMP_LEFT
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = SCRATCH_RAMP_RIGHT
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])

    voronoi = nodes.new(type="ShaderNodeTexVoronoi")
    voronoi.name = "PHYS_EDIT_SCRATCH_VORONOI"
    voronoi.label = "Scratch Cell Break"
    voronoi.location = (-880, -380)
    voronoi.inputs["Scale"].default_value = SCRATCH_VORONOI_SCALE

    links.new(mapping.outputs["Vector"], voronoi.inputs["Vector"])

    combine_mult = nodes.new(type="ShaderNodeMath")
    combine_mult.name = "PHYS_EDIT_SCRATCH_COMBINE"
    combine_mult.label = "Streak × Cell"
    combine_mult.operation = "MULTIPLY"
    combine_mult.location = (-430, -220)

    links.new(ramp.outputs["Color"], combine_mult.inputs[0])
    links.new(voronoi.outputs["Distance"], combine_mult.inputs[1])

    intensity_mult = nodes.new(type="ShaderNodeMath")
    intensity_mult.name = "PHYS_EDIT_SCRATCH_INTENSITY"
    intensity_mult.label = "Scratch Intensity Multiplier"
    intensity_mult.operation = "MULTIPLY"
    intensity_mult.location = (-200, -220)
    intensity_mult.inputs[1].default_value = 0.0

    links.new(combine_mult.outputs["Value"], intensity_mult.inputs[0])

    bump = nodes.new(type="ShaderNodeBump")
    bump.name = "PHYS_EDIT_SCRATCH_BUMP"
    bump.label = "Scratch Edge Bump"
    bump.location = (-200, -430)
    bump.inputs["Strength"].default_value = 0.0
    bump.inputs["Distance"].default_value = SCRATCH_BUMP_DISTANCE

    links.new(intensity_mult.outputs["Value"], bump.inputs["Height"])

    scratch_shader = nodes.new(type="ShaderNodeBsdfPrincipled")
    scratch_shader.name = "PHYS_EDIT_SCRATCH_SHADER"
    scratch_shader.label = "Scratch Mark Shader"
    scratch_shader.location = (50, -150)

    if "Base Color" in scratch_shader.inputs:
        scratch_shader.inputs["Base Color"].default_value = SCRATCH_COLOR

    if "Roughness" in scratch_shader.inputs:
        scratch_shader.inputs["Roughness"].default_value = SCRATCH_ROUGHNESS

    if "Specular IOR Level" in scratch_shader.inputs:
        scratch_shader.inputs["Specular IOR Level"].default_value = 0.1

    if "Normal" in scratch_shader.inputs:
        links.new(bump.outputs["Normal"], scratch_shader.inputs["Normal"])

    mix = nodes.new(type="ShaderNodeMixShader")
    mix.name = "PHYS_EDIT_SCRATCH_MIX"
    mix.label = "Scratch Overlay Mix"
    mix.location = (350, 100)

    links.new(original_from_socket, mix.inputs[1])
    links.new(scratch_shader.outputs["BSDF"], mix.inputs[2])
    links.new(intensity_mult.outputs["Value"], mix.inputs["Fac"])
    links.new(mix.outputs["Shader"], surface_input)

    return {
        "mix": mix,
        "intensity": intensity_mult,
        "color_ramp": ramp,
        "bump": bump,
        "voronoi": voronoi,
    }


# ============================================================
# APPLY SCRATCHES
# ============================================================

def apply_scratches_to_material(mat, intensity):
    if mat is None:
        return

    intensity = max(0.0, min(1.0, intensity))
    nodes = mat.node_tree.nodes

    intensity_node = nodes.get("PHYS_EDIT_SCRATCH_INTENSITY")
    if intensity_node:
        intensity_node.inputs[1].default_value = MAX_SCRATCH_MIX * intensity

    ramp = nodes.get("PHYS_EDIT_SCRATCH_RAMP")
    if ramp:
        left_pos = max(0.20, SCRATCH_RAMP_LEFT - 0.42 * intensity)
        right_pos = max(0.30, SCRATCH_RAMP_RIGHT - 0.42 * intensity)

        # Keep right > left to avoid invalid ramp ordering.
        if right_pos <= left_pos:
            right_pos = min(1.0, left_pos + 0.08)

        ramp.color_ramp.elements[0].position = left_pos
        ramp.color_ramp.elements[1].position = right_pos

    bump = nodes.get("PHYS_EDIT_SCRATCH_BUMP")
    if bump:
        bump.inputs["Strength"].default_value = SCRATCH_BUMP_STRENGTH * intensity

    voronoi = nodes.get("PHYS_EDIT_SCRATCH_VORONOI")
    if voronoi:
        scale = SCRATCH_VORONOI_SCALE + 4.0 * intensity
        voronoi.inputs["Scale"].default_value = scale


def prepare_all_materials_for_scratches(mesh_objects):
    seen = set()

    for obj in mesh_objects:
        for slot in obj.material_slots:
            mat = slot.material

            if mat is None or mat.name in seen:
                continue

            seen.add(mat.name)

            if not mat.use_nodes:
                mat.use_nodes = True

            create_scratch_overlay_nodes(mat)

    print(f"Scratch nodes prepared for {len(seen)} material(s).")


def apply_scratches_to_scene(mesh_objects, intensity):
    seen = set()

    for obj in mesh_objects:
        for slot in obj.material_slots:
            mat = slot.material

            if mat is None or mat.name in seen:
                continue

            seen.add(mat.name)
            apply_scratches_to_material(mat, intensity)


# ============================================================
# OUTPUT / METADATA
# ============================================================

def write_metadata(group_dir, metadata):
    ensure_dir(group_dir)

    with open(os.path.join(group_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


def render_one_view(out_path):
    ensure_dir(os.path.dirname(out_path))
    bpy.context.scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    print(f"      saved: {out_path}")


# ============================================================
# MAIN BATCH LOOP
# ============================================================

def render_object_hdri(glb_path, hdri_path):
    object_name = safe_name(os.path.basename(glb_path))
    hdri_name = safe_name(os.path.basename(hdri_path))

    print("\n" + "=" * 90)
    print(f"OBJECT: {object_name}")
    print(f"HDRI  : {hdri_name}")
    print("=" * 90)

    clear_scene()
    set_render_settings()
    load_hdri_environment(hdri_path)

    mesh_objects = import_glb(glb_path)
    normalize_object_upright(mesh_objects, glb_path, target_size=TARGET_OBJECT_SIZE)

    setup_extra_reflection_lights(mesh_objects)
    camera = setup_camera()

    prepare_all_materials_for_scratches(mesh_objects)

    for intensity in SCRATCH_LEVELS:
        apply_scratches_to_scene(mesh_objects, intensity)

        for view_idx, angle in enumerate(VIEW_ANGLES_DEGREES):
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
                    "angle_deg": angle,
                    "scratch_levels": SCRATCH_LEVELS,
                    "expected_files": [
                        f"intensity_{x:.1f}.png" for x in SCRATCH_LEVELS
                    ],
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
                    "scratch": {
                        "max_scratch_mix": MAX_SCRATCH_MIX,
                        "scratch_color": SCRATCH_COLOR,
                        "scratch_roughness": SCRATCH_ROUGHNESS,
                        "scratch_noise_scale_xyz": [
                            SCRATCH_NOISE_SCALE_X,
                            SCRATCH_NOISE_SCALE_Y,
                            SCRATCH_NOISE_SCALE_Z,
                        ],
                        "scratch_noise_detail": SCRATCH_NOISE_DETAIL,
                        "scratch_noise_roughness": SCRATCH_NOISE_ROUGHNESS,
                        "scratch_voronoi_scale": SCRATCH_VORONOI_SCALE,
                        "scratch_ramp_left": SCRATCH_RAMP_LEFT,
                        "scratch_ramp_right": SCRATCH_RAMP_RIGHT,
                        "scratch_bump_strength": SCRATCH_BUMP_STRENGTH,
                        "scratch_bump_distance": SCRATCH_BUMP_DISTANCE,
                    },
                },
            )

            out_path = os.path.join(group_dir, f"intensity_{intensity:.1f}.png")

            if os.path.exists(out_path):
                print(f"      skip exists: {out_path}")
                continue

            set_camera_turntable_view(camera, mesh_objects, view_idx, angle)

            print(
                f"Rendering object={object_name} | view_{view_idx} | "
                f"hdri={hdri_name} | scratch={intensity:.1f}"
            )

            render_one_view(out_path)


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
        raise RuntimeError(f"No GLB files found in {GLB_DIR}")

    total_expected = (
        len(glb_paths)
        * len(HDRI_PATHS)
        * len(VIEW_ANGLES_DEGREES)
        * len(SCRATCH_LEVELS)
    )

    print("\n" + "=" * 90)
    print("Scratch dataset renderer for MARBLE MLP training")
    print(f"GLB_DIR      : {GLB_DIR}")
    print(f"HDRI_DIR     : {HDRI_DIR}")
    print(f"OUTPUT_ROOT  : {OUTPUT_ROOT}")
    print(f"GLBs         : {len(glb_paths)}")
    print(f"HDRIs        : {len(HDRI_PATHS)}")
    print(f"Views        : {VIEW_ANGLES_DEGREES}")
    print(f"Scratch levels: {SCRATCH_LEVELS}")
    print(f"Expected PNG : {total_expected}")
    print("=" * 90)

    for glb_path in glb_paths:
        for hdri_path in HDRI_PATHS:
            try:
                render_object_hdri(glb_path, hdri_path)
            except Exception as e:
                print(f"\n!! ERROR while rendering {glb_path} with {hdri_path}: {e}")
                traceback.print_exc()

    print("\n" + "=" * 90)
    print("Scratch rendering complete.")
    print(f"Dataset saved to: {OUTPUT_ROOT}")
    print(f"Expected PNG count: {total_expected}")
    print("=" * 90)


if __name__ == "__main__":
    main()
