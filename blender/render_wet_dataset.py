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

# Important:
# Write to a fixed/new folder so old bad-orientation outputs are not skipped.
OUTPUT_ROOT = "/home/pmhala/wet_dataset_marble_fixed"

HDRI_PATHS = [
    "/home/pmhala/rust_render_inputs/hdri/ferndale_studio_01_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/ferndale_studio_08_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/qwantani_dusk_2_puresky_4k.exr",
    "/home/pmhala/rust_render_inputs/hdri/qwantani_noon_puresky_4k.exr",
]

WETNESS_LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

RENDER_RES_X = 1024
RENDER_RES_Y = 1024

RENDER_ENGINE = "CYCLES"
CYCLES_SAMPLES = 128

CAMERA_FOCAL_LENGTH = 55

# ============================================================
# OBJECT UPRIGHT NORMALIZATION
# ============================================================

DEFAULT_OBJECT_ROTATION_DEGREES = (0, 0, 0)

# Keep empty by default.
# Add object-specific corrections only after manual verification.
OBJECT_ROTATION_CORRECTIONS = {
}

TARGET_OBJECT_SIZE = 2.0

# ============================================================
# TURNTABLE CAMERA SETTINGS — MATCHED TO RUST SCRIPT
# ============================================================

VIEW_ANGLES_DEGREES = [45, 135, 225, 315]

CAMERA_DISTANCE_MULTIPLIER = 2.8
CAMERA_HEIGHT_MULTIPLIER = 0.35
CAMERA_TARGET_HEIGHT_MULTIPLIER = 0.05

# ============================================================
# WETNESS SETTINGS
# ============================================================

MAX_WET_MIX = 0.35

MIN_WET_ROUGHNESS = 0.0
MAX_WET_ROUGHNESS = 0.05

NOISE_SCALE = 5.0
NOISE_DETAIL = 2.0
NOISE_ROUGHNESS = 0.50

# ============================================================
# BASIC UTILITIES
# ============================================================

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


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def get_glb_filename(glb_path):
    return os.path.basename(glb_path)


def get_rotation_correction_for_glb(glb_path):
    filename = get_glb_filename(glb_path)
    return OBJECT_ROTATION_CORRECTIONS.get(filename, DEFAULT_OBJECT_ROTATION_DEGREES)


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
# OBJECT NORMALIZATION — FIXED TO MATCH RUST SCRIPT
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
    Rust-matched normalization.

    This intentionally avoids the previous Object_Root parenting approach.
    The rust renderer directly transformed each mesh object and produced
    correct upright orientation, so this wet renderer now does the same.

    Steps:
    1. Apply optional per-object rotation correction directly to mesh objects.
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
# CAMERA / LIGHTS — CAMERA MATCHED TO RUST SCRIPT
# ============================================================

def look_at(obj, target):
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def setup_camera():
    camera_data = bpy.data.cameras.new("WetCamera")
    camera = bpy.data.objects.new("WetCamera", camera_data)
    bpy.context.collection.objects.link(camera)

    camera_data.type = "PERSP"
    camera_data.lens = CAMERA_FOCAL_LENGTH
    camera_data.sensor_width = 32
    camera_data.clip_start = 0.01
    camera_data.clip_end = 1000.0

    bpy.context.scene.camera = camera
    return camera


def set_camera_turntable_view(camera, mesh_objects, view_idx, angle_degrees):
    """
    Rust-matched turntable camera.

    Uses XY extent for radius and Z extent for height/target,
    matching render_rust_dataset_for_marble.py.
    """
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


def store_original_principled_values(mat):
    originals = []

    for node in find_principled_nodes(mat):
        record = {"node": node, "values": {}}

        if "Roughness" in node.inputs:
            sock = node.inputs["Roughness"]

            if hasattr(sock, "default_value") and not sock.is_linked:
                try:
                    record["values"]["Roughness"] = sock.default_value
                except Exception:
                    pass

        originals.append(record)

    return originals


def restore_original_principled_values(originals):
    for record in originals:
        node = record["node"]

        for name, value in record["values"].items():
            if name in node.inputs and not node.inputs[name].is_linked:
                try:
                    node.inputs[name].default_value = value
                except Exception:
                    pass


# ============================================================
# ROUGHNESS TEXTURE MULTIPLIER
# ============================================================

ROUGHNESS_MULT_TAG = "PHYS_EDIT_ROUGH_MULT"


def insert_roughness_multiplier(mat):
    if mat is None or not mat.use_nodes:
        return

    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links

    for principled in find_principled_nodes(mat):
        rough_input = principled.inputs.get("Roughness")

        if rough_input is None or not rough_input.is_linked:
            continue

        tag = f"{ROUGHNESS_MULT_TAG}_{principled.name}"

        if nodes.get(tag):
            continue

        src_link = rough_input.links[0]
        src_socket = src_link.from_socket
        links.remove(src_link)

        mult = nodes.new("ShaderNodeMath")
        mult.operation = "MULTIPLY"
        mult.name = tag
        mult.label = "Wet Roughness Scale"
        mult.location = (
            principled.location.x - 220,
            principled.location.y - 280,
        )
        mult.inputs[1].default_value = 1.0

        links.new(src_socket, mult.inputs[0])
        links.new(mult.outputs[0], rough_input)


def update_roughness_multipliers(mat, intensity):
    if mat is None or not mat.use_nodes:
        return

    nodes = mat.node_tree.nodes

    for principled in find_principled_nodes(mat):
        tag = f"{ROUGHNESS_MULT_TAG}_{principled.name}"
        mult = nodes.get(tag)

        if mult is None:
            continue

        scale = max(0.08, 1.0 - 0.92 * intensity)
        mult.inputs[1].default_value = scale


# ============================================================
# WET OVERLAY NODE GRAPH
# ============================================================

def create_wet_overlay_nodes(mat):
    if mat is None:
        return None

    if not mat.use_nodes:
        mat.use_nodes = True

    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links

    output = find_material_output(mat)

    if output is None:
        output = nodes.new(type="ShaderNodeOutputMaterial")
        output.location = (500, 0)

    surface_input = output.inputs.get("Surface")

    if surface_input is None:
        return None

    existing = nodes.get("PHYS_EDIT_WET_MIX")

    if existing is not None:
        return {
            "mix": existing,
            "math": nodes.get("PHYS_EDIT_WET_INTENSITY"),
            "wet_shader": nodes.get("PHYS_EDIT_WET_SHADER"),
            "color_ramp": nodes.get("PHYS_EDIT_WET_RAMP"),
        }

    if surface_input.is_linked:
        original_link = surface_input.links[0]
        original_from_socket = original_link.from_socket
        links.remove(original_link)
    else:
        base = nodes.new(type="ShaderNodeBsdfPrincipled")
        base.name = "PHYS_EDIT_FALLBACK_ORIGINAL"
        base.location = (-450, 150)
        original_from_socket = base.outputs["BSDF"]

    mix = nodes.new(type="ShaderNodeMixShader")
    mix.name = "PHYS_EDIT_WET_MIX"
    mix.label = "Wetness Overlay Mix"
    mix.location = (300, 100)

    wet_shader = nodes.new(type="ShaderNodeBsdfGlossy")
    wet_shader.name = "PHYS_EDIT_WET_SHADER"
    wet_shader.label = "Water Sheen Glossy"
    wet_shader.location = (-50, -150)
    wet_shader.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    wet_shader.inputs["Roughness"].default_value = MAX_WET_ROUGHNESS

    noise = nodes.new(type="ShaderNodeTexNoise")
    noise.name = "PHYS_EDIT_WET_NOISE"
    noise.label = "Wet Patch Noise"
    noise.location = (-900, -220)
    noise.inputs["Scale"].default_value = NOISE_SCALE
    noise.inputs["Detail"].default_value = NOISE_DETAIL
    noise.inputs["Roughness"].default_value = NOISE_ROUGHNESS

    ramp = nodes.new(type="ShaderNodeValToRGB")
    ramp.name = "PHYS_EDIT_WET_RAMP"
    ramp.label = "Wet Patch Contrast"
    ramp.location = (-650, -220)
    ramp.color_ramp.elements[0].position = 0.40
    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    ramp.color_ramp.elements[1].position = 0.90
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)

    math_mult = nodes.new(type="ShaderNodeMath")
    math_mult.name = "PHYS_EDIT_WET_INTENSITY"
    math_mult.label = "Wetness Intensity Multiplier"
    math_mult.operation = "MULTIPLY"
    math_mult.location = (-380, -220)
    math_mult.inputs[1].default_value = 0.0

    links.new(original_from_socket, mix.inputs[1])
    links.new(wet_shader.outputs[0], mix.inputs[2])
    links.new(mix.outputs["Shader"], surface_input)

    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], math_mult.inputs[0])
    links.new(math_mult.outputs["Value"], mix.inputs["Fac"])

    return {
        "mix": mix,
        "math": math_mult,
        "wet_shader": wet_shader,
        "color_ramp": ramp,
    }


# ============================================================
# APPLY WETNESS
# ============================================================

def apply_wetness_to_material(mat, intensity, original_records):
    if mat is None:
        return

    intensity = max(0.0, min(1.0, intensity))

    restore_original_principled_values(original_records)
    overlay = create_wet_overlay_nodes(mat)

    if overlay and overlay["math"]:
        overlay["math"].inputs[1].default_value = MAX_WET_MIX * intensity

    if overlay and overlay["wet_shader"]:
        wet_roughness = (
            MAX_WET_ROUGHNESS * (1.0 - intensity)
            + MIN_WET_ROUGHNESS * intensity
        )
        overlay["wet_shader"].inputs["Roughness"].default_value = wet_roughness

    if overlay and overlay.get("color_ramp"):
        ramp = overlay["color_ramp"]
        ramp.color_ramp.elements[0].position = max(0.0, 0.40 - 0.40 * intensity)
        ramp.color_ramp.elements[1].position = max(0.10, 0.90 - 0.80 * intensity)

    update_roughness_multipliers(mat, intensity)

    for node in find_principled_nodes(mat):
        if "Roughness" in node.inputs and not node.inputs["Roughness"].is_linked:
            old = node.inputs["Roughness"].default_value
            node.inputs["Roughness"].default_value = max(
                0.02,
                old * (1.0 - 0.88 * intensity),
            )


def prepare_all_materials_for_wetness(mesh_objects):
    material_records = {}
    seen = set()

    for obj in mesh_objects:
        for slot in obj.material_slots:
            mat = slot.material

            if mat is None or mat.name in seen:
                continue

            seen.add(mat.name)

            if not mat.use_nodes:
                mat.use_nodes = True

            material_records[mat] = store_original_principled_values(mat)
            create_wet_overlay_nodes(mat)
            insert_roughness_multiplier(mat)

    return material_records


def apply_wetness_to_scene(mesh_objects, intensity, material_records):
    for obj in mesh_objects:
        for slot in obj.material_slots:
            mat = slot.material

            if mat is None:
                continue

            records = material_records.get(mat, [])
            apply_wetness_to_material(mat, intensity, records)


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

    material_records = prepare_all_materials_for_wetness(mesh_objects)

    for intensity in WETNESS_LEVELS:
        apply_wetness_to_scene(mesh_objects, intensity, material_records)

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
                    "wetness_levels": WETNESS_LEVELS,
                    "expected_files": [
                        f"intensity_{x:.1f}.png" for x in WETNESS_LEVELS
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
                    "wetness": {
                        "max_wet_mix": MAX_WET_MIX,
                        "min_wet_roughness": MIN_WET_ROUGHNESS,
                        "max_wet_roughness": MAX_WET_ROUGHNESS,
                        "noise_scale": NOISE_SCALE,
                        "noise_detail": NOISE_DETAIL,
                        "noise_roughness": NOISE_ROUGHNESS,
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
                f"hdri={hdri_name} | wetness={intensity:.1f}"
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
        * len(WETNESS_LEVELS)
    )

    print("\n" + "=" * 90)
    print("Wet dataset renderer for MARBLE MLP training — FIXED ORIENTATION")
    print(f"GLB_DIR      : {GLB_DIR}")
    print(f"HDRI_DIR     : {HDRI_DIR}")
    print(f"OUTPUT_ROOT  : {OUTPUT_ROOT}")
    print(f"GLBs         : {len(glb_paths)}")
    print(f"HDRIs        : {len(HDRI_PATHS)}")
    print(f"Views        : {VIEW_ANGLES_DEGREES}")
    print(f"Wet levels   : {WETNESS_LEVELS}")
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
    print("Wet rendering complete.")
    print(f"Dataset saved to: {OUTPUT_ROOT}")
    print(f"Expected PNG count: {total_expected}")
    print("=" * 90)


if __name__ == "__main__":
    main()

