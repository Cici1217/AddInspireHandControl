"""Generate textured tabletop GLBs for the browser integration check (Y up)."""

from pathlib import Path
import sys


def generate(out):
    import numpy as np
    from PIL import Image
    import trimesh

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, size, offset in [
        ("table", [0.8, 0.05, 0.6], [0.75, 0.7, 0]),
        ("object", [0.06, 0.06, 0.06], [0.7, 0.85, 0]),
    ]:
        mesh = trimesh.creation.box(extents=size)
        pixels = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]], dtype=np.uint8)
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.zeros((len(mesh.vertices), 2)),
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=Image.fromarray(pixels), roughnessFactor=1, metallicFactor=0
            ),
        )
        scene = trimesh.Scene()
        matrix = np.eye(4)
        matrix[:3, 3] = offset
        scene.add_geometry(mesh, node_name=name, transform=matrix)
        (out / (name + ".glb")).write_bytes(scene.export(file_type="glb"))


if __name__ == "__main__":
    generate(sys.argv[1])
