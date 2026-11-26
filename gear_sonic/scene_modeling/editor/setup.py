# ruff: noqa: E501
# Embedded upstream JavaScript and USD template lines are preserved verbatim.
"""Install the pinned author GUI with a small, reproducible console adapter."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

from ..projects import RIALTO_COMMIT, RIALTO_REL


def setup(root):
    root = Path(root).resolve()
    repo = root / RIALTO_REL
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "https://github.com/real-to-sim-to-real/RialToGUI.git", str(repo)], check=True
        )
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", RIALTO_COMMIT], check=True)
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual != RIALTO_COMMIT:
        raise ValueError("RialToGUI 版本不匹配，请检查工具目录")

    def original(name):
        return subprocess.check_output(["git", "-C", str(repo), "show", f"HEAD:{name}"], text=True)

    init = original("src/SceneInit.js")
    init = "import {installConsoleBridge} from './ConsoleBridge';\n" + init
    init = init.replace(
        "    this.setUpScene()", "    // Scene comes from the local project, not the upstream demo table/Franka."
    )
    init = init.replace("\tthis.render();", "\tthis.render();\n    installConsoleBridge(this);", 1)
    init = init.replace(
        "\tuploadFolder.add(this.uploadInfo, 'uid')",
        "\t// Objaverse downloads are optional in upstream; local projects import measured scans.",
    )
    init = init.replace(
        "\tuploadFolder.add( this, 'uploadObjaverseSeparate').name(\"Upload UID from Objaverse\");", ""
    )
    init = init.replace(
        "'mass': 0,", "'mass': 0, 'collision_method': 'convexDecomposition', 'sdf_resolution': 256,"
    )
    # Match the paper's 0.41 kg default for imported and GUI-created meshes.
    init = init.replace("mesh.userData.mass = 0.411;", "mesh.userData.mass = 0.41;")
    init = init.replace('joint_info["friction"] = 0.2', 'joint_info["friction"] = 0.1')
    init = init.replace('joint_info["friction"] = "0.2"', 'joint_info["friction"] = "0.1"')
    anchor = "\tconst positionFolder = selectionFolder.addFolder( 'Positions' );"
    options = """    selectionFolder.add(this.display_info, 'collision_method', ['sdf','convexDecomposition']).name('Collision method').listen().onChange(v=>{if(this.selected_mesh[0])this.selected_mesh[0].userData.collision_method=v;});
    selectionFolder.add(this.display_info, 'sdf_resolution',256,2048,1).name('SDF resolution').listen().onChange(v=>{if(this.selected_mesh[0])this.selected_mesh[0].userData.sdf_resolution=v;});
"""
    init = init.replace(anchor, options + anchor)
    anchor = "\t\tthis.display_info['position_x'] = utils.truncate"
    init = init.replace(
        anchor,
        "\t\tthis.display_info.collision_method=this.selected_mesh[0].userData.collision_method||'convexDecomposition';\n\t\tthis.display_info.sdf_resolution=this.selected_mesh[0].userData.sdf_resolution||256;\n"
        + anchor,
    )
    # The paper uses SDF (resolution 256) for thin structures, Appendix VIII-A.
    # Upstream's released exporter only emits convexDecomposition. Add this
    # paper option using the documented PhysX USD schema, retaining its exporter.
    export = original("src/USDZExporter.js")
    export = export.replace(
        "function buildXform( object, geometry, material ) {",
        """function buildXform( object, geometry, material ) {
    const collisionMethod=object.userData.collision_method==='sdf'?'sdf':'convexDecomposition';
    const sdfResolution=Math.max(256,Math.min(2048,Math.round(Number(object.userData.sdf_resolution)||256)));
""",
    )
    export = export.replace(
        'uniform token physics:approximation = "convexDecomposition"',
        'uniform token physics:approximation = "${collisionMethod}"',
    )
    export = export.replace(
        "prepend references = @./geometries/Geometry_${ geometry.id }.usd@</Geometry>",
        """prepend references = @./geometries/Geometry_${ geometry.id }.usd@</Geometry>
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "${collisionMethod==='sdf'?'PhysxSDFMeshCollisionAPI':'PhysxConvexDecompositionCollisionAPI'}"]""",
    )
    export = export.replace(
        "\t\t${collider_body}",
        """        uniform int physxSDFMeshCollision:sdfResolution = ${sdfResolution}
        uniform int physxConvexDecompositionCollision:hullVertexLimit = 64
        uniform int physxConvexDecompositionCollision:maxConvexHulls = 32
\t\t${collider_body}""",
    )
    # Collision APIs belong on the actual Mesh prim, not its untyped reference
    # parent. Preserve the author USD hierarchy and put the paper options there.
    begin = export.index("\tlet geometry_info = ''")
    end = export.index("\tlet apiSchemas = ''", begin)
    export = (
        export[:begin]
        + r"""    let geometry_info = `over "Geometry" (
        prepend references = @./geometries/Geometry_${ geometry.id }.usd@</Geometry>
    ) {
        over "Object_Geometry" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "${collisionMethod==='sdf'?'PhysxSDFMeshCollisionAPI':'PhysxConvexDecompositionCollisionAPI'}"]
        ) {
            uniform token physics:approximation = "${collisionMethod}"
            uniform int physxSDFMeshCollision:sdfResolution = ${sdfResolution}
            uniform int physxConvexDecompositionCollision:hullVertexLimit = 64
            uniform int physxConvexDecompositionCollision:maxConvexHulls = 32
            ${collider_body}
        }
    }`;
"""
        + export[end:]
    )
    # A rigid root retains Mass/RigidBody APIs; its child Mesh owns collision.
    export = "\n".join(
        "\t\tcollider_title = ``;" if line.lstrip().startswith('collider_title = `"PhysicsCollisionAPI"') else line
        for line in export.split("\n")
    )
    # Restored projects retain logical Xform paths while object ids are remapped.
    targets = {"src/SceneInit.js": init, "src/USDZExporter.js": export}
    adapter = Path(__file__).parent
    for name in ("ConsoleBridge.js", "ConsoleBridge.css"):
        targets["src/" + name] = (adapter / name).read_text()
    marker = repo.parent / "rialto_adapter.json"
    previous = json.loads(marker.read_text()).get("files", {}) if marker.exists() else {}
    hashes = {}
    for name, content in targets.items():
        dest = repo / name
        if dest.exists():
            digest = hashlib.sha256(dest.read_bytes()).hexdigest()
            if name in previous and previous[name] != digest:
                raise ValueError(f"保留已有的本地改动：{dest}")
            if (
                name not in previous
                and name in ("src/SceneInit.js", "src/USDZExporter.js")
                and dest.read_text() != original(name)
            ):
                raise ValueError(f"保留已有的本地改动：{dest}")
        dest.write_text(content)
        hashes[name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    marker.write_text(json.dumps({"upstream_commit": RIALTO_COMMIT, "files": hashes}, indent=2) + "\n")
    if not (repo / "node_modules/react-scripts").exists():
        subprocess.run(["npm", "ci", "--legacy-peer-deps", "--no-audit", "--no-fund"], cwd=repo, check=True)
    subprocess.run(
        ["npm", "run", "build"],
        cwd=repo,
        check=True,
        env={
            **os.environ,
            "PUBLIC_URL": "/rialto",
            "GENERATE_SOURCEMAP": "false",
            "DISABLE_ESLINT_PLUGIN": "true",
            "CI": "false",
        },
    )
    print("RialTo 作者编辑器已接入：/rialto/；项目保存在 outputs/scene_modeling/projects。", flush=True)


if __name__ == "__main__":
    setup(Path(__file__).resolve().parents[3])
