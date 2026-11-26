"""Build and deploy the decoupled runtime beside 01 using its SSH configuration.

This installs files/dependencies only. It never starts robot control.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]


def runtime_files(root=ROOT):
    """Explicit runtime allowlist: no datasets, credentials, venvs or SONIC files."""
    files = {}
    code_dirs = [
        'gear_sonic/data/robot_model', 'gear_sonic/utils/hand_control',
        'gear_sonic/devices/inspire', 'gear_sonic/devices/dex3',
        'decoupled_wbc/control',
    ]
    for directory in code_dirs:
        for path in (root / directory).rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.yaml', '.json') and '__pycache__' not in path.parts:
                files['decoupled/' + str(path.relative_to(root))] = path
    for directory in ['gear_sonic/data/robot_model/model_data/g1',
                      'gear_sonic/devices/inspire/assets']:
        for path in (root / directory).rglob('*'):
            if (path.is_file() and '__pycache__' not in path.parts
                    and (path.suffix.lower() in ('.xml', '.urdf', '.stl', '.yaml', '.png')
                         or path.name.startswith(('LICENSE', 'NOTICE')))):
                files['decoupled/' + str(path.relative_to(root))] = path
    # Materialize mesh symlinks at their URDF paths, so the archive is standalone.
    # Do not copy unrelated USD / Isaac assets from the shared robot directory.
    for urdf in [root/'gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.urdf',
                 root/'gear_sonic/devices/inspire/assets/g1_29dof_rh56dfx.urdf']:
        for mesh in ET.parse(urdf).findall('.//mesh'):
            path = urdf.parent / mesh.attrib['filename']
            files['decoupled/' + str(path.relative_to(root))] = path
    for name in ['gear_sonic/__init__.py', 'decoupled_wbc/__init__.py',
                 'decoupled_wbc/version.py',
                 'gear_sonic/scripts/run_decoupled_wbc.py',
                 'LICENSE', 'legal/NOTICE-inspire-hands.md',
                 'decoupled_wbc/sim2mujoco/resources/robots/g1/g1_gear_wbc.yaml']:
        files['decoupled/' + name] = root / name
    for path in (root / 'decoupled_wbc/sim2mujoco/resources/robots/g1/policy').iterdir():
        if path.is_file(): files['decoupled/' + str(path.relative_to(root))] = path
    sdk = root / 'external_dependencies/unitree_sdk2_python'
    for path in (sdk / 'unitree_sdk2py').rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.so'):
            files['decoupled/' + str(path.relative_to(sdk))] = path
    files['decoupled/UNITREE_SDK_LICENSE'] = sdk / 'LICENSE'
    for name in ('setup.sh', 'requirements.txt'):
        files['decoupled/' + name] = root / 'gear_sonic_deploy/decoupled' / name
    files['run_decoupled_body.sh'] = root / 'gear_sonic_deploy/run_decoupled_body.sh'
    return files


def build_bundle(output, root=ROOT):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = runtime_files(root)
    manifest = {'format': 'decoupled-wbc-runtime-v1', 'files': {}}
    temporary = output.with_suffix(output.suffix + '.tmp')
    try:
        with tarfile.open(temporary, 'w:gz') as archive:
            for name, path in sorted(files.items()):
                data = path.read_bytes()
                if data.startswith(b'version https://git-lfs.github.com/spec/v1'):
                    raise ValueError(f'Missing Git LFS asset: {path}')
                manifest['files'][name] = hashlib.sha256(data).hexdigest()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                info.mode = 0o755 if name.endswith('.sh') else 0o644
                archive.addfile(info, io.BytesIO(data))
            data = json.dumps(manifest, indent=2).encode()
            info = tarfile.TarInfo('decoupled/runtime-manifest.json');info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Bundle ready: {output} ({output.stat().st_size} bytes)', flush=True)
    return manifest


def deploy_bundle(archive, *, host, user, port, body_root):
    # Reuse 01's exact SSH options and quoting, including BatchMode and keepalives.
    from gear_sonic.utils.console.catalog import ssh
    connection = ssh({'g1.ssh_host': host, 'g1.ssh_user': user, 'g1.ssh_port': port})
    if not body_root.startswith('/'):
        raise ValueError('G1 body directory must be an absolute path')
    root = shlex.quote(body_root)
    extract = f'mkdir -p {root} && flock -n {root}/.decoupled_body.lock tar -xzf - -C {root}'
    print(f'Installing under {user}@{host}:{body_root}/decoupled', flush=True)
    with Path(archive).open('rb') as stream:
        subprocess.run(connection + [extract], stdin=stream, check=True)
    setup = shlex.join(['bash', body_root.rstrip('/') + '/run_decoupled_body.sh', '--setup'])
    subprocess.run(connection + [setup], check=True)
    print('DECOUPLED_DEPLOY_OK: files installed; no robot control started', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/decoupled_wbc_deploy/runtime.tar.gz')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--host')
    parser.add_argument('--user', default='unitree')
    parser.add_argument('--port', type=int, default=22)
    parser.add_argument('--body-root', default='/home/unitree/inspire_hand_bridge/sonic')
    args = parser.parse_args()
    if not args.build_only and not args.host: parser.error('--host is required to deploy')
    build_bundle(args.output)
    if not args.build_only:
        deploy_bundle(args.output, host=args.host, user=args.user, port=args.port, body_root=args.body_root)


if __name__ == '__main__':
    main()
