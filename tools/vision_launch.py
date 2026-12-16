#!/usr/bin/env python3
"""Prepare online once; install the signed, self-contained app over a local link offline."""
import argparse
import base64
from contextlib import contextmanager
import datetime as dt
import json
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / 'build' / 'visionOS' / 'RobotLab.app'
DERIVED = Path(tempfile.gettempdir()) / 'RobotLab-visionOS-build'


def run(args, **kwargs):
    result = subprocess.run([str(a) for a in args], cwd=ROOT, **kwargs)
    if result.returncode:
        detail = result.stderr.decode(errors='replace').strip() if isinstance(result.stderr, bytes) else result.stderr
        raise RuntimeError(detail or f'{args[0]} failed (exit {result.returncode}). See the output above.')
    return result


def devices():
    with tempfile.TemporaryDirectory(prefix='robotlab-devices-') as folder:
        path = Path(folder) / 'devices.json'
        run(['xcrun', 'devicectl', '--timeout', '15', 'list', 'devices', '--json-output', path], stdout=subprocess.DEVNULL)
        result = json.loads(path.read_text()).get('result', {}).get('devices', [])
    found = []
    for device in result:
        properties = device.get('properties', {})
        hardware = properties.get('hardware') or device.get('hardwareProperties', {})
        if hardware.get('platform') != 'visionOS' or hardware.get('reality') == 'simulated':
            continue
        connection = properties.get('connection') or device.get('connectionProperties', {})
        found.append({'id': hardware.get('udid', device['identifier']),
                      'name': properties.get('state', {}).get('name') or device.get('deviceProperties', {}).get('name', 'Vision Pro'),
                      'state': connection.get('state', connection.get('tunnelState', 'unknown'))})
    return found


def profile(app):
    path = app / 'embedded.mobileprovision'
    if not path.exists():
        raise RuntimeError('This build has no device provisioning profile. Prepare a signed build in Xcode.')
    result = run(['security', 'cms', '-D', '-i', path], capture_output=True)
    return plistlib.loads(result.stdout)


def verify(app, device=None):
    if not app.is_dir():
        raise RuntimeError('The signed app is missing. Run “Préparer Vision Pro.command” in the project while online.')
    run(['codesign', '--verify', '--deep', '--strict', app], capture_output=True)
    p = profile(app)
    expiry = p['ExpirationDate'].replace(tzinfo=dt.timezone.utc)
    if expiry <= dt.datetime.now(dt.timezone.utc):
        raise RuntimeError('The Apple signature has expired. Prepare a newly signed build while online.')
    if device and device not in p.get('ProvisionedDevices', []):
        raise RuntimeError('This Vision Pro is not included in the provisioning profile. Select it in Xcode and prepare a signed build while online.')
    print('Apple signature valid until', expiry.astimezone().strftime('%Y-%m-%d %H:%M %Z'), flush=True)
    return p


@contextmanager
def installable_copy(source):
    # Synced Documents folders attach FinderInfo asynchronously. Verify precisely what we install.
    with tempfile.TemporaryDirectory(prefix='robotlab-install-') as folder:
        app = Path(folder) / 'RobotLab.app'
        run(['ditto', '--norsrc', '--noextattr', source, app])
        yield app


def reachable(device):
    return device['state'] not in ('unavailable', 'offline', 'disconnected', 'unknown')


def single_headset(candidates):
    if len(candidates) > 1:
        raise RuntimeError('Several headsets are available. Choose one with --device UDID.')
    return candidates[0] if candidates else None


def prepare(device_id):
    print('Preparing the signed build. Xcode may need internet access.', flush=True)
    available = devices()
    candidates = [d for d in available if (device_id is None or d['id'] == device_id) and reachable(d)]
    selected = single_headset(candidates)
    if selected:
        device_id = selected['id']
    destination = 'id=' + selected['id'] if selected else 'generic/platform=visionOS'
    run(['xcodebuild', '-quiet', '-project', 'RobotLab.xcodeproj', '-scheme', 'RobotLabVision',
         '-configuration', 'Release', '-destination', destination, '-derivedDataPath', DERIVED,
         '-allowProvisioningUpdates', '-allowProvisioningDeviceRegistration', 'build'])
    built = DERIVED / 'Build' / 'Products' / 'Release-xros' / 'RobotLab.app'
    verify(built, device_id)
    APP.parent.mkdir(parents=True, exist_ok=True)
    staging = APP.with_name('RobotLab-prepared.app')
    if staging.exists():
        shutil.rmtree(staging)
    run(['ditto', built, staging])
    with installable_copy(staging) as copy:
        verify(copy, device_id)
    if APP.exists():
        shutil.rmtree(APP)
    staging.rename(APP)
    print('Signed app ready. Double-click “Lancer Vision Pro.command” to install over local Wi-Fi.', flush=True)


def launch(device_id, app, provisioning):
    print('Looking for your Vision Pro on local Wi-Fi. Keep it unlocked.', flush=True)
    deadline = time.monotonic() + 45
    while True:
        connected = [d for d in devices() if reachable(d)]
        candidates = [d for d in connected if d['id'] == device_id] if device_id else connected
        eligible = [d for d in candidates if d['id'] in provisioning.get('ProvisionedDevices', [])]
        if candidates and not eligible:
            raise RuntimeError('The connected Vision Pro is not included in this signed app.')
        selected = single_headset(eligible)
        if selected:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('Vision Pro is unreachable. Connect the Mac and headset to the same Wi-Fi network,\n'
                               'then unlock the headset. Check pairing in Device Hub if needed.')
        time.sleep(2)
    device_id = selected['id']
    with (app / 'Info.plist').open('rb') as f:
        bundle = plistlib.load(f)['CFBundleIdentifier']
    print('Installing on', selected['name'], '…', flush=True)
    run(['xcrun', 'devicectl', '--timeout', '120', 'device', 'install', 'app', '--device', device_id, app])
    args = ['xcrun', 'devicectl', '--timeout', '20', 'device', 'process', 'launch', '--device', device_id, bundle]
    for attempt in range(2):
        if subprocess.run(args, cwd=ROOT).returncode == 0:
            print('\nRobot Lab Hands is open. Choose a hand, select “Start SO-101” and open your hand.', flush=True)
            return
        if attempt == 0:
            print('Installed. Keep the headset unlocked. Retrying launch…', flush=True)
            time.sleep(2)
    raise RuntimeError('Robot Lab Hands is installed. Open it from Home View on your Vision Pro.')


def export_launcher(app, destination):
    destination = Path(destination).expanduser()
    if destination.exists():
        raise RuntimeError(f'{destination} already exists. Choose a new output file.')
    with tempfile.TemporaryDirectory(prefix='robotlab-export-') as folder:
        archive = Path(folder) / 'payload.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            z.write(__file__, 'tools/vision_launch.py')
            for path in sorted(app.rglob('*')):
                if path.is_file():
                    z.write(path, 'build/visionOS/RobotLab.app/' + path.relative_to(app).as_posix())
        with destination.open('xb') as script, archive.open('rb') as binary:
            script.write(b"""#!/bin/zsh
set -e
if [[ $# -gt 1 || ($# -eq 1 && "$1" != "--check") ]]; then
    print -u2 'Double-click to install and launch, or pass --check to verify only.'
    exit 2
fi
run_dir=$(/usr/bin/mktemp -d "${TMPDIR:-/tmp}/robotlab-offline.XXXXXXXX")
trap '/bin/rm -rf -- "$run_dir"' EXIT
/usr/bin/base64 -D > "$run_dir/payload.zip" <<'ROBOT_LAB_SIGNED_PAYLOAD'
""")
            base64.encode(binary, script)
            script.write(b"""ROBOT_LAB_SIGNED_PAYLOAD
/usr/bin/ditto -x -k --norsrc --noextattr "$run_dir/payload.zip" "$run_dir"
result=0
/usr/bin/python3 "$run_dir/tools/vision_launch.py" "$@" || result=$?
if [[ -t 0 && $# -eq 0 ]]; then read -r "?Press Return to close."; fi
exit "$result"
""")
    destination.chmod(0o755)
    print(f'Offline launcher ready: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare', action='store_true', help='Build and provision while online, without installing.')
    action.add_argument('--check', action='store_true', help='Verify the saved signed app without installing.')
    action.add_argument('--export-launcher', metavar='FILE.command', help='Create a standalone offline installer for the signed app.')
    parser.add_argument('--device', help='Vision Pro UDID to provision/install.')
    args = parser.parse_args()
    try:
        if args.prepare:
            prepare(args.device)
        else:
            if not APP.is_dir():
                raise RuntimeError('The signed app is missing. Run “Préparer Vision Pro.command” in the project while online.')
            with installable_copy(APP) as app:
                provisioning = verify(app, args.device)
                if args.export_launcher:
                    export_launcher(app, args.export_launcher)
                elif not args.check:
                    launch(args.device, app, provisioning)
    except (RuntimeError, OSError, ValueError) as error:
        print('\n' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
