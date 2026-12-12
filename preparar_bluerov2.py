"""Adaptacion local para Gazebo Harmonic en Windows.
Usa el repositorio CentraleNantesROV/bluerov2 ya descargado.
No modifica los archivos originales del repositorio.
"""
from pathlib import Path
import subprocess
import shutil
import xml.etree.ElementTree as ET

work = Path('C:/Gazebo_ROV')
repo = Path('C:/BlueROV2/bluerov2_description')
source = work / 'bluerov2.urdf'
if not source.is_file():
    raise SystemExit(f'No se encontro {source}')

def adapt(text):
    return (text.replace('package://bluerov2_description/', repo.as_posix() + '/')
            .replace('ignition-gazebo-', 'gz-sim-')
            .replace('ignition::gazebo::', 'gz::sim::'))

urdf = work / 'bluerov2_windows.urdf'
urdf.write_text(adapt(source.read_text(encoding='utf-8-sig')), encoding='utf-8')
gz = shutil.which('gz')
if not gz:
    raise SystemExit('No se encontro gz. Ejecutar este script con pixi run python.')
result = subprocess.run([gz, 'sdf', '-p', str(urdf)], capture_output=True, text=True, encoding='utf-8', errors='replace')
if result.stderr:
    print(result.stderr, end='')
if result.returncode:
    raise SystemExit(f'Fallo la conversion SDF: {result.stdout}')
start, end = result.stdout.find('<sdf'), result.stdout.rfind('</sdf>')
if start < 0 or end < start:
    raise SystemExit('No se encontro XML SDF en la salida:\n' + result.stdout)
root = ET.fromstring(result.stdout[start:end+6])
model = root.find('model')
if model is None:
    raise SystemExit('El SDF no contiene un modelo.')
plugins = list(model.iter('plugin'))
thrusters = [p for p in plugins if '::Thruster' in p.get('name', '')]
if len(thrusters) != 6 or not any('OdometryPublisher' in p.get('name', '') for p in plugins):
    raise SystemExit(f'SDF incompleto: {len(thrusters)} propulsores, revisar plugins de odometria.')
world_root = ET.fromstring(adapt((repo / 'urdf' / 'demo_world.sdf').read_text(encoding='utf-8-sig')))
world_root.set('version', root.get('version', world_root.get('version')))
world = world_root.find('world')
if world is None:
    raise SystemExit('No se encontro el mundo ocean.')
pose = model.find('pose')
if pose is None:
    pose = ET.Element('pose')
    model.insert(0, pose)
pose.attrib.clear()
pose.text = '0 0 -0.4 0 0 0'
world.append(model)
ET.indent(world_root, space='  ')
output = work / 'oceano_bluerov2.sdf'
ET.ElementTree(world_root).write(output, encoding='utf-8', xml_declaration=True)
print('MUNDO GENERADO:', output)
print('Propulsores encontrados en SDF:', len(thrusters))
print('Plugin de odometria encontrado en SDF.')
print('Falta comprobar la carga y el movimiento en Gazebo.')
