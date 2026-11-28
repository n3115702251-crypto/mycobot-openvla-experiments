from pathlib import Path
from xml.etree import ElementTree as ET

root = Path(__file__).resolve().parents[1]
robot = root / "materials/source/mycobot_ros2/mycobot_description/urdf/mycobot_280_pi"
repair = root / "assets/mycobot/dae-repair"
repair.mkdir(parents=True, exist_ok=True)
meshes = ("joint1_pi.dae", "joint5.dae")
face_tags = {"triangles", "polygons", "polylist", "trifans", "tristrips"}

def local(tag):
    return tag.rsplit("}", 1)[-1]

for name in meshes:
    document = ET.parse(robot / name)
    scene = document.getroot()
    namespace = scene.tag.split("}")[0][1:]
    ET.register_namespace("", namespace)
    ns = {"c": namespace}
    geometry_library = scene.find("c:library_geometries", ns)
    empty = {
        geo.get("id")
        for geo in geometry_library
        if not any(local(node.tag) in face_tags and int(node.get("count", "0"))
                   for node in geo.iter())
    }
    material_ids = {m.get("id") for m in scene.findall("c:library_materials/c:material", ns)}
    for parent in list(scene.iter()):
        for child in list(parent):
            if local(child.tag) == "geometry" and child.get("id") in empty:
                parent.remove(child)
            elif local(child.tag) == "instance_geometry" and child.get("url", "")[1:] in empty:
                parent.remove(child)
            elif local(child.tag) == "instance_material" and child.get("target", "")[1:] not in material_ids:
                if len(material_ids) != 1:
                    raise ValueError(f"Ambiguous material binding in {name}")
                child.set("target", "#" + next(iter(material_ids)))
    document.write(repair / name, encoding="utf-8", xml_declaration=True)
    print("DAE_REPAIRED", name, "geometries", len(geometry_library), "empty omitted", len(empty), flush=True)

urdf_name = "mycobot_280_pi_adaptive_gripper.urdf"
urdf = ET.parse(robot / urdf_name)
prefix = "package://mycobot_description/urdf/mycobot_280_pi/"
for mesh in urdf.getroot().findall(".//mesh"):
    filename = mesh.get("filename", "")
    if filename.removeprefix(prefix) in meshes:
        mesh.set("filename", str(repair / filename.removeprefix(prefix)))
urdf.write(repair / urdf_name, encoding="utf-8", xml_declaration=True)
