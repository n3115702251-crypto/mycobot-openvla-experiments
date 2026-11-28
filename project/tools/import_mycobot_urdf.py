"""Run the bundled Isaac Sim 6.0 URDF importer with named USD materials."""
from pathlib import Path
import sys

project = Path(__file__).resolve().parents[1]
example = (project / "envs/isaac-sim-6.0.0/standalone_examples/api/isaacsim.asset.importer.urdf/urdf_import.py")
source = example.read_text(encoding="utf-8")
anchor = "\ndef main():"
patch = '''
from urdf_usd_converter._impl.material_cache import MaterialCache

_original_store_safe_names = MaterialCache.store_safe_names

def _store_safe_material_names(self, data):
    for material in data.material_data_list:
        if not material.name:
            material.name = "UnnamedMaterial"
    return _original_store_safe_names(self, data)

MaterialCache.store_safe_names = _store_safe_material_names

from inspect import getsource
from urdf_usd_converter._impl import conversion_collada

_traverse = getsource(conversion_collada._traverse_scene)
_reversed = "matrix = np.matmul(node_matrix, matrix)"
if _traverse.count(_reversed) != 1:
    raise RuntimeError("Unsupported COLLADA transform implementation")
_fixed = _traverse.replace(_reversed, "matrix = np.matmul(matrix, node_matrix)", 1)
exec(compile(_fixed, conversion_collada.__file__, "exec"), vars(conversion_collada))

'''
if source.count(anchor) != 1:
    raise RuntimeError("Unsupported version of the bundled Isaac Sim URDF importer")
sys.argv[0] = str(example)
exec(compile(source.replace(anchor, patch + anchor, 1), str(example), "exec"),
     {"__file__": str(example), "__name__": "__main__"})
