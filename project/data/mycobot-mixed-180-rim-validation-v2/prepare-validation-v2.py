
import json
import os
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from PIL import Image
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
import tensorflow_datasets as tfds

project = Path.cwd()
sys.path.insert(0, str(project/'tools'))
from mycobot_dataset import check_episode

source = project/'data/mycobot-mixed-180-rim-20261114'
revision = project/'data/mycobot-mixed-180-rim-validation-v2'
replacements = {1640000,1640001,1640002,1650000,1650001,1650002,1660001}
manifest = json.loads((source/'rlds/dataset-manifest.json').read_text())
old_tfds = Path(manifest['tfds_dir'])
fresh_by_seed = {}
for f in (revision/'validation-recapture/episodes').glob('validation-*/episode.json'):
    m = json.loads(f.read_text())
    if not m['success']:
        continue
    assert m['seed'] in replacements and m['seed'] not in fresh_by_seed
    fresh_by_seed[m['seed']] = f
assert fresh_by_seed.keys() == replacements, sorted(replacements-fresh_by_seed.keys())

episode_dir = revision/'episodes'
episode_dir.mkdir(exist_ok=True)
val = []
counts = Counter()
replaced = []
for old in sorted((source/'episodes').glob('*/episode.json')):
    row = json.loads(old.read_text())
    path = fresh_by_seed.get(row['seed'], old)
    m = json.loads(path.read_text()) if path != old else row
    assert m['success'] and m['camera'] == manifest['camera']
    assert m['action_convention'] == manifest['action_convention']
    assert (m['split'],m['shape'],m['seed']) == (row['split'],row['shape'],row['seed'])
    link = episode_dir/path.parent.name
    if not link.exists():
        link.symlink_to(path.parent.resolve(),target_is_directory=True)
    assert link.resolve() == path.parent.resolve()
    counts[m['split']] += 1
    if m['split'] == 'validation':
        assert m['sampling'] == row['sampling']
        assert m['appearance'] == row['appearance']
        for key in ('start_m','goal_m'):
            assert np.linalg.norm(np.subtract(m[key][:2],row[key][:2])) <= .0005, (m['seed'], key)
        if path != old:
            for step in m['steps']:
                img = path.parent/step['image']
                assert img.stat().st_size < 500000
                with Image.open(img) as picture:
                    picture.load()
                    assert picture.size == (1280,960) and picture.mode == 'RGB'
                    view = np.asarray(picture.resize((80,60)),dtype=np.float32)
                    assert view.std()>3 and 8<view.mean()<248
            replaced.append({'seed':m['seed'],'shape':m['shape'],'old':str(old),'new':str(link/'episode.json'),
                             'new_frames':len(m['steps']),'render_contract':m.get('render_contract')})
        val.append((link/'episode.json',check_episode(link/'episode.json')))
assert dict(counts) == manifest['counts']
assert Counter(m['shape'] for _,m in val) == {k:3 for k in ('cube','box','cylinder','cylinder-side','sphere')}
assert len(list(episode_dir.glob('*/episode.json'))) == sum(counts.values())

builder = tfds.builder_from_directory(old_tfds)
features = builder.info.features
target = revision/'rlds'/'mycobot_pick_place'/'1.0.0'
target.mkdir(parents=True,exist_ok=True)
for path in old_tfds.iterdir():
    if path.name == 'features.json' or path.name.startswith(('mycobot_pick_place-train.','mycobot_pick_place-test.')):
        out = target/path.name
        if not out.exists():
            os.link(path,out)
        assert out.samefile(path)
tmp = target/'validation.tfrecord.partial'
num_bytes = 0
with tf.io.TFRecordWriter(str(tmp)) as writer:
    for f, m in val:
        steps = []
        for i,s in enumerate(m['steps']):
            last = s['terminal']
            steps.append({'observation': {'image':str(f.parent/s['image']),
                'joint_position':np.asarray(s['joints'],dtype=np.float32),
                'tcp_pose':np.asarray(s['tcp'],dtype=np.float32),'timestamp':s['timestamp']},
                'action':np.asarray(s['action'],dtype=np.float32),'language_instruction':m['instruction'],
                'is_first':i==0,'is_last':last,'is_terminal':last,'reward':float(last),'discount':float(not last)})
        item = dict(episode_id=f.parent.name,episode_metadata=json.dumps({k:v for k,v in m.items() if k!='steps'}),steps=steps)
        encoded = features.serialize_example(item)
        writer.write(encoded)
        num_bytes += len(encoded)
tmp.replace(target/'mycobot_pick_place-validation.tfrecord-00000-of-00001')
info=json.loads((old_tfds/'dataset_info.json').read_text())
for split in info['splits']:
    if split['name']=='validation':
        split['numBytes']=str(num_bytes)
        split['shardLengths']=[str(len(val))]
(target/'dataset_info.json').write_text(json.dumps(info,indent=2)+'\n')
reader=tfds.builder_from_directory(target)
assert {s:reader.info.splits[s].num_examples for s in counts}==dict(counts)
options=tf.data.Options()
options.threading.private_threadpool_size=3
validation=reader.as_dataset(split='validation',shuffle_files=False,decoders={'steps':tfds.decode.SkipDecoding()})
seeds={json.loads(row['episode_metadata'].numpy())['seed'] for row in validation.with_options(options)}
assert seeds=={m['seed'] for _,m in val}
for row in replaced:
    print('REPLACED',row['seed'],row['shape'],row['new_frames'])
manifest['tfds_dir']=str(target)
ready=revision/'rlds/dataset-manifest.json'
ready.write_text(json.dumps(manifest,indent=2)+'\n')
(revision/'validation-replacements.json').write_text(json.dumps(replaced,indent=2)+'\n')
print('VALIDATION_V2_READY',dict(counts),ready,flush=True)
