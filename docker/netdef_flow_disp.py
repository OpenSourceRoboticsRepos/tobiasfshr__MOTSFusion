"""Compute DispNet3 disparity and FlowNet3 forward/backward flow + occlusions for KITTI sequences.

Same networks, inputs and output files as external/netdef_models/compute_disp_flow.py, but each
network graph is built and its checkpoint restored once per sequence (the upstream helper rebuilds
the TF graph and reloads the weights for every image pair, three times per frame), and only the
outputs the tracker reads are written (disp.L, flow[0].fwd, occ[0].fwd).

Usage: python docker/netdef_flow_disp.py <data_dir>/images <out_dir> <seq> [<seq> ...]
"""
import glob
import os
import sys

import imageio.v2
import numpy as np
import scipy.misc
import tensorflow as tf
import netdef_slim as nd

scipy.misc.imread = imageio.v2.imread  # removed in scipy >= 1.2, used by netdef_slim.utils.io
from netdef_slim.tensorflow.tools.trainer.simpletrainer import SimpleTrainer  # noqa: E402
from netdef_slim.utils.io import read  # noqa: E402

from file_io.io_utils import writeFloat, writeFlow  # noqa: E402

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'netdef_models')


class Runner:
    """One netdef network, graph built once for a fixed image size."""

    def __init__(self, model_dir, height, width):
        self.graph = tf.Graph()
        with self.graph.as_default():
            if hasattr(nd, 'evo_manager'):  # set once a controller module was loaded
                nd.evo_manager.clear()
            controller = nd.load_module(os.path.join(model_dir, 'controller.py')).Controller()
            actions = controller.net_actions(net_dir=model_dir)
            nd.phase = 'test'
            last_evo, _ = nd.evo_manager.get_status()
            env = actions.net.get_env()
            self.out = env.make_eval_graph(width=width, height=height)
            self.session = tf.Session(config=tf.ConfigProto(gpu_options=tf.GPUOptions(allow_growth=True)))
            trainer = SimpleTrainer(session=self.session, train_dir=last_evo.path())
            self.session.run(tf.global_variables_initializer())
            ignore = tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES, scope='copy')[:1]
            # netdef_slim's last_state() also requires the ~400 MB .meta graph file, which is never read
            # (the graph is rebuilt from net.py): locate the snapshot from its .index file instead
            ckpt = sorted(glob.glob(os.path.join(last_evo.path(), 'checkpoints', '*.index')))[-1][:-len('.index')]
            trainer.load_checkpoint(ckpt, ignore_vars=ignore)
            self.img0, self.img1 = tf.get_collection('placeholders')[:2]

    def __call__(self, a, b):
        return self.session.run(self.out.get_list(), feed_dict={self.img0: a, self.img1: b})

    def close(self):
        self.session.close()


def load(path):
    return read(path).transpose(2, 0, 1)[np.newaxis].astype(np.float32)


def main():
    images, out_root, seqs = sys.argv[1], sys.argv[2], sys.argv[3:]
    for seq in seqs:
        seq_dir = os.path.join(images, seq)
        save = os.path.join(out_root, seq) + '/'
        os.makedirs(save, exist_ok=True)
        files = sorted(os.listdir(os.path.join(seq_dir, 'image_2')))
        left = [os.path.join(seq_dir, 'image_2', f) for f in files]
        right = [os.path.join(seq_dir, 'image_3', f) for f in files]
        _, _, h, w = load(left[0]).shape
        # frames whose outputs already exist are skipped, so the script can be resumed
        todo = [i for i, f in enumerate(files) if not os.path.exists(save + f + '.disp.L.float3')]
        if todo and not os.path.isdir(os.path.join(seq_dir, 'image_3')):
            print('[netdef]', seq, 'no image_3: disparity skipped', flush=True)
            todo = []
        if todo:
            disp_net = Runner(os.path.join(MODELS, 'DispNet3', 'CSS-ft-kitti'), h, w)
            for i in todo:
                data = disp_net(load(left[i]), load(right[i]))
                writeFloat(save + files[i] + '.disp.L.float3', data['disp.L'][0, 0, :, :])
            disp_net.close()
        todo = [i for i, f in enumerate(files[:-1]) if not os.path.exists(save + f + '.occ[0].fwd.float3')]
        if todo:
            flow_net = Runner(os.path.join(MODELS, 'FlowNet3', 'CSS-ft-kitti'), h, w)
            for i in todo:
                # the tracker only reads flow[0].fwd and occ[0].fwd (file_io/import_utils.py); the upstream
                # helper also writes the backward pass and the mb/soft outputs (~20 MB per frame, unused)
                out = flow_net(load(left[i]), load(left[i + 1]))
                writeFlow(save + files[i] + '.flow[0].fwd.flo', out['flow[0].fwd'][0].transpose(1, 2, 0))
                writeFloat(save + files[i] + '.occ[0].fwd.float3', out['occ[0].fwd'][0].transpose(1, 2, 0))
            flow_net.close()
        print('[netdef]', seq, len(files), 'frames: disparity + forward flow/occlusion written', flush=True)


if __name__ == '__main__':
    main()
