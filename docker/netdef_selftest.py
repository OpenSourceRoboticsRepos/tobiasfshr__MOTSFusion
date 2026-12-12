"""Data-free check: build FlowNet3 and DispNet3 (CSS-ft-kitti) graphs with lmbspecialops ops on the GPU.

Runs both networks with random weights on a synthetic 384x1248 pair when the snapshots are not
mounted, so it checks the compiled custom ops and the graph definitions, not the accuracy.
"""
import os
import shutil
import tempfile

import numpy as np
import tensorflow as tf
import netdef_slim as nd

MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external', 'netdef_models')


def run(net, h=384, w=1248):
    # copy the network definition so that netdef_slim can create its training/ folder
    model_dir = os.path.join(tempfile.mkdtemp(), net)
    os.makedirs(model_dir)
    for f in ('config.py', 'controller.py', 'net.py'):
        shutil.copy(os.path.join(MODELS, net, 'CSS-ft-kitti', f), model_dir)
    graph = tf.Graph()
    with graph.as_default():
        if hasattr(nd, 'evo_manager'):  # set once a controller module was loaded
            nd.evo_manager.clear()
        controller = nd.load_module(os.path.join(model_dir, 'controller.py')).Controller()
        actions = controller.net_actions(net_dir=model_dir)
        nd.phase = 'test'
        out = actions.net.get_env().make_eval_graph(width=w, height=h)
        with tf.Session() as sess:
            sess.run(tf.global_variables_initializer())
            img0, img1 = tf.get_collection('placeholders')[:2]
            rng = np.random.default_rng(0)
            pair = [rng.random((1, 3, h, w), dtype=np.float32) for _ in range(2)]
            res = sess.run(out.get_list(), feed_dict={img0: pair[0], img1: pair[1]})
    return {k: v.shape for k, v in res.items()}


def main():
    ok = tf.test.is_gpu_available(cuda_only=True)
    print('[selftest] GPU available:', ok)
    shapes = {net: run(net) for net in ('DispNet3', 'FlowNet3')}
    for net, s in shapes.items():
        print('[selftest]', net, s)
    good = ok and 'disp.L' in shapes['DispNet3'] and 'flow[0].fwd' in shapes['FlowNet3']
    print('[demo] RESULT:', 'PASS' if good else 'FAIL')


if __name__ == '__main__':
    main()
