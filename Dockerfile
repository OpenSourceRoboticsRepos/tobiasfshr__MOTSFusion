# MOTSFusion (Luiten, Fischer, Leibe: "Track to Reconstruct and Reconstruct to Track", RA-L/ICRA 2020)
#
# Python/TensorFlow 1 image: netdef_models FlowNet3/DispNet3 (optical flow, occlusion, disparity),
# BB2SegNet (refinement_net) and the MOTSFusion tracker + MOTS evaluation.
# The paper used TF 1.13 / CUDA 9, which has no kernels for Ampere GPUs; this image uses NVIDIA's
# maintained TF 1.15.5 build (CUDA 12.1) and compiles lmbspecialops (eccv18) for sm_86.
# ORB-SLAM2 camera poses are computed by a second image, docker/Dockerfile.orbslam2.
#
# Build:
#   docker build -t osrr/tobiasfshr__motsfusion:demo .
#   docker build -t osrr/tobiasfshr__motsfusion:orbslam2 -f docker/Dockerfile.orbslam2 .
# Data (see CLAUDE.md, "Data layout") goes in <data>, mounted at /opt/MOTSFusion/data; weights at /weights.
# Full pipeline on the KITTI MOTS validation split (flow/disp, poses, point images, tracking, eval):
#   docker/fetch_data.sh <data> <weights> && docker/run_pipeline.sh <data> <weights>
# Quick check (no data needed): docker run --rm --gpus all osrr/tobiasfshr__motsfusion:demo
#   builds FlowNet3/DispNet3 graphs on a synthetic pair and checks lmbspecialops on the GPU.
# Override LMB_CUDA_ARCH (default 86) for other GPUs: --build-arg LMB_CUDA_ARCH=80
FROM nvcr.io/nvidia/tensorflow:23.03-tf1-py3

ARG LMB_CUDA_ARCH=86
ARG LMBSPECIALOPS_COMMIT=3e01eba
ARG NETDEF_SLIM_COMMIT=5547876

RUN pip install --no-cache-dir pycocotools==2.0.7 munkres==1.1.4 scikit-image==0.18.3 pypng==0.20220715.0 imageio==2.31.1 \
      opencv-python-headless==4.7.0.72 imbalanced-learn==0.10.1 vtk==9.2.6

COPY docker/patch_lmbspecialops.sh /opt/patch_lmbspecialops.sh
RUN git clone -b eccv18 https://github.com/lmb-freiburg/lmbspecialops.git /opt/lmbspecialops \
 && cd /opt/lmbspecialops && git checkout ${LMBSPECIALOPS_COMMIT} \
 && sh /opt/patch_lmbspecialops.sh /opt/lmbspecialops ${LMB_CUDA_ARCH} \
 && mkdir build && cd build \
 && cmake .. -DTENSORFLOW_FRAMEWORK_LIB="$(python -c 'import tensorflow as tf; print(tf.sysconfig.get_lib())')/libtensorflow_framework.so.1" \
 && make -j"$(nproc)" lmbspecialops \
 && rm -rf webp lz4 \
 && git clone https://github.com/lmb-freiburg/netdef_slim.git /opt/netdef_slim \
 && cd /opt/netdef_slim && git checkout ${NETDEF_SLIM_COMMIT}

ENV LMBSPECIALOPS_LIB=/opt/lmbspecialops/build/lib/lmbspecialops.so \
    PYTHONPATH=/opt:/opt/lmbspecialops/python:/opt/MOTSFusion \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PYTHONUNBUFFERED=1

COPY . /opt/MOTSFusion
WORKDIR /opt/MOTSFusion
# Weights are mounted at runtime under /weights (docker/fetch_data.sh):
#   netdef snapshots -> /weights/netdef/<Net>/CSS-ft-kitti/training/...
#   BB2SegNet checkpoint -> /weights/bb2segnet/
RUN for n in FlowNet3 DispNet3; do ln -s /weights/netdef/$n/CSS-ft-kitti/training external/netdef_models/$n/CSS-ft-kitti/training; done \
 && ln -s /weights/bb2segnet external/BB2SegNet/summaries

RUN useradd -m -u 1000 motsfusion && chown -R motsfusion /opt/MOTSFusion
USER motsfusion
# refinement_net reads $USER (datasets/util/Util.py)
ENV USER=motsfusion
CMD ["python", "docker/netdef_selftest.py"]
