FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
# Tolerate slow PyPI mirrors (pip's default read timeout is 15 s; torch wheels are large)
ENV PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10

# ------------------------------------------------------------------
# 1. System packages
# ------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        software-properties-common \
        gpg-agent \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        git \
        build-essential \
        python3.12 \
        python3.12-venv \
        python3.12-dev \
        libegl1 \
        libgl1 \
        libegl-mesa0 \
        libgl1-mesa-dri \
        libglvnd0 \
        libx11-6 \
        libxrandr2 \
        libxinerama1 \
        libxcursor1 \
        libxi6 \
        libxxf86vm1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------------
# 2-3. Python libraries in a venv
# ------------------------------------------------------------------
ENV VIRTUAL_ENV=/opt/venv
RUN python3.12 -m venv ${VIRTUAL_ENV} \
    && ${VIRTUAL_ENV}/bin/pip install --no-cache-dir --upgrade pip setuptools wheel \
    && ${VIRTUAL_ENV}/bin/pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu121 \
        mujoco==4.0.1 \
        numpy==2.5.5 \
        scipy==1.18.1 \
        pillow==13.0.0 \
        torch==2.5.1 \
        open3d
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

# Off-screen rendering backend used by mujoco.Renderer (same default as check_setup.py)
ENV MUJOCO_GL=egl

# GPU passthrough (used only when the container is started with --gpus all).
# "graphics" lets EGL render on the NVIDIA GPU instead of Mesa/llvmpipe;
# "compute" is what PyTorch/GraspNet uses.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

# ------------------------------------------------------------------
# 4. Non-root user matching whoever builds the image
# ------------------------------------------------------------------
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000
RUN apt-get update && apt-get install -y --no-install-recommends \
        sudo \
        bash-completion \
    && rm -rf /var/lib/apt/lists/* \
    && (userdel -r ubuntu 2>/dev/null || true) \
    && groupadd -o --gid ${USER_GID} ${USERNAME} \
    && useradd --no-log-init -o -m -s /bin/bash \
         --uid ${USER_UID} --gid ${USER_GID} ${USERNAME} \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME}

USER ${USERNAME}
WORKDIR /home/${USERNAME}/mujoco_ws

# ------------------------------------------------------------------
# 5. GraspNet CUDA extensions: pointnet2 and knn
# ------------------------------------------------------------------
USER root
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6"
COPY GraspNet-PointNet2-Pytorch-General-Upgrade/pointnet2 /opt/graspnet_ext/pointnet2
COPY GraspNet-PointNet2-Pytorch-General-Upgrade/knn /opt/graspnet_ext/knn
RUN umask 0000 \
    && export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    && pip install --no-cache-dir --no-build-isolation /opt/graspnet_ext/pointnet2 \
    && pip install --no-cache-dir --no-build-isolation /opt/graspnet_ext/knn \
    && rm -rf /opt/graspnet_ext \
    && chmod a+rwX ${VIRTUAL_ENV} ${VIRTUAL_ENV}/bin ${VIRTUAL_ENV}/lib/python3.12/site-packages
USER ${USERNAME}

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*
USER ${USERNAME}

# The package (code, GraspNet models and checkpoint) is mounted at runtime by docker/run.sh,
# at ~/mujoco_ws/src/pick_and_place_mj
CMD ["bash"]
