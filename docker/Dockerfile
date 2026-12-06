ARG CUDA_VERSION=13.0.0
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu22.04

ARG PYTHON_VERSION=3.10
ARG MAMBA_VERSION=24.7.1-0
ARG NIXL_REF=v1.2.0
# The independently buildable vLLM fork retains Hopper/DSV4 and supports out buffers.
ARG FLASH_MLA_REPO=https://github.com/vllm-project/FlashMLA.git
ARG FLASH_MLA_REF=5dceadbd9eabc9acfc547ef18ec8f7b14b980682
ARG DEEPGEMM_REF=891d57b4db1071624b5c8fa0d1e51cb317fa709f
ARG DEEPEP_REF=60d44037a702f651a6e18bd4aea65ed8409051c2
ARG DEEPEP_NCCL_VERSION=2.30.4
ARG FLASHQLA_VERSION=0.1.2
ARG TARGETPLATFORM
ARG ENABLE_DEEPEP=1
ARG ENABLE_NIXL=1
ARG ENABLE_CACHE=1
ARG ENABLE_SM100=0

ENV PATH=/opt/conda/bin:$PATH \
    CONDA_PREFIX=/opt/conda

RUN chmod 777 -R /tmp && \
    apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates \
      libssl-dev \
      curl \
      g++ \
      make \
      git \
      wget \
      poppler-utils && \
    rm -rf /var/lib/apt/lists/*

RUN case ${TARGETPLATFORM} in \
    "linux/arm64")  MAMBA_ARCH=aarch64  ;; \
    *)              MAMBA_ARCH=x86_64   ;; \
    esac && \
    wget -O ~/mambaforge.sh "https://github.com/conda-forge/miniforge/releases/download/${MAMBA_VERSION}/Mambaforge-${MAMBA_VERSION}-Linux-${MAMBA_ARCH}.sh" && \
    bash ~/mambaforge.sh -b -p /opt/conda && \
    rm ~/mambaforge.sh

RUN case ${TARGETPLATFORM} in \
    "linux/arm64")  exit 1 ;; \
    *)              /opt/conda/bin/conda update -y conda && \
                    /opt/conda/bin/conda install -y "python=${PYTHON_VERSION}" ;; \
    esac && \
    /opt/conda/bin/conda clean -ya

WORKDIR /lightllm

COPY ./requirements.txt /lightllm/requirements.txt
COPY docker/requirements.hypercorn.txt /lightllm/docker/requirements.hypercorn.txt
RUN pip install -U pip
RUN pip install -r /lightllm/requirements.txt --no-cache-dir \
    -i https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu130
RUN PIP_NO_INDEX=0 pip install --no-cache-dir "flash-qla==${FLASHQLA_VERSION}" -i https://pypi.org/simple
RUN export CPATH=/usr/local/cuda/targets/x86_64-linux/include/cccl:/usr/local/cuda/targets/x86_64-linux/include${CPATH:+:${CPATH}} && \
    git clone ${FLASH_MLA_REPO} /root/FlashMLA && \
    cd /root/FlashMLA && \
    git checkout ${FLASH_MLA_REF} && \
    git submodule update --init --recursive && \
    FLASH_MLA_DISABLE_SM100="$(if [ "${ENABLE_SM100}" = "1" ]; then echo 0; else echo 1; fi)" \
    pip install --no-cache-dir --no-build-isolation --no-deps .

RUN apt-get update && apt-get install -y libnuma-dev && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda \
    GDRCOPY_HOME=/usr/src/gdrdrv-2.4.4/

RUN if [ "${ENABLE_CACHE}" = "1" ]; then \
      apt-get update && apt-get install -y libboost-dev zlib1g-dev && rm -rf /var/lib/apt/lists/*; \
      LIGHTMEM_REF=9f9817b0ec6ae7055dea0542a63f66de2685ed90; \
      pip install --no-deps -v "git+https://github.com/ModelTC/LightMem.git@${LIGHTMEM_REF}#egg=light_mem"; \
    fi

RUN if [ "${ENABLE_NIXL}" = "1" ] || [ "${ENABLE_DEEPEP}" = "1" ]; then \
      apt-get update && apt-get install -y wget devscripts debhelper dh-make build-essential dkms && \
      apt-get install -y ibverbs-providers infiniband-diags perftest rdma-core libibverbs-dev librdmacm-dev && \
      rm -rf /var/lib/apt/lists/*; \
      mkdir -p /tmp/gdrcopy && cd /tmp \
      && git clone https://github.com/NVIDIA/gdrcopy.git -b v2.4.4 \
      && cd gdrcopy/packages \
      && CUDA=/usr/local/cuda ./build-deb-packages.sh \
      && dpkg -i gdrdrv-dkms_*.deb libgdrapi_*.deb gdrcopy-tests_*.deb gdrcopy_*.deb \
      && cd / && rm -rf /tmp/gdrcopy; \
    fi

RUN if [ "${ENABLE_DEEPEP}" = "1" ]; then \
      set -e; \
      ln -sf /usr/lib/x86_64-linux-gnu/libmlx5.so.1 /usr/lib/x86_64-linux-gnu/libmlx5.so; \
      python -m pip install --upgrade --no-deps \
        "nvidia-nccl-cu13==${DEEPEP_NCCL_VERSION}"; \
      cd /root && git clone https://github.com/deepseek-ai/DeepEP.git && cd DeepEP && git checkout ${DEEPEP_REF}; \
      ln -sf /opt/conda/lib/python${PYTHON_VERSION}/site-packages/nvidia/nvshmem/lib/libnvshmem_host.so.3 /opt/conda/lib/python${PYTHON_VERSION}/site-packages/nvidia/nvshmem/lib/libnvshmem_host.so; \
      ln -sf /opt/conda/lib/python${PYTHON_VERSION}/site-packages/nvidia/nccl/lib/libnccl.so.2 /opt/conda/lib/python${PYTHON_VERSION}/site-packages/nvidia/nccl/lib/libnccl.so; \
      pip install --no-build-isolation .; \
    fi

RUN cd /root && git clone https://github.com/deepseek-ai/DeepGEMM.git && \
    cd DeepGEMM && git checkout ${DEEPGEMM_REF} && \
    git submodule update --init --recursive && \
    pip install --no-build-isolation .

RUN if [ "${ENABLE_NIXL}" = "1" ]; then \
      apt-get update && apt-get install -y cmake automake autotools-dev libtool libz-dev && \
      DEBIAN_FRONTEND=noninteractive apt-get -y install --reinstall libibverbs-dev rdma-core ibverbs-utils libibumad-dev; \
      rm -rf /usr/lib/ucx && rm -rf /opt/hpcx/ucx && \
      cd /usr/local/src && \
      git clone https://github.com/openucx/ucx.git && \
      cd ucx && \
      git checkout v1.19.x && \
      ./autogen.sh && ./configure \
      --enable-shared \
      --disable-static \
      --disable-doxygen-doc \
      --enable-optimizations \
      --enable-cma \
      --enable-devel-headers \
      --with-cuda=/usr/local/cuda \
      --with-verbs=yes \
      --with-dm \
      --with-gdrcopy=/usr/local \
      --with-efa \
      --enable-mt && \
      make -j && \
      make -j install-strip && \
      ldconfig; \
      apt-get update && apt-get install -y pkg-config tmux net-tools && \
      cd /usr/local/src; \
      pip install --upgrade meson pybind11 patchelf; \
      git clone https://github.com/ai-dynamo/nixl.git -b ${NIXL_REF} && \
      cd nixl && \
      rm -rf build && \
      mkdir build && \
      meson setup build/ --prefix=/usr/local/nixl --buildtype=release && \
      cd build && \
      ninja && \
      ninja install && \
      cd .. && pip install . --no-deps; \
    fi

COPY . /lightllm
RUN pip install -e /lightllm --no-cache-dir \
    && python -m pip install --no-cache-dir --force-reinstall --no-deps -r docker/requirements.hypercorn.txt \
    && python lightllm/utils/verify_hypercorn.py

ARG AWQ_MARLIN_REF=53318911cab4e721d62c4c7678caad79b251fcf3
RUN if [ "${TARGETPLATFORM}" = "linux/amd64" ]; then \
      set -e; \
      mkdir /tmp/sglang-marlin && cd /tmp/sglang-marlin; \
      git init -q; \
      git fetch --depth=1 --filter=blob:none https://github.com/sgl-project/sglang.git "${AWQ_MARLIN_REF}"; \
      git checkout FETCH_HEAD -- LICENSE python/sglang/jit_kernel/include \
        python/sglang/jit_kernel/csrc/gemm/marlin python/sglang/jit_kernel/csrc/gemm/marlin_moe; \
      git apply /lightllm/tools/awq_marlin_hopper.patch; \
      python /lightllm/tools/build_awq_marlin.py \
        /tmp/sglang-marlin/python/sglang/jit_kernel /opt/lightllm-marlin; \
      cp LICENSE /opt/lightllm-marlin/LICENSE; \
      cd / && rm -rf /tmp/sglang-marlin; \
    fi

ARG RAGGED_TOPK_REF=4f1fa3ad050c095825434436e65d65e037c23b1c
RUN if [ "${TARGETPLATFORM}" = "linux/amd64" ]; then \
      set -e; \
      mkdir /tmp/sglang-topk && cd /tmp/sglang-topk; \
      git init -q; \
      git remote add origin https://github.com/sgl-project/sglang.git; \
      git fetch --depth=1 --filter=blob:none origin "${RAGGED_TOPK_REF}"; \
      git checkout FETCH_HEAD -- LICENSE python/sglang/kernels/jit/include \
        python/sglang/kernels/jit/csrc/deepseek_v4/topk_v2.cuh; \
      python /lightllm/tools/build_ragged_topk.py \
        /tmp/sglang-topk/python/sglang/kernels/jit /opt/lightllm-topk; \
      cp LICENSE /opt/lightllm-topk/LICENSE; \
      cd / && rm -rf /tmp/sglang-topk; \
    fi
