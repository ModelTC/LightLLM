.. _installation:

安装指南
============

Lightllm 是一个纯python开发的推理框架，其中的算子使用triton编写。

环境要求
------------

* 操作系统: Linux
* Python: 3.10
* GPU: 计算能力 7.0 以上 (e.g., V100, T4, RTX20xx, A100, L4, H100, 等等.)

.. _build_from_docker:

使用docker安装
----------------
安装lightllm最简单的方法是使用官方镜像，你可以直接拉取官方镜像并运行：

.. code-block:: console

    $ # 拉取官方镜像
    $ docker pull ghcr.io/modeltc/lightllm:main
    $
    $ # 运行服务, 注意现在的lightllm服务非常的依赖共享内存部分，在启动
    $ # 前请确保你的docker设置中已经分配了足够的共享内存，否则可能导致
    $ # 服务无法正常启动。
    $ # 1.如果是纯文本服务，建议分配2GB以上的共享内存, 如果你的内存充足，建议分配16GB以上的共享内存.
    $ # 2.如果是多模态服务，建议分配16GB以上的共享内存，具体可以根据实际情况进行调整.
    $ # 如果你没有足够的共享内存，可以尝试在启动服务的时候调低 --running_max_req_size 参数，这会降低
    $ # 服务的并发请求数量，但可以减少共享内存的占用。如果是多模态服务，也可以通过降低 --cache_capacity
    $ # 参数来减少共享内存的占用。
    $ docker run -it --gpus all -p 8080:8080            \
    $   --shm-size 2g -v your_local_path:/data/         \
    $   ghcr.io/modeltc/lightllm:main /bin/bash

你也可以使用源码手动构建镜像并运行,建议手动构建镜像,因为更新比较频繁：

.. code-block:: console

    $ # 进入代码仓库的根目录
    $ cd /lightllm
    $ # 手动构建镜像。
    $ docker build -t <image_name> -f ./docker/Dockerfile .
    $
    $ # 运行
    $ docker run -it --gpus all -p 8080:8080            \
    $   --shm-size 2g -v your_local_path:/data/         \
    $   <image_name> /bin/bash

或者你也可以直接使用脚本一键启动镜像并且运行：

.. code-block:: console

    $ # 查看脚本参数
    $ python tools/quick_launch_docker.py --help

.. note::
    如果你使用多卡，你也许需要提高上面的 –shm_size 的参数设置。

.. _build_from_source:

使用源码安装
----------------

你也可以使用源码安装Lightllm：

.. code-block:: console

    $ # (推荐) 创建一个新的 conda 环境
    $ conda create -n lightllm python=3.10 -y
    $ conda activate lightllm
    $
    $ # 下载lightllm的最新源码
    $ git clone https://github.com/ModelTC/lightllm.git
    $ cd lightllm
    $
    $ # 安装lightllm的依赖 (CUDA 13.0)
    $ pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
    $
    $ # 安装lightllm的依赖 (摩尔线程 GPU)
    $ ./generate_requirements_musa.sh
    $ pip install -r requirements-musa.txt

CUDA 与摩尔线程环境均需执行下面的安装或升级步骤。补丁版 Hypercorn 与原版的版本号相同。

.. code-block:: console

    $ python -m pip install --force-reinstall --no-deps -r docker/requirements.hypercorn.txt
    $ python lightllm/utils/verify_hypercorn.py
    $
    $ # 安装lightllm
    $ python setup.py install

使用 uv 安装
----------------

也可以使用 `uv <https://docs.astral.sh/uv/>`_ 安装 Lightllm：

.. code-block:: console

    $ # 创建 Python 3.10 虚拟环境
    $ uv venv --python 3.10
    $ source .venv/bin/activate
    $
    $ # 安装 Lightllm 依赖 (CUDA 13.0)
    $ uv pip install -r requirements.txt --torch-backend=cu130
    $
    $ # 补丁版和原版 Hypercorn 都使用 0.18.0 版本号，源码安装或升级时需替换并校验 HTTP/2 处理模块。
    $ uv pip install --reinstall --no-deps -r docker/requirements.hypercorn.txt
    $ python lightllm/utils/verify_hypercorn.py
    $
    $ # 安装 Lightllm
    $ uv pip install -e .
