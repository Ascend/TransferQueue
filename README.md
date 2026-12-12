<div align="center">
  <h2 align="center">
      TransferQueue: An asynchronous streaming data management module for efficient post-training
  </h2>
  <a href="https://arxiv.org/abs/2507.01663" target="_blank"><strong>Paper</strong></a>
| <a href="https://zhuanlan.zhihu.com/p/1930244241625449814" target="_blank"><strong>Zhihu</strong></a>
| <a href="https://github.com/TransferQueue/community_doc/blob/main/other_assets/WeChatGroup.png?raw=true" target="_blank"><strong>WeChat</strong></a>
  <br />
  <br />

  <a href="https://deepwiki.com/Ascend/TransferQueue"><img src="https://devin.ai/assets/deepwiki-badge.png" alt="Ask DeepWiki.com" style="height:20px;"></a>
  [![GitHub Repo stars](https://img.shields.io/github/stars/Ascend/TransferQueue)](https://github.com/Ascend/TransferQueue/stargazers/)
  [![GitHub commit activity](https://img.shields.io/github/commit-activity/w/Ascend/TransferQueue)](https://github.com/Ascend/TransferQueue/graphs/commit-activity)

</div>
<br/>

<h2 id="overview">🎉 Overview</h2>

TransferQueue is a high-performance data storage and transfer module with panoramic data visibility and streaming scheduling capabilities, optimized for efficient dataflow in post-training workflows.

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/tq_arch.png?raw=true" width="70%">
</p>

TransferQueue offers **fine-grained, sub-sample-level** data management and **load-balancing** capabilities. It serves as a data gateway that decouples explicit data dependencies across computational tasks, enabling a divide-and-conquer approach that significantly simplifies algorithm controller design.

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/main_func.png?raw=true" width="100%">
</p>

<h2 id="updates">🔄 Updates</h2>

 - **December 8, 2026**: 🔥 **TransferQueue v0.2.0 is released!** This release introduces an optional **Rust Controller** backend (`controller.backend="rust"`, bundled in prebuilt Linux wheels) with native MessagePack metadata to eliminate control-plane GIL contention ([RFC#220](https://github.com/Ascend/TransferQueue/issues/220), [PR#221](https://github.com/Ascend/TransferQueue/pull/221), [PR#223](https://github.com/Ascend/TransferQueue/pull/223)), and a pluggable **`PayloadTransfer`** transport abstraction for `SimpleStorage` to decouple storage from wire transport for future high-performance backends such as RDMA/UCX ([RFC#208](https://github.com/Ascend/TransferQueue/issues/208), [PR#214](https://github.com/Ascend/TransferQueue/pull/214)).
 - **September 8, 2026**: 🔥 TransferQueue has been adopted in [Meshy](https://github.com/OpenBMB/Meshy). Meshy models each role as a dedicated service, and TransferQueue serves as the data flow manager that connects each role.
 - **August 14, 2026**: 🔥 TransferQueue has been adopted in [Dressage](https://github.com/Accio-Lab/Dressage). By integrating TQ, peak memory usage of the data plane on the master node is reduced by 91% in a 32-node GLM-5.2 setup. Refer to the [report](https://github.com/Accio-Lab/Dressage/blob/main/docs/trajectory-storage-refactor-en.md) for details.
 - **June 18, 2026**: 🔥 TransferQueue has been adopted in [ROLL](https://github.com/alibaba/ROLL/pull/463). This integration introduces a [`RemoteBatch`](https://github.com/alibaba/ROLL/blob/main/docs_roll/docs/User%20Guides/Advanced%20Features/remote_batch_transfer.md) abstraction, enabling seamless compatibility with existing `DataProto` design.
 - **June 9, 2026**: 🔥 TransferQueue has been adopted in [UniRL](https://github.com/Tencent-Hunyuan/UniRL), a unified RL framework for multimodal models developed by Tencent Hunyuan.
 - **April 15, 2026**: 🔥 TransferQueue has been adopted in [Relax](https://github.com/redai-infra/Relax)! By leveraging the `StreamingDataLoader` abstraction, it schedules training data across the cluster at micro-batch granularity, reducing synchronization barriers in a single-controller setup.
 - **April 10, 2026**: 🔥 TransferQueue is now officially integrated into [verl](https://github.com/verl-project/verl/pull/5401)! <span style="color: #FF0000;">**We achieved an end-to-end performance gain of 49.1% for multi-modal post-training on a 128 × H100 GPU cluster!**</span> Refer to [our blog](https://www.yuque.com/haomingzi-lfse7/lhp4el/gm8mkpfu83luuhxg?singleDoc#) for more details.
 - **Feb 8, 2026**: 🔥 Initialization and usage are greatly simplified by high-level APIs [PR#26](https://github.com/Ascend/TransferQueue/pull/26), [PR#28](https://github.com/Ascend/TransferQueue/pull/28). You can now use a Redis-style API to take advantage of most of the advanced features provided by TransferQueue!
 - **Jan 28, 2026**: We experimentally introduce the `StreamingDataLoader` interface for a fully-streamed production-consumption pipeline. Refer to our [tutorials/06_streaming_dataloader.py](https://github.com/Ascend/TransferQueue/blob/main/tutorial/06_streaming_dataloader.py) for details.
 - **Dec 30, 2025**: **TransferQueue x verl** integration has been tested with the DAPO algorithm at scale **(64 nodes, 1024 cards)**. It significantly optimizes host memory utilization and accelerates data transfers. Stay tuned for more details!
 - **Dec 20, 2025**: 🔥 The official [tutorial](https://github.com/Ascend/TransferQueue/tree/main/tutorial) is released! Feel free to check it out.
 - **Nov 10, 2025**: We disentangled the data retrieval logic from TransferQueueController [PR#101](https://github.com/TransferQueue/TransferQueue/pull/101). Now you can implement your own `Sampler` to customize data consumption.
 - **Nov 5, 2025**: We provide a `KVStorageManager` that simplifies the integration with KV-based storage backends [PR#96](https://github.com/TransferQueue/TransferQueue/pull/96). The first available KV-based backend is [openYuanrong](https://gitcode.com/openeuler/yuanrong-datasystem).
 - **Nov 4, 2025**: Data partitioning capability is available in [PR#98](https://github.com/TransferQueue/TransferQueue/pull/98). Now you can define logical data partitions to manage your train/val/test datasets.
 - **Oct 25, 2025**: Storage backends are now pluggable in [PR#66](https://github.com/TransferQueue/TransferQueue/pull/66). You can try to integrate your own storage backend with TransferQueue now!
 - **Oct 21, 2025**: Early integration with verl is ready [verl/pull/3649](https://github.com/volcengine/verl/pull/3649). Following PRs will optimize the single controller architecture by fully decoupling data & control flows.
 - **July 22, 2025**: We published a series of Chinese blog posts on <a href="https://zhuanlan.zhihu.com/p/1930244241625449814">Zhihu 1</a>, <a href="https://zhuanlan.zhihu.com/p/1933259599953232589">2</a>.
 - **July 21, 2025**: We initiated an RFC in the verl community [verl/RFC#2662](https://github.com/volcengine/verl/discussions/2662).
 - **July 2, 2025**: We published the paper [AsyncFlow](https://arxiv.org/abs/2507.01663).

<h2 id="components">🧩 Components</h2>

### Control Plane: Panoramic Data Management

In the control plane, `TransferQueueController` tracks the **production status** and **consumption status** of each training sample as metadata. A sample becomes available to downstream tasks when every required field is ready.

We also track the consumption history for each computational task (e.g., `generate_sequences`, `compute_log_prob`, etc.). Therefore, even when different computational tasks require the same data field, they can consume the data independently without interfering with each other.

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/control_plane.png?raw=true" width="70%">
</p>

To make the data retrieval process more customizable, we provide a `Sampler` class that allows users to define their own data retrieval and consumption logic. Refer to the [Customize](#customize) section for details.

For high-throughput workloads, TransferQueue also provides an optional **Rust Controller** backend (`controller.backend="rust"` or `TQ_CONTROLLER_BACKEND=rust`) powered by native MessagePack metadata and compact bitmaps to eliminate GIL contention on the control-plane hot path (uses built-in FIFO sampling by default and invokes custom Python `BaseSampler` configurations on demand; see [Quick Start](#quick-start)). Full system [checkpointing](docs/checkpoint.md) and [Prometheus/Grafana metrics](docs/metrics.md) are also supported for fault tolerance and observability.

> **load-balancing** capabilities are experimentally supported in the control plane. This design enables us to offload some data management capabilities from single controller. Refer to [#PR70](https://github.com/Ascend/TransferQueue/pull/70) for details.

### Data Plane: Distributed Data Storage

In the data plane, we utilize a pluggable design, enabling TransferQueue to integrate with different storage backends based on user requirements.

Specifically, we provide a `StorageManager` abstraction class that defines the core APIs as follows:

- `async def put_data(self, data: TensorDict, metadata: BatchMeta, data_parser=None) -> None`
- `async def get_data(self, metadata: BatchMeta, data_parser=None, parser_args=None) -> TensorDict`
- `async def clear_data(self, metadata: BatchMeta, fields: list[str] | None = None) -> None`

This class encapsulates the core interaction logic within the TransferQueue system. You only need to write a simple subclass to integrate your custom storage backend. Refer to the [Customize](#customize) section for details.

Currently, we support the following storage backends:

- SimpleStorage: Distributed CPU storage built on a pluggable `PayloadTransfer` transport layer (defaulting to ZMQ), with optional [local SSD offload](docs/ssd_offload.md), storage-side parsing and updates, and shared fields. It is the default backend and needs no external storage service.
- [Yuanrong](https://gitee.com/openeuler/yuanrong-datasystem) ([usage guide](docs/storage_backends/openyuanrong_datasystem.md), beta, [#PR107](https://github.com/TransferQueue/TransferQueue/pull/107), [#PR96](https://github.com/TransferQueue/TransferQueue/pull/96)): An Ascend native data system that provides hierarchical storage interfaces including HBM/DRAM/SSD.
- [MooncakeStore](https://github.com/kvcache-ai/Mooncake) ([GDR guide](docs/storage_backends/mooncake_gdr.md), beta, [#PR162](https://github.com/TransferQueue/TransferQueue/pull/162)): A high-performance, KV-based hierarchical storage supporting host RDMA, GPUDirect RDMA (GDR), and SSD offload.

Among them, `SimpleStorageUnit` serves as our default storage backend, coordinated by the `AsyncSimpleStorageManager` class. Storage units are distributed across eligible Ray nodes. Within SimpleStorage, each partition's rows are balanced across units by row count; this does not account for differences in payload size.

`SimpleStorageUnit` employs a 2D data structure as follows:

- Each row corresponds to a training sample, assigned a unique index within the corresponding global batch.
- Each column represents the input/output data fields for computational tasks.

This data structure design is motivated by the computational characteristics of the post-training process, where each training sample is generated in a relayed manner across task pipelines. It provides precise addressing capabilities, enabling fine-grained, concurrent data read/write operations in a streaming manner.

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/data_plane.png?raw=true" width="70%">
</p>

### User Interface: High-Level & Low-Level APIs

| Interface | How consumers select data | Typical use |
|---|---|---|
| **KV Interface** | Explicit string keys and selected fields | A trainer or replay buffer dispatches samples |
| **StreamingDataLoader** | A sampler selects samples whose required fields are ready | Distributed ranks consume a streaming pipeline |
| **TransferQueueClient** | `BatchMeta` identifies rows, fields and readiness | Custom scheduling and metadata-based integrations |

#### Key-Value API

Use string keys to read or write selected fields when your application controls
sample dispatch. Each key identifies a sample within a partition. Start with
[the interactive notebook](tutorial/basic.ipynb) or [Tutorial 02](tutorial/02_kv_interface.py).

| API | Behavior |
|---|---|
| `(async_)kv_put`, `(async_)kv_batch_put` | Store samples or add/replace fields, with optional metadata tags |
| `(async_)kv_update`, `(async_)kv_batch_update` | Merge new values into stored fields, such as appending response chunks |
| `(async_)kv_batch_get` | Read selected fields for the requested keys |
| `(async_)kv_list` | List keys and tags in one or all partitions |
| `(async_)kv_describe` | Show a key's fields, readiness and shared-field sources |
| `(async_)kv_exists` | Check key existence and list ready fields |
| `(async_)kv_link` | Link fields to shared data in `tq.PUBLIC_PARTITION` |
| `(async_)kv_clear` | Delete keys or selected fields |
| `(async_)kv_clear_unlinked_public` | Reclaim shared data no longer referenced by trajectories |

> **Concurrency**: TQ does not coordinate concurrent writers. The last write to a key or field wins,
> and tags are stored as one dict per sample, so a writer that sets one tag can overwrite tags another
> writer set on the same sample. For a sequence that reads, computes and writes back, `kv_put` does not
> check `kv_global_lock`: take the lock around the sequence **and** make every writer that touches the
> same keys take it too, or the race remains (see [Tutorial 10](tutorial/10_kv_locks.py)).

**Key Features**

- **Redis-style Semantics**: Familiar KV interface (Put/Get/List) for a zero learning curve.
- **Fine-grained Access**: Update or retrieve specific fields (columns) within a key (row) without requiring a full-row operation.
- **Partition Isolation**: Logical separation of storage namespaces.
- **Metadata Tags**: Lightweight metadata for status tracking.
- **Pluggable Backends**: Supports multiple backends.
- **Incremental Updates**: Build responses in chunks and publish complete fields to consumers. See [Tutorial 02](tutorial/02_kv_interface.py).
- **Shared Fields**: Store a field once for reuse across samples. See [Tutorial 07](tutorial/07_shared_fields.py).
- **Storage-side Parsing**: Decode references on put or return selected tokens and frames on get. See [Tutorial 08](tutorial/08_data_parser.py) and [the notebook](tutorial/basic.ipynb).
- **Selective Recovery**: Save unfinished rollout samples and restore them into a running TQ. See [Tutorial 09](tutorial/09_data_dump.py) and [the selective dump guide](docs/data_dump.md).

#### StreamingDataLoader API

Designed as a drop-in replacement for the standard PyTorch `DataLoader`, this API allows each rank to automatically consume data without single-controller intervention.

In this scenario, `TransferQueueController` serves as a side-controller for data dispatching, with a user-defined `Sampler` class to organize the dataflow.
It encapsulates the complex scheduling and data transfer logic required for various parallelism strategies, seamlessly integrating TransferQueue into existing training workflows and simplifying the development of disaggregated frameworks.

See [tutorial/06_streaming_dataloader.py](tutorial/06_streaming_dataloader.py) for more details.

#### Low-Level Native API

The native interfaces of TransferQueue are implemented in `TransferQueueClient`. It offers maximum flexibility through native, atomic operations.

Developers can leverage `TransferQueueClient` directly to implement advanced features that require fine-grained control and fully streamed data scheduling, as illustrated in the following tutorials:

- [tutorial/03_metadata_concepts.py](tutorial/03_metadata_concepts.py)
- [tutorial/04_understanding_controller.py](tutorial/04_understanding_controller.py)
- [tutorial/05_custom_sampler.py](tutorial/05_custom_sampler.py)

### Tutorials

Start with [the basic notebook](tutorial/basic.ipynb) for an interactive walkthrough.
The scripts below run from the repository root with CPU tensors and SimpleStorage.

| Tutorial | What you will learn |
|---|---|
| [01: Core components](tutorial/01_core_components.py) | Controller, client and storage responsibilities |
| [02: KV interface](tutorial/02_kv_interface.py) | Put/get, staged updates, readiness probes and field-level clear |
| [03: Metadata](tutorial/03_metadata_concepts.py) | BatchMeta operations and shared fields without string keys |
| [04: Controller](tutorial/04_understanding_controller.py) | Partitions, field readiness and consumption tracking |
| [05: Custom samplers](tutorial/05_custom_sampler.py) | Select and consume ready samples |
| [06: StreamingDataLoader](tutorial/06_streaming_dataloader.py) | Distributed consumption, DP rank coordination and micro-batches |
| [07: Shared fields](tutorial/07_shared_fields.py) | Share fields across samples, read shared and private fields, and reclaim shared data |
| [08: Data parsers](tutorial/08_data_parser.py) | Load files on put and select tensor rows on get using storage-side parsers |
| [09: Selective recovery](tutorial/09_data_dump.py) | Save and resume unfinished samples with shared fields |
| [10: KV locks](tutorial/10_kv_locks.py) | Coordinate concurrent reads and writes with local and global key locks |

<h2 id="show-cases">🔥 Showcases</h2>

### Collocated Example

#### verl
The primary motivation for integrating TransferQueue into verl is to **alleviate the data transfer bottleneck of the single controller `RayPPOTrainer`**. Currently, all `DataProto` objects must be routed through `RayPPOTrainer`, resulting in a single-point bottleneck for the entire post-training system.

<p align="center">
  <img src="https://raw.githubusercontent.com/wuxibin89/verl/refs/heads/wuxibin/doc_images/docs/_static/transfer_queue.png" width="100%">
</p>

Official integration with verl is available at [verl/pull/5401](https://github.com/verl-project/verl/pull/5401), with the design doc at [[RFC] PPOTrainer with TransferQueue Integration](https://github.com/verl-project/verl/issues/5400). You may also refer to our [recipe](https://github.com/Ascend/TransferQueue/blob/main/recipe/simple_use_case/single_controller_demo.py), where we mimic verl usage in a high-level manner. 


### Disaggregated Example

We have experimentally implemented a **standardized, fully-streamed distributed** workflow via TransferQueue. 

By leveraging the `RankAwareSampler` and `StreamingDataLoader` interfaces, we achieve a **streamlined micro-batch-level producer-consumer pipeline**. This design eliminates the need to manually determine data dispatching logic across varying parallelism strategies—a typical complexity in the single-controller paradigm—thereby greatly simplifying framework design. 

Please refer to [tutorial/06_streaming_dataloader.py](tutorial/06_streaming_dataloader.py) for more details.

<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/tq_streaming_dataloader.png?raw=true" width="70%">
</p>

<h2 id="quick-start">🚀 Quick Start</h2>

### Use Python package
```bash
pip install TransferQueue
```
Prebuilt Linux (`x86_64` and `aarch64`) wheels bundle the compiled Rust Controller extension, so no Rust toolchain is required at runtime.

On Python 3.12+, sockets use [pyomq](https://pypi.org/project/pyomq/), a pyzmq-compatible binding over the Rust ZMTP engine OMQ; older Pythons use pyzmq. Set `TQ_ZMQ_BACKEND=pyzmq` (or `pyomq`) to force one. Both speak ZMTP 3.x, so mixed processes interoperate.

### Install from source code

1. Clone the source code from the GitHub repository
   ```bash
   git clone https://github.com/Ascend/TransferQueue/
   cd TransferQueue
   ```

2. Install from source code
   ```bash
   pip install .
   ```
   > Note: Without a Rust toolchain installed, `pip install .` skips the optional Rust extension and installs TransferQueue with the default Python Controller.

### Build the Rust Controller from source

1. Install the [Rust toolchain](https://www.rust-lang.org/tools/install) (`rustup` automatically selects the version pinned in `rust-toolchain.toml`):
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   source "$HOME/.cargo/env"
   ```

2. Install TransferQueue from source:
   ```bash
   pip install .
   ```

3. Enable the Rust Controller (uses built-in FIFO sampling by default, or delegates to any configured `controller.sampler`):
   ```python
   import transfer_queue as tq

   tq.init({"controller": {"backend": "rust"}})
   ```

### Build wheel package from source code

1. Clone the source code from the GitHub repository
   ```bash
   git clone https://github.com/Ascend/TransferQueue/
   cd TransferQueue
   ```

2. Install dependencies
   ```bash
   pip install build
   ```

3. Build and install
   ```bash
   python -m build --wheel
   pip install dist/*.whl
   ```

<h2 id="performance">📊 Performance</h2>

### Simple Case: Regular Tensor
<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/performance_simple_0.2.0.png?raw=true" width="100%">
</p>

### Complex Case: Regular Tensor + NestedTensor + NonTensor
<p align="center">
  <img src="https://github.com/TransferQueue/community_doc/blob/main/docs/performance_complex_0.2.0.png?raw=true" width="100%">
</p>

> Note: The openYuanrong benchmark uses only a single NPU, so it doesn't reflect multi-NPU scalability. Additionally, openYuanrong was tested on a different hardware setup than the other backends.

For detailed performance benchmarks, please refer to [the full benchmark report](https://www.yuque.com/haomingzi-lfse7/lhp4el/gg98e39q8n10830e?singleDoc#).

### Stress Test
Beyond throughput, we also validated stability under high concurrency. We provide a [stress test report](https://www.yuque.com/haomingzi-lfse7/lhp4el/mt0vedqy7c337pgg?singleDoc#) that demonstrates more than **8192 concurrent clients writing 2 TB of data** into TransferQueue across 4 nodes. The system remains stable without any crashes or data loss.

<h2 id="customize"> 🛠️ Customize TransferQueue</h2>

### Define your own data retrieval logic
We provide a `BaseSampler` abstraction class, which defines the following interface:

```python3
@abstractmethod
def sample(
    self,
    ready_indexes: list[int],
    batch_size: int,
    *args: Any,
    **kwargs: Any,
) -> tuple[list[int], list[int]]:
    """Sample a batch of indices from the ready indices.

    Args:
        ready_indexes: List of global indices for which all required fields of the
        corresponding samples have been produced, and the samples are not labeled as
        consumed in the corresponding task.
        batch_size: Number of samples to select
        *args: Additional positional arguments for specific sampler implementations
        **kwargs: Additional keyword arguments for specific sampler implementations

    Returns:
        List of sampled global indices of length batch_size
        List of global indices of length batch_size that should be labeled as consumed
        (will never be retrieved in the future)

    Raises:
        ValueError: If batch_size is invalid or ready_indexes is insufficient
    """
    raise NotImplementedError("Subclasses must implement sample")
```

In this design, we separate data retrieval and data consumption through the two return values, which enables us to easily control sample replacement. We have implemented built-in samplers including `SequentialSampler`, `GRPOGroupNSampler`, `SeqlenBalancedSampler`, and `RankAwareSampler`.

Configure a sampler via `tq.init()` (works with both `python` and `rust` controller backends; `controller.backend="rust"` uses built-in native FIFO sampling for `SequentialSampler` and invokes custom `BaseSampler` implementations on demand). During each `get_meta` call, you can also pass dynamic sampling parameters via `sampling_config`.

```python3
import transfer_queue as tq
from omegaconf import OmegaConf

# Option 1: Select a built-in sampler by name
tq.init({"controller": {"sampler": "GRPOGroupNSampler"}})

# Option 2: Pass a custom sampler class or instance
conf = OmegaConf.create(
    {"controller": {"sampler": YourOwnSampler(config)}},
    flags={"allow_objects": True},
)
tq.init(conf)

# Use the sampler
client = tq.get_client()
batch_meta = client.get_meta(
    data_fields=["input_ids", "attention_mask"],
    batch_size=8,
    partition_id="train_0",
    task_name="generate_sequences",
)
```

<span style="color: #FF0000;">**Refer to [tutorial/05_custom_sampler.py](https://github.com/Ascend/TransferQueue/blob/main/tutorial/05_custom_sampler.py) for more details.**</span>


### How to integrate a new storage backend

The data plane is organized as follows:
```text
transfer_queue/
└── storage/
    ├── __init__.py
    ├── simple_storage.py                 # Default distributed storage backend (SimpleStorageUnit)
    ├── exceptions.py                     # Shared storage-layer exceptions
    ├── bootstrap/                        # Backend lifecycle bootstrap providers
    │   ├── __init__.py
    │   ├── provider.py                   # StorageBootstrapProvider interface
    │   ├── simple_storage_bootstrap.py
    │   ├── yuanrong_bootstrap.py
    │   └── mooncake_bootstrap.py
    ├── payload_transfer/                 # Pluggable data-plane transport abstraction for SimpleStorage
    │   ├── __init__.py
    │   ├── base.py                       # PayloadTransfer, PayloadPeerInfo, RequestHeader, PayloadReply
    │   ├── errors.py                     # TransferError, TransferTimeout, StorageRejected
    │   └── zmq.py                        # ZmqPayloadTransfer (default ZMQ transport)
    ├── managers/                         # Upper-level adapters coordinating storage with TQ controller
    │   ├── __init__.py
    │   ├── base.py                       # StorageManager, KVStorageManager, StorageManagerFactory
    │   ├── simple_storage_manager.py     # AsyncSimpleStorageManager
    │   ├── yuanrong_manager.py           # YuanrongStorageManager
    │   └── mooncake_manager.py           # MooncakeStorageManager
    └── clients/                          # Low-level clients wrapping external KV storage backends
        ├── __init__.py
        ├── base.py                       # StorageKVClient, StorageClientFactory
        ├── yuanrong_client.py            # YuanrongStorageClient
        └── mooncake_client.py            # MooncakeStoreClient
```

To integrate TransferQueue with a custom storage backend, start by implementing a subclass that inherits from `StorageManager`. This subclass acts as an adapter between the TransferQueue system and the target storage backend. For KV-based storage backends, you can simply inherit from `KVStorageManager`, which can serve as the general manager for all KV-based backends.

To plug a custom data-plane transport (such as RDMA/UCX) into `SimpleStorage` without replacing the storage unit itself, implement the `PayloadTransfer` interface in `storage/payload_transfer/base.py`.

Distributed storage backends often come with their own native clients serving as the interface of the storage system. In such cases, a low-level adapter for this client can be written, following the examples provided in the `storage/clients` directory.

Factory classes are provided for both `StorageManager` and `StorageClient` to facilitate easy integration. Adding necessary descriptions of required parameters in the factory class helps enhance the overall user experience.

<h2 id="contribution"> ✏️ Contribution Guide</h2>

<span style="color: #FF0000;">**Contributions are warmly welcome!**</span>

New ideas, feature suggestions, and user experience feedback are all encouraged—feel free to submit issues or PRs. We will respond as soon as possible.

We recommend using pre-commit for better code format.

```bash
# install pre-commit
pip install pre-commit

# run the following command in your repo folder, then fix the check before committing your code
pre-commit install && pre-commit run --all-files --show-diff-on-failure --color=always
```

<h2 id="citation">📑 Citation</h2>
Please kindly cite our paper if you find this repo is useful:

```bibtex
@article{han2025asyncflow,
  title={AsyncFlow: An Asynchronous Streaming RL Framework for Efficient LLM Post-Training},
  author={Han, Zhenyu and You, Ansheng and Wang, Haibo and Luo, Kui and Yang, Guang and Shi, Wenqi and Chen, Menglong and Zhang, Sicheng and Lan, Zeshun and Deng, Chunshi and others},
  journal={arXiv preprint arXiv:2507.01663},
  year={2025}
}
```
