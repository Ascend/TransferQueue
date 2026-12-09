// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use std::sync::{Arc, Mutex, RwLock, Weak};

use rmpv::Value;

use crate::engine::lock_state;
use crate::state::ControllerState;

pub type MapEntries = [(Value, Value)];
pub type RawCustomMeta = (u64, Arc<[u8]>);

/// Selected and consumed global sample indices returned by a custom sampler.
#[derive(Debug, Default)]
pub struct SampleOutcome {
    pub sampled: Vec<u64>,
    pub consumed: Vec<u64>,
}

/// Language-agnostic callback interface for custom controller samplers (e.g. Python `BaseSampler`).
///
/// Implementations are invoked **outside** the `ControllerState` mutex so acquiring external
/// runtime locks (such as the Python GIL) can never invert lock ordering or block metrics scrapes.
pub trait SamplerBackend: Send + Sync {
    /// Return whether a cached batch exists when `ready_indexes.len() < batch_size`.
    fn has_cached_result(
        &self,
        partition_id: &str,
        task_name: &str,
        sampling_config: Option<&MapEntries>,
        raw_frames: &[Vec<u8>],
    ) -> std::result::Result<bool, String>;

    /// Select `(sampled_indexes, consumed_indexes)` for a `GET_META(mode="fetch")` request.
    fn sample(
        &self,
        partition_id: &str,
        task_name: &str,
        ready_indexes: &[u64],
        batch_size: usize,
        sampling_config: Option<&MapEntries>,
        raw_frames: &[Vec<u8>],
    ) -> std::result::Result<SampleOutcome, String>;

    /// Drop any cached sampling state associated with `partition_id`.
    fn clear_cache(&self, partition_id: &str) -> std::result::Result<(), String>;

    /// Serialize internal sampler state for checkpoint persistence.
    fn save_checkpoint(&self) -> std::result::Result<Vec<u8>, String>;

    /// Restore internal sampler state from checkpoint bytes (or `None` if absent).
    fn load_checkpoint(&self, state: Option<&[u8]>) -> std::result::Result<(), String>;
}

pub(crate) type SamplerSlot = RwLock<Option<Arc<dyn SamplerBackend>>>;

pub(crate) fn active_sampler(slot: &SamplerSlot) -> Option<Arc<dyn SamplerBackend>> {
    slot.read().ok().and_then(|guard| guard.as_ref().cloned())
}

/// Read-only handle into `ControllerState` allowing custom samplers to query partition metadata
/// on demand without materializing full partition snapshots or holding locks across callbacks.
#[derive(Clone)]
pub struct StateReader {
    state: Weak<Mutex<ControllerState>>,
}

/// Schema summary for a single partition field exported to read-only sampler views.
pub struct FieldSchemaView {
    pub name: String,
    pub dtype: Option<String>,
    pub shape: Option<Vec<u64>>,
    pub is_nested: bool,
    pub is_non_tensor: bool,
    pub per_sample_shapes: Option<Vec<Option<Vec<u64>>>>,
}

impl StateReader {
    pub(crate) fn new(state: &Arc<Mutex<ControllerState>>) -> Self {
        Self {
            state: Arc::downgrade(state),
        }
    }

    fn with_state<T>(
        &self,
        f: impl FnOnce(&ControllerState) -> std::result::Result<T, String>,
    ) -> std::result::Result<T, String> {
        let state = self
            .state
            .upgrade()
            .ok_or_else(|| "Controller engine has shut down".to_owned())?;
        let guard = lock_state(&state)?;
        f(&guard)
    }

    /// Fetch raw MessagePack `custom_meta` slices for `indexes` (or all active rows if `None`).
    pub fn partition_custom_meta(
        &self,
        partition_id: &str,
        indexes: Option<&[u64]>,
    ) -> std::result::Result<Vec<RawCustomMeta>, String> {
        self.with_state(|state| Ok(state.partition_custom_meta(partition_id, indexes)))
    }

    /// Fetch `(global_index, key)` pairs for `indexes` (or all active keyed rows if `None`).
    pub fn partition_keys(
        &self,
        partition_id: &str,
        indexes: Option<&[u64]>,
    ) -> std::result::Result<Vec<(u64, String)>, String> {
        self.with_state(|state| Ok(state.partition_keys(partition_id, indexes)))
    }

    /// List registered field names in `partition_id`.
    pub fn partition_field_names(
        &self,
        partition_id: &str,
    ) -> std::result::Result<Vec<String>, String> {
        self.with_state(|state| Ok(state.partition_field_names(partition_id)))
    }

    /// Fetch field schemas for `field_names` scoped to `indexes` (or active rows if `None`).
    pub fn partition_field_schema(
        &self,
        partition_id: &str,
        field_names: &[String],
        indexes: Option<&[u64]>,
    ) -> std::result::Result<Vec<FieldSchemaView>, String> {
        self.with_state(|state| {
            Ok(state.partition_field_schema(partition_id, field_names, indexes))
        })
    }
}
