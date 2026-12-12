// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use std::io;
use std::net::IpAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, mpsc};
use std::thread::{self, JoinHandle};

use rmpv::Value;
use tokio::sync::Notify;

use crate::Result;
use crate::sampler::{SamplerBackend, SamplerSlot, StateReader, active_sampler};
use crate::state::ControllerState;
use crate::transport::Sockets;
use crate::wire::encode_metadata_list;

pub(crate) fn lock_state(
    state: &Mutex<ControllerState>,
) -> std::result::Result<MutexGuard<'_, ControllerState>, String> {
    state
        .lock()
        .map_err(|_| "Controller state poisoned after an internal panic".to_owned())
}

pub struct ControllerEngine {
    ports: (u16, u16),
    state: Arc<Mutex<ControllerState>>,
    sampler: Arc<SamplerSlot>,
    metrics_enabled: Arc<AtomicBool>,
    stop: Arc<Notify>,
    worker: Option<JoinHandle<Result<()>>>,
}

impl ControllerEngine {
    pub fn start(
        ip: IpAddr,
        controller_id: String,
        units: usize,
        preallocate: usize,
    ) -> Result<Self> {
        if units == 0 {
            return Err(io::Error::other("Controller requires at least one storage unit").into());
        }
        let state = Arc::new(Mutex::new(ControllerState::new(units, preallocate)));
        let worker_state = Arc::clone(&state);
        let sampler: Arc<SamplerSlot> = Arc::new(RwLock::new(None));
        let worker_sampler = Arc::clone(&sampler);
        let metrics_enabled = Arc::new(AtomicBool::new(false));
        let worker_metrics = Arc::clone(&metrics_enabled);
        let stop = Arc::new(Notify::new());
        let worker_stop = Arc::clone(&stop);
        let (ready, started) = mpsc::sync_channel(1);
        let worker = thread::Builder::new()
            .name("tq-controller".into())
            .spawn(move || {
                // Requests decode and dispatch on this thread; OMQ's own IO thread does the socket I/O.
                let runtime = tokio::runtime::Builder::new_current_thread().build()?;
                runtime.block_on(async {
                    let sockets = Sockets::bind(ip).await?;
                    ready.send(sockets.ports())?;
                    sockets
                        .run(
                            &worker_stop,
                            &controller_id,
                            &worker_state,
                            &worker_sampler,
                            &worker_metrics,
                        )
                        .await
                })
            })?;
        let Ok(ports) = started.recv() else {
            join(worker)?;
            return Err(io::Error::other("Controller exited before reporting its ports").into());
        };
        Ok(Self {
            ports,
            state,
            sampler,
            metrics_enabled,
            stop,
            worker: Some(worker),
        })
    }

    pub fn state_reader(&self) -> StateReader {
        StateReader::new(&self.state)
    }

    pub fn set_sampler(&self, sampler: Option<Arc<dyn SamplerBackend>>) -> Result<()> {
        let mut guard = self
            .sampler
            .write()
            .map_err(|_| io::Error::other("Controller sampler slot poisoned"))?;
        *guard = sampler;
        Ok(())
    }

    /// Handshake port followed by the request port.
    pub fn ports(&self) -> (u16, u16) {
        self.ports
    }

    pub fn set_num_storage_units(&self, units: usize) -> Result<()> {
        self.state_guard()?
            .set_num_storage_units(units)
            .map_err(io::Error::other)
            .map_err(Into::into)
    }

    pub fn list_partitions(&self) -> Result<Vec<String>> {
        Ok(self.state_guard()?.list_partitions())
    }

    pub fn partition_snapshot(&self, name: &str) -> Result<Option<Vec<u8>>> {
        self.state_guard()?
            .partition_snapshot(name)
            .map_err(io::Error::other)
            .map_err(Into::into)
    }

    pub fn partition_index_range(&self, name: &str) -> Result<Vec<u64>> {
        Ok(self.state_guard()?.partition_index_range(name))
    }

    pub fn mark_clearing(&self, indexes: &[u64], partitions: &[String]) -> Result<Vec<u8>> {
        let batches = self
            .state_guard()?
            .mark_clearing_rows(indexes, partitions)
            .map_err(io::Error::other)?;
        let mut frame = Vec::new();
        encode_metadata_list(&mut frame, &batches)?;
        Ok(frame)
    }

    pub fn clear_meta(&self, indexes: &[u64], partitions: &[String]) -> Result<()> {
        self.state_guard()?
            .clear_meta_rows(indexes, partitions)
            .map_err(io::Error::other)
            .map_err(Into::into)
    }

    pub fn clear_partition(&self, name: &str) -> Result<()> {
        if self.state_guard()?.has_partition(name) {
            if let Some(sampler) = active_sampler(&self.sampler) {
                sampler.clear_cache(name).map_err(io::Error::other)?;
            }
            self.state_guard()?.clear_partition(name);
        }
        Ok(())
    }

    pub fn mark_unlinked_public_clearing(
        &self,
        stale_keys: Option<&[String]>,
    ) -> Result<(Vec<u8>, Vec<String>)> {
        let stale: Option<Vec<&str>> =
            stale_keys.map(|keys| keys.iter().map(String::as_str).collect());
        let (metadata, keys) = self.state_guard()?.mark_unlinked_public(stale.as_deref());
        let mut frame = Vec::new();
        metadata.encode_into(&mut frame)?;
        Ok((frame, keys))
    }

    pub fn save_checkpoint(&self, path: &str) -> Result<()> {
        let sampler = active_sampler(&self.sampler);
        ControllerState::save_checkpoint_unlocked(&self.state, sampler.as_deref(), path)
            .map_err(io::Error::other)
            .map_err(Into::into)
    }

    pub fn validate_checkpoint(path: &str, units: Option<usize>) -> Result<Option<Vec<u8>>> {
        ControllerState::read_checkpoint(path, units)
            .map(|state| state.sampler_state.map(serde_bytes::ByteBuf::into_vec))
            .map_err(io::Error::other)
            .map_err(Into::into)
    }

    pub fn load_checkpoint(&self, path: &str) -> Result<()> {
        let sampler = active_sampler(&self.sampler);
        ControllerState::load_checkpoint_unlocked(&self.state, sampler.as_deref(), path)
            .map_err(io::Error::other)
            .map_err(Into::into)
    }

    pub fn enable_metrics(&self, buckets: Vec<f64>) -> Result<()> {
        self.state_guard()?.enable_metrics(buckets);
        self.metrics_enabled.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub fn metrics_snapshot(&self) -> Result<Vec<u8>> {
        let snapshot = Value::Map(self.state_guard()?.metrics_snapshot());
        let mut frame = Vec::new();
        rmpv::encode::write_value(&mut frame, &snapshot)?;
        Ok(frame)
    }

    pub fn close(&mut self) -> Result<()> {
        if let Some(worker) = self.worker.take() {
            // A stored permit wakes the worker even if it is busy dispatching right now.
            self.stop.notify_one();
            join(worker)?;
        }
        Ok(())
    }

    fn state_guard(&self) -> Result<MutexGuard<'_, ControllerState>> {
        lock_state(&self.state)
            .map_err(io::Error::other)
            .map_err(Into::into)
    }
}

impl Drop for ControllerEngine {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn join(worker: JoinHandle<Result<()>>) -> Result<()> {
    worker
        .join()
        .map_err(|_| io::Error::other("Controller worker panicked"))?
}
