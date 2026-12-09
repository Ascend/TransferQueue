// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

//! Native metadata request engine for TransferQueue.

mod engine;
mod log;
pub mod sampler;
mod state;
mod transport;
mod wire;

pub use engine::ControllerEngine;
pub use rmpv;
pub use sampler::{FieldSchemaView, MapEntries, SampleOutcome, SamplerBackend, StateReader};
pub use wire::contains_ext;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
