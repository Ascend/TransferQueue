// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyList, PyString, PyTracebackMethods};
use tq_controller::rmpv::{self, Value};
use tq_controller::{
    FieldSchemaView, MapEntries, SampleOutcome, SamplerBackend, StateReader, contains_ext,
};

/// Lightweight read-only view of a partition passed as `partition=` to Python `BaseSampler.sample`.
///
/// Queries acquire the Rust state mutex only for the requested sample slice via `py.detach`,
/// avoiding full-partition snapshot copies and sparse status tensor allocations on the hot path.
#[pyclass(module = "transfer_queue._controller_engine")]
pub struct PartitionMetaView {
    partition_id: String,
    reader: StateReader,
}

#[pymethods]
impl PartitionMetaView {
    #[getter]
    fn partition_id(&self) -> &str {
        &self.partition_id
    }

    /// Return per-sample custom metadata tags for `global_indexes` (or all active rows if `None`).
    ///
    /// Treat returned dictionaries and any nested containers as read-only across controller
    /// backends; do not mutate them in place inside `BaseSampler.sample`.
    #[pyo3(signature = (global_indexes=None))]
    fn get_custom_meta<'py>(
        &self,
        py: Python<'py>,
        global_indexes: Option<Vec<u64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let entries = py
            .detach(|| {
                self.reader
                    .partition_custom_meta(&self.partition_id, global_indexes.as_deref())
            })
            .map_err(PyRuntimeError::new_err)?;
        let out = PyDict::new(py);
        for (index, raw) in entries {
            let mut slice = raw.as_ref();
            let value = rmpv::decode::read_value(&mut slice)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            out.set_item(index, value_to_py(py, &value)?)?;
        }
        Ok(out)
    }

    #[pyo3(signature = (global_indexes=None))]
    fn get_keys<'py>(
        &self,
        py: Python<'py>,
        global_indexes: Option<Vec<u64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let entries = py
            .detach(|| {
                self.reader
                    .partition_keys(&self.partition_id, global_indexes.as_deref())
            })
            .map_err(PyRuntimeError::new_err)?;
        let out = PyDict::new(py);
        for (index, key) in entries {
            out.set_item(index, key)?;
        }
        Ok(out)
    }

    fn get_field_names(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        py.detach(|| self.reader.partition_field_names(&self.partition_id))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (field_names, batch_global_indexes=None))]
    fn get_field_schema<'py>(
        &self,
        py: Python<'py>,
        field_names: Vec<String>,
        batch_global_indexes: Option<Vec<u64>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let schemas = py
            .detach(|| {
                self.reader.partition_field_schema(
                    &self.partition_id,
                    &field_names,
                    batch_global_indexes.as_deref(),
                )
            })
            .map_err(PyRuntimeError::new_err)?;
        let raw_fields = PyDict::new(py);
        for FieldSchemaView {
            name,
            dtype,
            shape,
            is_nested,
            is_non_tensor,
            per_sample_shapes,
        } in schemas
        {
            let entry = PyDict::new(py);
            entry.set_item("dtype", dtype)?;
            entry.set_item("shape", shape)?;
            entry.set_item("is_nested", is_nested)?;
            entry.set_item("is_non_tensor", is_non_tensor)?;
            if let Some(sample_shapes) = per_sample_shapes {
                entry.set_item("per_sample_shapes", sample_shapes)?;
            }
            raw_fields.set_item(name, entry)?;
        }
        py.import("transfer_queue.utils.serial_utils")?
            .call_method1("decode_field_schema", (raw_fields,))
    }

    fn __repr__(&self) -> String {
        format!("PartitionMetaView(partition_id={:?})", self.partition_id)
    }
}

pub(crate) struct PySamplerBackend {
    sampler: Py<PyAny>,
    reader: StateReader,
}

impl PySamplerBackend {
    pub(crate) fn new(sampler: Py<PyAny>, reader: StateReader) -> Self {
        Self { sampler, reader }
    }
}

impl SamplerBackend for PySamplerBackend {
    fn sample(
        &self,
        partition_id: &str,
        task_name: &str,
        ready_indexes: &[u64],
        batch_size: usize,
        sampling_config: Option<&MapEntries>,
        raw_frames: &[Vec<u8>],
    ) -> Result<SampleOutcome, String> {
        Python::attach(|py| -> PyResult<SampleOutcome> {
            let sampler = self.sampler.bind(py);
            let cfg = decode_sampling_config(py, sampling_config, raw_frames)?;
            if ready_indexes.len() < batch_size {
                let cached = sampler
                    .call_method1("has_cached_result", (partition_id, task_name, cfg.as_ref()))?
                    .extract::<bool>()?;
                if !cached {
                    return Ok(SampleOutcome::default());
                }
            }

            let ready_list = PyList::new(py, ready_indexes)?;
            let kwargs = match cfg {
                Some(dict) => dict,
                None => PyDict::new(py),
            };
            kwargs.set_item("partition_id", partition_id)?;
            kwargs.set_item("task_name", task_name)?;
            let view = Py::new(
                py,
                PartitionMetaView {
                    partition_id: partition_id.to_owned(),
                    reader: self.reader.clone(),
                },
            )?;
            kwargs.set_item("partition", view)?;

            let result = sampler.call((ready_list, batch_size), Some(&kwargs))?;
            extract_sample_outcome(&result)
        })
        .map_err(format_py_err)
    }

    fn clear_cache(&self, partition_id: &str) -> Result<(), String> {
        Python::attach(|py| -> PyResult<()> {
            self.sampler
                .bind(py)
                .call_method1("clear_cache", (partition_id,))?;
            Ok(())
        })
        .map_err(format_py_err)
    }

    fn save_checkpoint(&self) -> Result<Vec<u8>, String> {
        Python::attach(|py| -> PyResult<Vec<u8>> {
            let state = self.sampler.bind(py).call_method0("save_checkpoint")?;
            if !state.is_instance_of::<PyDict>() {
                return Err(PyValueError::new_err(
                    "sampler.save_checkpoint() must return a dict",
                ));
            }
            let pickle = py.import("pickle")?;
            let protocol = pickle.getattr("HIGHEST_PROTOCOL")?;
            pickle
                .call_method1("dumps", (state, protocol))?
                .extract::<Vec<u8>>()
        })
        .map_err(format_py_err)
    }

    fn load_checkpoint(&self, state: Option<&[u8]>) -> Result<(), String> {
        let Some(bytes) = state else {
            return Ok(());
        };
        Python::attach(|py| -> PyResult<()> {
            let loaded = decode_sampler_state(py, bytes)?;
            self.sampler
                .bind(py)
                .call_method1("load_checkpoint", (loaded,))?;
            Ok(())
        })
        .map_err(format_py_err)
    }
}

pub(crate) fn decode_sampler_state<'py>(
    py: Python<'py>,
    bytes: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    let loaded = py
        .import("pickle")?
        .call_method1("loads", (PyBytes::new(py, bytes),))?;
    if !loaded.is_instance_of::<PyDict>() {
        return Err(PyValueError::new_err(
            "controller checkpoint has an invalid sampler state",
        ));
    }
    Ok(loaded)
}

fn extract_index_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
    for item in obj.try_iter()? {
        let raw = item?.extract::<i64>()?;
        let idx = u64::try_from(raw).map_err(|_| {
            PyValueError::new_err(format!("sampler returned negative global_index {raw}"))
        })?;
        out.push(idx);
    }
    Ok(out)
}

fn extract_sample_outcome(result: &Bound<'_, PyAny>) -> PyResult<SampleOutcome> {
    if let Ok((sampled, consumed)) = result.extract::<(Vec<u64>, Vec<u64>)>() {
        return Ok(SampleOutcome { sampled, consumed });
    }
    let mut iter = result.try_iter().map_err(|_| {
        PyValueError::new_err(
            "sampler.sample() must return a (sampled_indexes, consumed_indexes) pair",
        )
    })?;
    let Some(first) = iter.next().transpose()? else {
        return Err(PyValueError::new_err(
            "sampler.sample() must return 2 items, got 0",
        ));
    };
    let Some(second) = iter.next().transpose()? else {
        return Err(PyValueError::new_err(
            "sampler.sample() must return 2 items, got 1",
        ));
    };
    if iter.next().transpose()?.is_some() {
        return Err(PyValueError::new_err(
            "sampler.sample() must return 2 items, got more than 2",
        ));
    }
    Ok(SampleOutcome {
        sampled: extract_index_vec(&first)?,
        consumed: extract_index_vec(&second)?,
    })
}

fn decode_sampling_config<'py>(
    py: Python<'py>,
    sampling_config: Option<&MapEntries>,
    raw_frames: &[Vec<u8>],
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(entries) = sampling_config else {
        return Ok(None);
    };
    if raw_frames.len() > 1
        || entries
            .iter()
            .any(|(key, val)| contains_ext(key) || contains_ext(val))
    {
        let py_frames = PyList::new(py, raw_frames.iter().map(|frame| PyBytes::new(py, frame)))?;
        let decoded = py
            .import("transfer_queue.utils.serial_utils")?
            .call_method1("decode", (py_frames,))?;
        let cfg = decoded.get_item("body")?.get_item("sampling_config")?;
        if cfg.is_none() {
            return Ok(None);
        }
        return Ok(Some(cfg.extract::<Bound<'py, PyDict>>()?));
    }

    let dict = PyDict::new(py);
    for (key, val) in entries {
        dict.set_item(value_to_py(py, key)?, value_to_py(py, val)?)?;
    }
    Ok(Some(dict))
}

fn value_to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    match value {
        Value::Nil => Ok(py.None().into_bound(py)),
        Value::Boolean(flag) => Ok((*flag).into_pyobject(py)?.to_owned().into_any()),
        Value::Integer(int) => {
            if let Some(signed) = int.as_i64() {
                Ok(signed.into_pyobject(py)?.into_any())
            } else if let Some(unsigned) = int.as_u64() {
                Ok(unsigned.into_pyobject(py)?.into_any())
            } else {
                Err(PyValueError::new_err("integer out of 64-bit range"))
            }
        }
        Value::F32(num) => Ok(PyFloat::new(py, f64::from(*num)).into_any()),
        Value::F64(num) => Ok(PyFloat::new(py, *num).into_any()),
        Value::String(text) => match text.as_str() {
            Some(valid) => Ok(PyString::new(py, valid).into_any()),
            None => Ok(PyBytes::new(py, text.as_bytes()).into_any()),
        },
        Value::Binary(bytes) => Ok(PyBytes::new(py, bytes).into_any()),
        Value::Array(items) => {
            let converted = items
                .iter()
                .map(|item| value_to_py(py, item))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, converted)?.into_any())
        }
        Value::Map(entries) => {
            let dict = PyDict::new(py);
            for (key, val) in entries {
                dict.set_item(value_to_py(py, key)?, value_to_py(py, val)?)?;
            }
            Ok(dict.into_any())
        }
        Value::Ext(code, _) => Err(PyValueError::new_err(format!(
            "unexpected MessagePack extension {code} in metadata value"
        ))),
    }
}

fn format_py_err(error: PyErr) -> String {
    Python::attach(|py| {
        if let Some(tb) = error.traceback(py)
            && let Ok(formatted_tb) = tb.format()
        {
            return format!("{formatted_tb}{error}");
        }
        error.to_string()
    })
}
