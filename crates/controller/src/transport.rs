// Copyright 2026 Huawei Technologies Co., Ltd.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use std::any::Any;
use std::ffi::c_void;
use std::hint;
use std::io;
use std::net::IpAddr;
use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::Result;
use crate::engine::lock_state;
use crate::log::{log_debug, log_error, log_info, log_warn};
use crate::sampler::{SamplerBackend, SamplerSlot, active_sampler};
use crate::state::{ControllerState, parse_fetch_request};
use crate::wire::{self, BatchMeta, Body, Reply, Request};

const BATCH_DRAIN_LIMIT: usize = 256;
// Spin briefly before sleeping in zmq::poll so back-to-back ping-pong RPCs avoid kernel wakeups.
const IDLE_SPIN_WINDOW: Duration = Duration::from_micros(100);
const DEFAULT_ZMQ_MAX_SOCKETS: i32 = 4096;

struct Routed {
    route: Vec<u8>,
    data: Vec<Vec<u8>>,
}

struct ZmqContext(*mut c_void);

// SAFETY: libzmq contexts (`zmq_ctx_t`) are thread-safe across threads.
unsafe impl Send for ZmqContext {}
unsafe impl Sync for ZmqContext {}

impl ZmqContext {
    fn new_with_socket_budget() -> Result<(Self, usize)> {
        let raw = unsafe { zmq_sys::zmq_ctx_new() };
        if raw.is_null() {
            return Err(zmq::Error::from_raw(unsafe { zmq_sys::zmq_errno() }).into());
        }
        let context = Self(raw);
        let limit = unsafe { zmq_sys::zmq_ctx_get(context.0, zmq_sys::ZMQ_SOCKET_LIMIT as i32) };
        if limit < 0 {
            return Err(zmq::Error::from_raw(unsafe { zmq_sys::zmq_errno() }).into());
        }
        let target = configured_max_sockets()?.min(limit);
        if unsafe { zmq_sys::zmq_ctx_set(context.0, zmq_sys::ZMQ_MAX_SOCKETS as i32, target) } != 0
        {
            return Err(zmq::Error::from_raw(unsafe { zmq_sys::zmq_errno() }).into());
        }
        let actual = unsafe { zmq_sys::zmq_ctx_get(context.0, zmq_sys::ZMQ_MAX_SOCKETS as i32) };
        if actual < 0 {
            return Err(zmq::Error::from_raw(unsafe { zmq_sys::zmq_errno() }).into());
        }
        Ok((context, actual as usize))
    }

    fn router_socket(&self) -> std::result::Result<zmq::Socket, zmq::Error> {
        let sock = unsafe { zmq_sys::zmq_socket(self.0, zmq_sys::ZMQ_ROUTER as i32) };
        if sock.is_null() {
            return Err(zmq::Error::from_raw(unsafe { zmq_sys::zmq_errno() }));
        }
        // SAFETY: `sock` was freshly created on `self.0` and is closed before `_context` drops.
        Ok(unsafe { zmq::Socket::from_raw(sock) })
    }
}

impl Drop for ZmqContext {
    fn drop(&mut self) {
        if !self.0.is_null() {
            loop {
                let rc = unsafe { zmq_sys::zmq_ctx_term(self.0) };
                if rc == 0
                    || zmq::Error::from_raw(unsafe { zmq_sys::zmq_errno() }) != zmq::Error::EINTR
                {
                    break;
                }
            }
        }
    }
}

// Field order is load-bearing: `handshake` and `request` must drop before `_context` terminates.
pub(crate) struct Sockets {
    handshake: zmq::Socket,
    request: zmq::Socket,
    _context: ZmqContext,
    ports: (u16, u16),
    max_sockets: usize,
}

impl Sockets {
    pub(crate) fn bind(ip: IpAddr) -> Result<Self> {
        let (context, max_sockets) = ZmqContext::new_with_socket_budget()?;
        let (handshake, handshake_port) = bind_router(&context, ip)?;
        let (request, request_port) = bind_router(&context, ip)?;
        Ok(Self {
            handshake,
            request,
            _context: context,
            ports: (handshake_port, request_port),
            max_sockets,
        })
    }

    pub(crate) fn ports(&self) -> (u16, u16) {
        self.ports
    }

    #[cfg(test)]
    pub(crate) fn max_sockets(&self) -> usize {
        self.max_sockets
    }

    pub(crate) fn run(
        self,
        stopping: &AtomicBool,
        controller_id: &str,
        state: &Mutex<ControllerState>,
        sampler: &SamplerSlot,
        metrics_enabled: &AtomicBool,
    ) -> Result<()> {
        log_info!(
            controller_id,
            "started ZMQ worker (ports={:?}, max_sockets={})",
            self.ports,
            self.max_sockets
        );
        let mut idle_since: Option<Instant> = None;
        while !stopping.load(Ordering::Acquire) {
            let mut progressed = false;
            for _ in 0..BATCH_DRAIN_LIMIT {
                if stopping.load(Ordering::Acquire) {
                    break;
                }
                let Some(message) = receive(&self.handshake, controller_id)? else {
                    break;
                };
                progressed = true;
                match wire::handshake(&message.data).encode(controller_id) {
                    Ok(reply) => send(&self.handshake, &message.route, &reply, controller_id),
                    Err(error) => log_error!(controller_id, "handshake encode error: {error}"),
                }
            }
            for _ in 0..BATCH_DRAIN_LIMIT {
                if stopping.load(Ordering::Acquire) {
                    break;
                }
                let Some(request) = receive(&self.request, controller_id)? else {
                    break;
                };
                progressed = true;
                let reply = dispatch(
                    controller_id,
                    state,
                    sampler,
                    metrics_enabled,
                    &request.data,
                );
                let receiver = reply.receiver.clone();
                let encoded = reply.encode(controller_id).or_else(|error| {
                    log_error!(controller_id, "reply encode error: {error}");
                    Reply::error(receiver, error.to_string()).encode(controller_id)
                });
                match encoded {
                    Ok(frame) => send(&self.request, &request.route, &frame, controller_id),
                    Err(error) => log_error!(controller_id, "fallback reply encode error: {error}"),
                }
            }
            if progressed {
                idle_since = None;
                continue;
            }
            if idle_since.get_or_insert_with(Instant::now).elapsed() < IDLE_SPIN_WINDOW {
                hint::spin_loop();
                continue;
            }
            let mut items = [
                self.handshake.as_poll_item(zmq::POLLIN),
                self.request.as_poll_item(zmq::POLLIN),
            ];
            match zmq::poll(&mut items, 50) {
                Ok(0) | Err(zmq::Error::EINTR) => {}
                Ok(_) => idle_since = None,
                Err(zmq::Error::ETERM) => break,
                Err(error) => log_warn!(controller_id, "ZMQ poll error: {error}"),
            }
        }
        log_info!(controller_id, "stopped ZMQ worker");
        Ok(())
    }
}

// Decode and encode MessagePack frames outside the state mutex so the critical section only covers
// fast in-memory state transitions, and isolate unexpected panics so callers receive REQUEST_ERROR.
pub(crate) fn dispatch(
    controller_id: &str,
    state: &Mutex<ControllerState>,
    sampler: &SamplerSlot,
    metrics_enabled: &AtomicBool,
    frames: &[Vec<u8>],
) -> Reply {
    let request = match wire::decode(frames) {
        Ok(request) => request,
        Err(error) => {
            log_error!(controller_id, "undecodable request: {error}");
            return Reply::error(None, format!("undecodable request: {error}"));
        }
    };
    let sender_id = request.sender_id.clone();
    let request_type = request.request_type.clone();
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        execute_request(state, sampler, metrics_enabled, &request, frames)
    }));
    match outcome {
        Ok(Ok((kind, body))) => Reply {
            receiver: Some(sender_id),
            kind,
            body,
        },
        Ok(Err(error)) => {
            if error.contains("Traceback (most recent call last):") {
                log_error!(
                    controller_id,
                    "request_type={request_type} from sender={sender_id} failed:\n{error}"
                );
            } else {
                log_debug!(
                    controller_id,
                    "request_type={request_type} from sender={sender_id} failed: {error}"
                );
            }
            Reply::error(Some(sender_id), format!("{request_type} failed: {error}"))
        }
        Err(payload) => {
            let detail = panic_message(payload.as_ref());
            log_error!(
                controller_id,
                "request_type={request_type} from sender={sender_id} panicked: {detail}"
            );
            Reply::error(
                Some(sender_id),
                format!("{request_type} panicked: {detail}"),
            )
        }
    }
}

fn execute_request(
    state: &Mutex<ControllerState>,
    sampler_slot: &SamplerSlot,
    metrics_enabled: &AtomicBool,
    request: &Request,
    raw_frames: &[Vec<u8>],
) -> std::result::Result<(&'static str, Body), String> {
    let custom_sampler = active_sampler(sampler_slot);
    match request.request_type.as_str() {
        "SAVE_CONTROLLER_CHECKPOINT" => {
            let path = wire::text(&request.body, "path")?;
            ControllerState::save_checkpoint_unlocked(state, custom_sampler.as_deref(), path)?;
            Ok((
                "SAVE_CONTROLLER_CHECKPOINT_RESPONSE",
                Body::Fields(vec![("success".into(), true.into())]),
            ))
        }
        "LOAD_CONTROLLER_CHECKPOINT" => {
            let path = wire::text(&request.body, "path")?;
            ControllerState::load_checkpoint_unlocked(state, custom_sampler.as_deref(), path)?;
            Ok((
                "LOAD_CONTROLLER_CHECKPOINT_RESPONSE",
                Body::Fields(vec![("success".into(), true.into())]),
            ))
        }
        "GET_META" | "FINISH_CLEAR" if custom_sampler.is_some() => {
            let sampler = custom_sampler.as_deref().expect("checked is_some");
            execute_with_custom_sampler(state, sampler, metrics_enabled, request, raw_frames)
        }
        _ => lock_state(state)?.execute(request),
    }
}

fn execute_with_custom_sampler(
    state: &Mutex<ControllerState>,
    sampler: &dyn SamplerBackend,
    metrics_enabled: &AtomicBool,
    request: &Request,
    raw_frames: &[Vec<u8>],
) -> std::result::Result<(&'static str, Body), String> {
    let started = metrics_enabled.load(Ordering::Relaxed).then(Instant::now);
    let result = match request.request_type.as_str() {
        "GET_META" => match parse_fetch_request(&request.body) {
            Ok(Some(args)) => execute_custom_fetch(state, sampler, &args, raw_frames),
            Ok(None) => lock_state(state)?.apply(request),
            Err(err) => Err(err),
        },
        "FINISH_CLEAR" => {
            let (reply, partition) = lock_state(state)?.finish_clear(&request.body)?;
            if let Some(name) = partition {
                sampler.clear_cache(&name)?;
            }
            Ok(("FINISH_CLEAR_RESPONSE", reply))
        }
        _ => unreachable!(),
    };
    if let Some(started) = started
        && let Ok(mut guard) = lock_state(state)
    {
        guard.record_metric(
            request,
            result.as_ref().ok().map(|(_, body)| body),
            started.elapsed(),
        );
    }
    result
}

fn execute_custom_fetch(
    state: &Mutex<ControllerState>,
    sampler: &dyn SamplerBackend,
    args: &crate::state::FetchRequestArgs<'_>,
    raw_frames: &[Vec<u8>],
) -> std::result::Result<(&'static str, Body), String> {
    let ready_indexes =
        lock_state(state)?.prepare_custom_fetch(args.partition_id, &args.fields, args.task_name);
    let Some(ready_indexes) = ready_indexes else {
        return Ok((
            "GET_META_RESPONSE",
            Body::Metadata(BatchMeta::default(), Vec::new()),
        ));
    };

    let outcome = sampler.sample(
        args.partition_id,
        args.task_name,
        &ready_indexes,
        args.batch_size,
        args.sampling_config,
        raw_frames,
    )?;
    if outcome.sampled.is_empty() {
        return Ok((
            "GET_META_RESPONSE",
            Body::Metadata(BatchMeta::default(), Vec::new()),
        ));
    }

    let metadata = lock_state(state)?.finish_custom_fetch(
        args.partition_id,
        &args.fields,
        args.task_name,
        &outcome.sampled,
        &outcome.consumed,
    )?;
    Ok(("GET_META_RESPONSE", Body::Metadata(metadata, Vec::new())))
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        msg
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.as_str()
    } else {
        "unknown internal panic"
    }
}

fn configured_max_sockets() -> Result<i32> {
    match std::env::var("TQ_CONTROLLER_ZMQ_MAX_SOCKETS") {
        Ok(raw) if !raw.is_empty() => {
            let parsed: i32 = raw.parse().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "TQ_CONTROLLER_ZMQ_MAX_SOCKETS must be a positive integer, got {raw:?}"
                    ),
                )
            })?;
            if parsed < 1 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("TQ_CONTROLLER_ZMQ_MAX_SOCKETS must be at least 1, got {parsed}"),
                )
                .into());
            }
            Ok(parsed)
        }
        _ => Ok(DEFAULT_ZMQ_MAX_SOCKETS),
    }
}

fn receive(socket: &zmq::Socket, controller_id: &str) -> Result<Option<Routed>> {
    loop {
        let frames = match socket.recv_multipart(zmq::DONTWAIT) {
            Ok(frames) => frames,
            Err(zmq::Error::EAGAIN | zmq::Error::EINTR) => return Ok(None),
            Err(zmq::Error::ETERM) => return Err(zmq::Error::ETERM.into()),
            Err(error) => {
                log_error!(controller_id, "ZMQ receive error: {error}");
                return Ok(None);
            }
        };
        let mut frames = frames.into_iter();
        if let Some(route) = frames.next() {
            return Ok(Some(Routed {
                route,
                data: frames.collect(),
            }));
        }
    }
}

fn send(socket: &zmq::Socket, route: &[u8], frame: &[u8], controller_id: &str) {
    if let Err(error) = socket.send_multipart([route, frame], 0) {
        log_error!(controller_id, "ZMQ send error: {error}");
    }
}

fn bind_router(context: &ZmqContext, ip: IpAddr) -> Result<(zmq::Socket, u16)> {
    let socket = context.router_socket()?;
    socket.set_linger(0)?;
    socket.set_rcvhwm(0)?;
    socket.set_sndhwm(0)?;
    socket.set_sndtimeo(50)?;
    let endpoint = if ip.is_ipv6() {
        socket.set_ipv6(true)?;
        format!("tcp://[{ip}]:*")
    } else {
        format!("tcp://{ip}:*")
    };
    socket.bind(&endpoint)?;
    let bound = socket
        .get_last_endpoint()?
        .map_err(|_| io::Error::other("ZeroMQ returned a non-UTF-8 endpoint"))?;
    let (_, port) = bound
        .rsplit_once(':')
        .ok_or_else(|| io::Error::other("ZeroMQ did not report a bound port"))?;
    Ok((socket, port.parse()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmpv::Value;
    use std::net::{IpAddr, Ipv4Addr};

    fn request_frame(request_type: &str, sender_id: &str, body: Value) -> Vec<u8> {
        let mut buf = Vec::new();
        rmpv::encode::write_value(
            &mut buf,
            &Value::Map(vec![
                ("request_id".into(), "req00001".into()),
                ("sender_id".into(), sender_id.into()),
                ("receiver_id".into(), Value::Nil),
                ("request_type".into(), request_type.into()),
                ("timestamp".into(), 1.5_f64.into()),
                ("body".into(), body),
            ]),
        )
        .unwrap();
        buf
    }

    #[test]
    fn sockets_raise_max_sockets_above_libzmq_default() {
        let sockets = Sockets::bind(IpAddr::V4(Ipv4Addr::LOCALHOST)).unwrap();
        assert!(sockets.max_sockets() > 1023);
        assert_eq!(sockets.max_sockets(), DEFAULT_ZMQ_MAX_SOCKETS as usize);
    }

    #[test]
    fn routers_answer_dealers_until_stopped() {
        struct StopOnDrop<'a>(&'a AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        fn round_trip(port: u16, identity: &[u8], request: &[u8]) -> String {
            let context = zmq::Context::new();
            let dealer = context.socket(zmq::DEALER).unwrap();
            dealer.set_linger(0).unwrap();
            dealer.set_identity(identity).unwrap();
            dealer.set_rcvtimeo(5_000).unwrap();
            dealer.set_sndtimeo(5_000).unwrap();
            dealer.connect(&format!("tcp://127.0.0.1:{port}")).unwrap();
            dealer.send(request, 0).unwrap();
            let reply = dealer.recv_multipart(0).unwrap();
            assert_eq!(reply.len(), 1, "DEALER sees the reply without the route");
            let value = rmpv::decode::read_value(&mut &reply[0][..]).unwrap();
            let fields = value.as_map().unwrap();
            wire::text(fields, "request_type").unwrap().to_owned()
        }

        let sockets = Sockets::bind(IpAddr::V4(Ipv4Addr::LOCALHOST)).unwrap();
        let (handshake_port, request_port) = sockets.ports();
        let stopping = AtomicBool::new(false);
        let state = Mutex::new(ControllerState::new(1, 1));
        let sampler: SamplerSlot = std::sync::RwLock::new(None);
        let metrics_enabled = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let worker = scope
                .spawn(|| sockets.run(&stopping, "ctrl-test", &state, &sampler, &metrics_enabled));
            let _stop_guard = StopOnDrop(&stopping);

            let handshake = request_frame("HANDSHAKE", "storage-1", Value::Map(vec![]));
            let list = request_frame("GET_LIST_PARTITIONS", "client-1", Value::Map(vec![]));
            let handshake_reply = round_trip(handshake_port, b"storage-1", &handshake);
            let list_reply = round_trip(request_port, b"client-1", &list);

            let stop_started = Instant::now();
            stopping.store(true, Ordering::Release);
            worker.join().unwrap().unwrap();

            assert!(stop_started.elapsed() < Duration::from_secs(2));
            assert_eq!(handshake_reply, "HANDSHAKE_ACK");
            assert_eq!(list_reply, "LIST_PARTITIONS_RESPONSE");
        });
    }

    #[test]
    fn dispatch_recovers_from_poisoned_mutex_and_returns_request_error() {
        let state = Mutex::new(ControllerState::new(1, 1));
        let _ = panic::catch_unwind(AssertUnwindSafe(|| {
            let _guard = state.lock().unwrap();
            panic!("simulated invariant failure");
        }));
        assert!(state.is_poisoned());

        let frame = request_frame("GET_LIST_PARTITIONS", "client-1", Value::Map(vec![]));
        let sampler = std::sync::RwLock::new(None);
        let metrics_enabled = AtomicBool::new(false);
        let reply = dispatch("ctrl-test", &state, &sampler, &metrics_enabled, &[frame]);
        assert_eq!(reply.kind, "REQUEST_ERROR");
        assert_eq!(reply.receiver.as_deref(), Some("client-1"));
        let Body::Fields(fields) = reply.body else {
            panic!("expected fields");
        };
        let message = wire::text(&fields, "message").unwrap();
        assert!(message.contains("poisoned"));
    }

    #[test]
    fn custom_sampler_backend_handles_replacement_cache_clear_and_checkpoint() {
        use crate::sampler::{MapEntries, SampleOutcome, SamplerBackend};
        use std::sync::Arc;

        #[derive(Default)]
        struct MockSampler {
            cleared: Mutex<Vec<String>>,
            saved: Mutex<Vec<u8>>,
        }

        impl SamplerBackend for MockSampler {
            fn sample(
                &self,
                _partition_id: &str,
                task_name: &str,
                ready_indexes: &[u64],
                batch_size: usize,
                _sampling_config: Option<&MapEntries>,
                _raw_frames: &[Vec<u8>],
            ) -> std::result::Result<SampleOutcome, String> {
                if task_name == "bad_index" {
                    return Ok(SampleOutcome {
                        sampled: vec![999],
                        consumed: vec![999],
                    });
                }
                if task_name == "unready_index" {
                    return Ok(SampleOutcome {
                        sampled: vec![3],
                        consumed: vec![3],
                    });
                }
                if task_name == "cached_task" {
                    return Ok(SampleOutcome {
                        sampled: vec![0, 1],
                        consumed: Vec::new(),
                    });
                }
                if ready_indexes.len() < batch_size {
                    return Ok(SampleOutcome::default());
                }
                // Reverse selection with replacement (`consumed = []`).
                let sampled: Vec<u64> = ready_indexes
                    .iter()
                    .rev()
                    .take(batch_size)
                    .copied()
                    .collect();
                Ok(SampleOutcome {
                    sampled,
                    consumed: Vec::new(),
                })
            }

            fn clear_cache(&self, partition_id: &str) -> std::result::Result<(), String> {
                if partition_id == "fail_clear" {
                    return Err("clear_cache boom".into());
                }
                self.cleared.lock().unwrap().push(partition_id.to_owned());
                Ok(())
            }

            fn save_checkpoint(&self) -> std::result::Result<Vec<u8>, String> {
                Ok(b"mock-sampler-ckpt".to_vec())
            }

            fn load_checkpoint(&self, state: Option<&[u8]>) -> std::result::Result<(), String> {
                *self.saved.lock().unwrap() = state.unwrap_or_default().to_vec();
                Ok(())
            }
        }

        let state = Mutex::new(ControllerState::new(1, 1));
        state.lock().unwrap().enable_metrics(vec![1.0]);
        let metrics_enabled = AtomicBool::new(true);
        let mock = Arc::new(MockSampler::default());
        let sampler: SamplerSlot = std::sync::RwLock::new(Some(mock.clone()));

        let insert = request_frame(
            "GET_META",
            "c1",
            Value::Map(vec![
                ("partition_id".into(), "p0".into()),
                ("data_fields".into(), Value::Array(vec!["x".into()])),
                ("batch_size".into(), 4.into()),
                ("mode".into(), "insert".into()),
            ]),
        );
        assert_eq!(
            dispatch("ctrl", &state, &sampler, &metrics_enabled, &[insert]).kind,
            "GET_META_RESPONSE"
        );

        let notify = request_frame(
            "NOTIFY_DATA_UPDATE",
            "s1",
            Value::Map(vec![
                ("partition_id".into(), "p0".into()),
                (
                    "global_indexes".into(),
                    Value::Array(vec![0.into(), 1.into(), 2.into()]),
                ),
                (
                    "field_schema".into(),
                    Value::Map(vec![(
                        "x".into(),
                        Value::Map(vec![
                            ("dtype".into(), "int64".into()),
                            ("shape".into(), Value::Array(vec![1.into()])),
                        ]),
                    )]),
                ),
            ]),
        );
        assert_eq!(
            dispatch("ctrl", &state, &sampler, &metrics_enabled, &[notify]).kind,
            "NOTIFY_DATA_UPDATE_ACK"
        );

        let fetch = request_frame(
            "GET_META",
            "c1",
            Value::Map(vec![
                ("partition_id".into(), "p0".into()),
                ("data_fields".into(), Value::Array(vec!["x".into()])),
                ("batch_size".into(), 2.into()),
                ("mode".into(), "fetch".into()),
                ("task_name".into(), "replace_task".into()),
            ]),
        );
        let reply1 = dispatch(
            "ctrl",
            &state,
            &sampler,
            &metrics_enabled,
            std::slice::from_ref(&fetch),
        );
        let Body::Metadata(meta1, _) = reply1.body else {
            panic!("expected metadata");
        };
        assert_eq!(meta1.indexes, vec![2, 1]);

        // Because `consumed` was empty, a second fetch still sees `[0, 1, 2]`.
        let reply2 = dispatch("ctrl", &state, &sampler, &metrics_enabled, &[fetch]);
        let Body::Metadata(meta2, _) = reply2.body else {
            panic!("expected metadata");
        };
        assert_eq!(meta2.indexes, vec![2, 1]);

        // Cached task proceeds even when `batch_size > ready_indexes.len()`.
        let cached_fetch = request_frame(
            "GET_META",
            "c1",
            Value::Map(vec![
                ("partition_id".into(), "p0".into()),
                ("data_fields".into(), Value::Array(vec!["x".into()])),
                ("batch_size".into(), 8.into()),
                ("mode".into(), "fetch".into()),
                ("task_name".into(), "cached_task".into()),
            ]),
        );
        let cached_reply = dispatch("ctrl", &state, &sampler, &metrics_enabled, &[cached_fetch]);
        let Body::Metadata(cached_meta, _) = cached_reply.body else {
            panic!("expected metadata");
        };
        assert_eq!(cached_meta.indexes, vec![0, 1]);

        // Out-of-range index from buggy sampler fails cleanly with REQUEST_ERROR.
        let bad_fetch = request_frame(
            "GET_META",
            "c1",
            Value::Map(vec![
                ("partition_id".into(), "p0".into()),
                ("data_fields".into(), Value::Array(vec!["x".into()])),
                ("batch_size".into(), 1.into()),
                ("mode".into(), "fetch".into()),
                ("task_name".into(), "bad_index".into()),
            ]),
        );
        assert_eq!(
            dispatch("ctrl", &state, &sampler, &metrics_enabled, &[bad_fetch]).kind,
            "REQUEST_ERROR"
        );

        // Active but unready row (`global_index = 3`) from buggy sampler fails with REQUEST_ERROR.
        let unready_fetch = request_frame(
            "GET_META",
            "c1",
            Value::Map(vec![
                ("partition_id".into(), "p0".into()),
                ("data_fields".into(), Value::Array(vec!["x".into()])),
                ("batch_size".into(), 1.into()),
                ("mode".into(), "fetch".into()),
                ("task_name".into(), "unready_index".into()),
            ]),
        );
        assert_eq!(
            dispatch("ctrl", &state, &sampler, &metrics_enabled, &[unready_fetch]).kind,
            "REQUEST_ERROR"
        );

        let snap = state.lock().unwrap().metrics_snapshot();
        let reqs = wire::field(&snap, "requests").unwrap().as_map().unwrap();
        let gm = wire::field(reqs, "GET_META").unwrap().as_map().unwrap();
        assert_eq!(wire::field(gm, "errors").unwrap().as_u64(), Some(2));
        assert_eq!(wire::field(gm, "count").unwrap().as_u64(), Some(6));

        // Save & load checkpoint roundtrips sampler state bytes.
        let ckpt_path =
            std::env::temp_dir().join(format!("tq_sampler_ckpt_{}.msgpack", std::process::id()));
        let path_str = ckpt_path.to_str().unwrap().to_owned();
        let save = request_frame(
            "SAVE_CONTROLLER_CHECKPOINT",
            "c1",
            Value::Map(vec![("path".into(), path_str.as_str().into())]),
        );
        assert_eq!(
            dispatch("ctrl", &state, &sampler, &metrics_enabled, &[save]).kind,
            "SAVE_CONTROLLER_CHECKPOINT_RESPONSE"
        );

        let mark = request_frame(
            "MARK_CLEARING",
            "c1",
            Value::Map(vec![("partition_id".into(), "p0".into())]),
        );
        let reply = dispatch("ctrl", &state, &sampler, &metrics_enabled, &[mark]);
        let Body::MetadataList(_, extra) = reply.body else {
            panic!("expected marked rows")
        };
        let clear = request_frame(
            "FINISH_CLEAR",
            "c1",
            Value::Map(vec![(
                "clear_id".into(),
                wire::field(&extra, "clear_id").unwrap().clone(),
            )]),
        );
        let frames = [clear];
        for expected in [4, 0] {
            let reply = dispatch("ctrl", &state, &sampler, &metrics_enabled, &frames);
            assert_eq!(reply.kind, "FINISH_CLEAR_RESPONSE");
            let Body::Fields(fields) = reply.body else {
                panic!("expected completion")
            };
            assert_eq!(
                wire::field(&fields, "cleared_samples"),
                Some(&expected.into())
            );
        }
        assert_eq!(*mock.cleared.lock().unwrap(), vec!["p0".to_owned()]);

        let load = request_frame(
            "LOAD_CONTROLLER_CHECKPOINT",
            "c1",
            Value::Map(vec![("path".into(), path_str.as_str().into())]),
        );
        assert_eq!(
            dispatch("ctrl", &state, &sampler, &metrics_enabled, &[load]).kind,
            "LOAD_CONTROLLER_CHECKPOINT_RESPONSE"
        );
        assert_eq!(*mock.saved.lock().unwrap(), b"mock-sampler-ckpt");
        let _ = std::fs::remove_file(ckpt_path);
    }
}
