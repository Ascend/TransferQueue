// Copyright 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Copyright 2026 The TransferQueue Team
// SPDX-License-Identifier: Apache-2.0

use std::any::Any;
use std::io;
use std::net::{IpAddr, SocketAddr};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use omq_tokio::{Context, Endpoint, Message, Options, Socket, SocketType};
use tokio::sync::Notify;

use crate::Result;
use crate::engine::lock_state;
use crate::log::{log_debug, log_error, log_info};
use crate::sampler::{SamplerBackend, SamplerSlot, active_sampler};
use crate::state::{ControllerState, parse_fetch_request};
use crate::wire::{self, BatchMeta, Body, Reply, Request};

struct Routed {
    route: Vec<u8>,
    data: Vec<Vec<u8>>,
}

pub(crate) struct Sockets {
    handshake: Socket,
    request: Socket,
    // Owns the IO thread that drives both sockets.
    _context: Context,
    ports: (u16, u16),
}

impl Sockets {
    pub(crate) async fn bind(ip: IpAddr) -> Result<Self> {
        let context = Context::new();
        let (handshake, handshake_port) = bind_router(&context, ip).await?;
        let (request, request_port) = bind_router(&context, ip).await?;
        Ok(Self {
            handshake,
            request,
            _context: context,
            ports: (handshake_port, request_port),
        })
    }

    pub(crate) fn ports(&self) -> (u16, u16) {
        self.ports
    }

    pub(crate) async fn run(
        self,
        stop: &Notify,
        controller_id: &str,
        state: &Mutex<ControllerState>,
        sampler: &SamplerSlot,
        metrics_enabled: &AtomicBool,
    ) -> Result<()> {
        log_info!(controller_id, "started ZMQ worker (ports={:?})", self.ports);
        // `recv` is cancel-safe, so the losing arm never drops a message. Requests are still served
        // one at a time on this thread: custom-sampler fetches rely on that for atomicity.
        loop {
            tokio::select! {
                () = stop.notified() => break,
                message = self.handshake.recv() => {
                    let Some(message) = routed(&message?) else { continue };
                    match wire::handshake(&message.data).encode(controller_id) {
                        Ok(reply) => send(&self.handshake, message.route, reply, controller_id),
                        Err(error) => log_error!(controller_id, "handshake encode error: {error}"),
                    }
                }
                request = self.request.recv() => {
                    let Some(request) = routed(&request?) else { continue };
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
                        Ok(frame) => send(&self.request, request.route, frame, controller_id),
                        Err(error) => log_error!(controller_id, "fallback reply encode error: {error}"),
                    }
                }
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
        "GET_META" | "CLEAR_PARTITION" if custom_sampler.is_some() => {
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
        "CLEAR_PARTITION" => execute_custom_clear_partition(state, sampler, &request.body),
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

fn execute_custom_clear_partition(
    state: &Mutex<ControllerState>,
    sampler: &dyn SamplerBackend,
    body: &wire::Map,
) -> std::result::Result<(&'static str, Body), String> {
    let partition_id = wire::text(body, "partition_id")?;
    if lock_state(state)?.has_partition(partition_id) {
        sampler.clear_cache(partition_id)?;
        lock_state(state)?.clear_partition(partition_id);
    }
    Ok((
        "CLEAR_PARTITION_RESPONSE",
        Body::Fields(vec![(
            "message".into(),
            "Clear partition operation completed".into(),
        )]),
    ))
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

fn routed(message: &Message) -> Option<Routed> {
    let mut parts = message.iter().map(|part| part.to_vec());
    Some(Routed {
        route: parts.next()?,
        data: parts.collect(),
    })
}

// Never wait on one peer: a full or departed peer loses its reply, as on libzmq's ROUTER, so a
// client that stops reading cannot stall every other client behind it.
fn send(socket: &Socket, route: Vec<u8>, frame: Vec<u8>, controller_id: &str) {
    if let Err(error) = socket.try_send(Message::multipart([route, frame])) {
        log_error!(controller_id, "ZMQ send error: {error}");
    }
}

async fn bind_router(context: &Context, ip: IpAddr) -> Result<(Socket, u16)> {
    let socket = context.socket(SocketType::Router, Options::default());
    let endpoint = format!("tcp://{}", SocketAddr::new(ip, 0));
    let Endpoint::Tcp { port, .. } = socket.bind(endpoint.as_str()).await? else {
        return Err(io::Error::other("OMQ did not report a bound TCP port").into());
    };
    Ok((socket, port))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmpv::Value;
    use std::net::Ipv4Addr;
    use std::time::Duration;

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

    fn reply_type(reply: &Message) -> String {
        assert_eq!(reply.len(), 1, "DEALER sees the reply without the route");
        let value = rmpv::decode::read_value(&mut &reply[0][..]).unwrap();
        let fields = value.as_map().unwrap();
        wire::text(fields, "request_type").unwrap().to_owned()
    }

    async fn round_trip(port: u16, identity: &'static [u8], request: Vec<u8>) -> String {
        let context = Context::new();
        let dealer = context.socket(SocketType::Dealer, Options::default().identity(identity));
        dealer
            .connect(format!("tcp://127.0.0.1:{port}").as_str())
            .await
            .unwrap();
        dealer.send(Message::single(request)).await.unwrap();
        let reply = tokio::time::timeout(Duration::from_secs(5), dealer.recv())
            .await
            .expect("controller replied")
            .unwrap();
        reply_type(&reply)
    }

    #[test]
    fn routers_answer_dealers_until_stopped() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let sockets = Sockets::bind(IpAddr::V4(Ipv4Addr::LOCALHOST))
                .await
                .unwrap();
            let (handshake_port, request_port) = sockets.ports();
            let state = Mutex::new(ControllerState::new(1, 1));
            let sampler = std::sync::RwLock::new(None);
            let metrics_enabled = AtomicBool::new(false);
            let stop = Notify::new();
            let server = sockets.run(&stop, "ctrl-test", &state, &sampler, &metrics_enabled);
            let clients = async {
                let handshake = request_frame("HANDSHAKE", "storage-1", Value::Map(vec![]));
                let list = request_frame("GET_LIST_PARTITIONS", "client-1", Value::Map(vec![]));
                let replies = (
                    round_trip(handshake_port, b"storage-1", handshake).await,
                    round_trip(request_port, b"client-1", list).await,
                );
                stop.notify_one();
                replies
            };
            let (served, replies) = tokio::join!(server, clients);
            served.unwrap();
            assert_eq!(
                replies,
                ("HANDSHAKE_ACK".into(), "LIST_PARTITIONS_RESPONSE".into())
            );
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

        let clear = request_frame(
            "CLEAR_PARTITION",
            "c1",
            Value::Map(vec![("partition_id".into(), "p0".into())]),
        );
        assert_eq!(
            dispatch("ctrl", &state, &sampler, &metrics_enabled, &[clear]).kind,
            "CLEAR_PARTITION_RESPONSE"
        );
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
