// SPDX-License-Identifier: Apache-2.0

use std::error::Error;
use std::io;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use bytes::{Buf, BufMut, Bytes};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioIo;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use tokio::net::TcpStream;
use tokio::runtime::{Builder, Handle};
use tokio::sync::oneshot;
use tokio::time::sleep;
use tokio_util::sync::CancellationToken;
use tonic::client::Grpc;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::http::{uri::PathAndQuery, Uri};
use tonic::metadata::{AsciiMetadataValue, BinaryMetadataValue};
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request, Status};
use tower::{service_fn, ServiceExt};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const INITIAL_BACKOFF: Duration = Duration::from_millis(100);
const MAX_BACKOFF: Duration = Duration::from_secs(1);

type UnaryResult = Result<Bytes, (Code, String)>;

struct ProtobufBytes;

impl Codec for ProtobufBytes {
    type Encode = Bytes;
    type Decode = Bytes;
    type Encoder = Self;
    type Decoder = Self;

    fn encoder(&mut self) -> Self {
        Self
    }

    fn decoder(&mut self) -> Self {
        Self
    }
}

impl Encoder for ProtobufBytes {
    type Item = Bytes;
    type Error = Status;

    fn encode(&mut self, message: Bytes, dst: &mut EncodeBuf<'_>) -> Result<(), Status> {
        dst.put(message);
        Ok(())
    }
}

impl Decoder for ProtobufBytes {
    type Item = Bytes;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Bytes>, Status> {
        Ok(Some(src.copy_to_bytes(src.remaining())))
    }
}

async fn connect_when_ready(connector: HttpConnector, uri: Uri) -> io::Result<TokioIo<TcpStream>> {
    let mut backoff = INITIAL_BACKOFF;
    loop {
        if let Ok(stream) = connector.clone().oneshot(uri.clone()).await {
            return Ok(stream);
        }
        sleep(backoff).await;
        backoff = (backoff * 2).min(MAX_BACKOFF);
    }
}

struct ClientState {
    channel: Channel,
    handle: Handle,
    _lifetime: oneshot::Sender<()>,
    closed: CancellationToken,
    client_id: BinaryMetadataValue,
    authorization: Option<AsciiMetadataValue>,
}

impl ClientState {
    fn new(
        endpoint: Endpoint,
        client_id: BinaryMetadataValue,
        authorization: Option<AsciiMetadataValue>,
    ) -> io::Result<Self> {
        let mut connector = HttpConnector::new();
        connector.set_nodelay(true);
        connector.set_connect_timeout(Some(CONNECT_TIMEOUT));
        let runtime = Builder::new_current_thread().enable_all().build()?;
        let handle = runtime.handle().clone();
        let channel = {
            let _guard = handle.enter();
            endpoint.connect_with_connector_lazy(service_fn(move |uri| {
                connect_when_ready(connector.clone(), uri)
            }))
        };
        let (lifetime, finished) = oneshot::channel();
        thread::Builder::new()
            .name("lmcache-rust-grpc".into())
            .spawn(move || {
                let _ = runtime.block_on(finished);
            })?;
        Ok(Self {
            channel,
            handle,
            _lifetime: lifetime,
            closed: CancellationToken::new(),
            client_id,
            authorization,
        })
    }

    async fn unary(&self, path: PathAndQuery, payload: Bytes) -> UnaryResult {
        let mut grpc = Grpc::new(self.channel.clone())
            .max_decoding_message_size(usize::MAX)
            .max_encoding_message_size(usize::MAX);
        let mut request = Request::new(payload);
        request
            .metadata_mut()
            .insert_bin("lmcache-client-id-bin", self.client_id.clone());
        if let Some(authorization) = &self.authorization {
            request
                .metadata_mut()
                .insert("authorization", authorization.clone());
        }
        grpc.ready()
            .await
            .map_err(|err| (Code::Unavailable, err.to_string()))?;
        grpc.unary(request, path, ProtobufBytes)
            .await
            .map(tonic::Response::into_inner)
            .map_err(|status| {
                let code = if status.code() == Code::Unknown && status.source().is_some() {
                    Code::Unavailable
                } else {
                    status.code()
                };
                (code, status.message().to_owned())
            })
    }
}

fn complete(callback: Py<PyAny>, result: UnaryResult) {
    Python::with_gil(|py| {
        let (code, details, payload) = match &result {
            Ok(bytes) => (Code::Ok, "", bytes.as_ref()),
            Err((code, details)) => (*code, details.as_str(), &[][..]),
        };
        let args = (code as i32, details, PyBytes::new(py, payload));
        if let Err(err) = callback.call1(py, args) {
            err.write_unraisable(py, Some(callback.bind(py)));
        }
    });
}

#[pyclass]
struct UnaryClient {
    state: Option<Arc<ClientState>>,
}

#[pymethods]
impl UnaryClient {
    #[new]
    #[pyo3(signature = (target, client_id, authorization))]
    fn new(
        py: Python<'_>,
        target: &str,
        client_id: &[u8],
        authorization: Option<&str>,
    ) -> PyResult<Self> {
        let endpoint = Endpoint::from_shared(format!("http://{target}"))
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let client_id = BinaryMetadataValue::from_bytes(client_id);
        let authorization = authorization
            .map(AsciiMetadataValue::try_from)
            .transpose()
            .map_err(|_| PyValueError::new_err("Invalid gRPC authorization metadata"))?;
        let state = py
            .allow_threads(move || ClientState::new(endpoint, client_id, authorization))
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
        Ok(Self {
            state: Some(Arc::new(state)),
        })
    }

    fn submit(&self, path: String, payload: &[u8], callback: Py<PyAny>) -> PyResult<()> {
        let state = self
            .state
            .clone()
            .ok_or_else(|| PyValueError::new_err("Cannot invoke RPC on closed channel!"))?;
        let path =
            PathAndQuery::try_from(path).map_err(|err| PyValueError::new_err(err.to_string()))?;
        let payload = Bytes::copy_from_slice(payload);
        let handle = state.handle.clone();
        handle.spawn(async move {
            let result = tokio::select! {
                biased;
                _ = state.closed.cancelled() => Err((Code::Cancelled, "Channel closed!".into())),
                result = state.unary(path, payload) => result,
            };
            tokio::task::spawn_blocking(move || {
                complete(callback, result);
                drop(state);
            });
        });
        Ok(())
    }

    fn close(&mut self) {
        if let Some(state) = self.state.take() {
            state.closed.cancel();
        }
    }
}

impl Drop for UnaryClient {
    fn drop(&mut self) {
        self.close();
    }
}

#[pymodule]
fn lmcache_request_client_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<UnaryClient>()
}
