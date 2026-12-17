# SPDX-License-Identifier: Apache-2.0
"""Optional native transport for serialized unary gRPC messages."""

# Standard
from collections.abc import Callable
from typing import Protocol, cast
import importlib
import re

# Third Party
from google.protobuf.message import Message
import grpc

# First Party
from lmcache.v1.common.security.bearer import bearer_authorization_header
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.grpc.method_registry import GrpcMethodCodec
from lmcache.v1.transport.grpc.utils import request_error_from_status

_NATIVE_MODULE = "lmcache_request_client_native"
_TCP_TARGET = re.compile(r"(?:[a-zA-Z0-9._-]+|\[[a-fA-F0-9:.]+\]):([0-9]{1,5})")
_STATUS_CODES = {status.value[0]: status for status in grpc.StatusCode}


class NativeUnaryClient(Protocol):
    """Private binding contract for unary gRPC requests and completions."""

    def submit(
        self,
        path: str,
        payload: bytes,
        complete: Callable[[int, str, bytes], None],
    ) -> None:
        """Schedule a serialized request and report its status and payload."""
        ...

    def close(self) -> None:
        """Cancel outstanding native requests and stop accepting new ones."""
        ...


def create_native_unary_client(
    target: str, client_id: bytes, api_key: str | None
) -> NativeUnaryClient | None:
    """Open the optional native transport for an ordinary TCP authority.

    Args:
        target: Target already normalized by the gRPC endpoint parser.
        client_id: Binary affinity ID shared by requests from this client.
        api_key: Resolved request credential, if any.

    Returns:
        A native unary transport, or None when grpcio should handle the target.

    Raises:
        ImportError: If the installed extension fails to load.
    """
    match = _TCP_TARGET.fullmatch(target)
    if match is None or not 0 < int(match[1]) <= 65535:
        return None
    try:
        binding = importlib.import_module(_NATIVE_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name != _NATIVE_MODULE:
            raise
        return None
    authorization = (
        bearer_authorization_header(api_key) if api_key is not None else None
    )
    return cast(
        NativeUnaryClient, binding.UnaryClient(target, client_id, authorization)
    )


def submit_native_unary(
    transport: NativeUnaryClient,
    path: str,
    codec: GrpcMethodCodec,
    request: Message,
) -> MessagingFuture[object]:
    """Send a protobuf request and resolve its usual typed messaging future.

    Args:
        transport: Native client that owns the asynchronous call.
        path: gRPC service and method path.
        codec: Compiled codec for decoding the reply.
        request: Encoded protobuf request.

    Returns:
        A messaging future for the decoded reply or a request error.
    """
    future: MessagingFuture[object] = MessagingFuture()

    def complete(code: int, details: str, payload: bytes) -> None:
        if code != 0:
            future.set_exception(
                request_error_from_status(_STATUS_CODES[code], details)
            )
            return
        try:
            response = codec.response_message_class.FromString(payload)
            result = codec.response_decoder(response)
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    transport.submit(path, request.SerializeToString(), complete)
    return future
