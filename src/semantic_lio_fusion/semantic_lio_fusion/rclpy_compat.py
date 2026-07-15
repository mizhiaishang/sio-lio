"""Small ROS2 helper facade backed by rclpy.

This module keeps the migrated Python nodes compact while process lifecycle,
messages, actions, services and launch files stay ROS2-native.
"""

from __future__ import annotations

import atexit
import math
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, Iterable, Optional

import rclpy
from builtin_interfaces.msg import Duration as DurationMsg
from builtin_interfaces.msg import Time as TimeMsg
from rcl_interfaces.msg import ParameterType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.utilities import remove_ros_args


class ROSException(Exception):
    pass


class ROSInterruptException(Exception):
    pass


_node: Optional[Node] = None
_node_lock = threading.RLock()
_shutdown_callbacks = []
_shutdown_requested = False
_private_arg_params: Optional[Dict[str, Any]] = None
_throttle_times: Dict[tuple, float] = {}


def _coerce_scalar(value: str) -> Any:
    text = str(value).strip()
    lower = text.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"none", "null"}:
        return None
    try:
        if any(ch in text for ch in (".", "e", "E")):
            return float(text)
        return int(text)
    except ValueError:
        return value


def _parse_private_args(argv: Iterable[str]) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for token in argv:
        if ":=" not in token:
            continue
        name, value = token.split(":=", 1)
        if not name.startswith("_") or name.startswith("__"):
            continue
        params[name[1:]] = _coerce_scalar(value)
    return params


def _get_private_arg_params() -> Dict[str, Any]:
    global _private_arg_params
    if _private_arg_params is None:
        _private_arg_params = _parse_private_args(sys.argv[1:])
    return _private_arg_params


def init_node(name: str, anonymous: bool = False, **_: Any) -> Node:
    global _node, _shutdown_requested
    with _node_lock:
        if _node is not None:
            return _node
        if not rclpy.ok():
            rclpy.init(args=sys.argv)
        node_name = name
        if anonymous:
            suffix = uuid.uuid4().hex[:8]
            node_name = f"{name}_{suffix}"
        _node = rclpy.create_node(
            node_name,
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True,
        )
        _shutdown_requested = False
        return _node


def get_node() -> Node:
    if _node is None:
        return init_node("semantic_lio_fusion_node")
    return _node


def _format(msg: str, args: tuple) -> str:
    if not args:
        return str(msg)
    try:
        return str(msg) % args
    except Exception:
        return " ".join([str(msg), *(str(arg) for arg in args)])


def loginfo(msg: str, *args: Any) -> None:
    get_node().get_logger().info(_format(msg, args))


def logwarn(msg: str, *args: Any) -> None:
    get_node().get_logger().warn(_format(msg, args))


def logerr(msg: str, *args: Any) -> None:
    get_node().get_logger().error(_format(msg, args))


def logwarn_throttle(period: float, msg: str, *args: Any) -> None:
    now = time.monotonic()
    key = (msg, tuple(type(arg).__name__ for arg in args))
    last = _throttle_times.get(key, 0.0)
    if now - last >= float(period):
        _throttle_times[key] = now
        logwarn(msg, *args)


def _parameter_value(param: Parameter) -> Any:
    if param.type_ == Parameter.Type.NOT_SET:
        return None
    return param.value


def get_param(name: str, default: Any = None) -> Any:
    params = _get_private_arg_params()
    clean = str(name)
    if clean.startswith("~"):
        clean = clean[1:]
    elif clean.startswith("/"):
        clean = clean.strip("/").replace("/", ".")
    if clean in params:
        return params[clean]

    node = get_node()
    try:
        if not node.has_parameter(clean):
            try:
                node.declare_parameter(clean, default)
            except Exception:
                return default
        value = _parameter_value(node.get_parameter(clean))
        return default if value is None else value
    except Exception:
        return default


def _qos(queue_size: int = 10, latch: bool = False) -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=max(1, int(queue_size or 1)),
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL if latch else DurabilityPolicy.VOLATILE,
    )


class _Publisher:
    def __init__(self, topic: str, msg_type: Any, queue_size: int = 10, latch: bool = False):
        self._publisher = get_node().create_publisher(msg_type, topic, _qos(queue_size, latch))

    def publish(self, msg: Any) -> None:
        self._publisher.publish(msg)

    def get_num_connections(self) -> int:
        return self._publisher.get_subscription_count()


def Publisher(topic: str, msg_type: Any, queue_size: int = 10, latch: bool = False, **_: Any) -> _Publisher:
    return _Publisher(topic, msg_type, queue_size=queue_size, latch=latch)


def Subscriber(topic: str, msg_type: Any, callback: Callable, queue_size: int = 10, **_: Any) -> Any:
    return get_node().create_subscription(msg_type, topic, callback, _qos(queue_size, False))


def _duration_to_seconds(value: Any) -> float:
    if hasattr(value, "to_sec"):
        return float(value.to_sec())
    return float(value)


def Timer(period: Any, callback: Callable, **_: Any) -> Any:
    seconds = max(0.0, _duration_to_seconds(period))

    def _wrapped() -> None:
        try:
            callback(None)
        except TypeError:
            callback()

    return get_node().create_timer(seconds, _wrapped)


class Rate:
    def __init__(self, hz: float):
        self.period = 1.0 / max(float(hz), 1e-9)
        self._next = time.monotonic() + self.period

    def sleep(self) -> None:
        if is_shutdown():
            raise ROSInterruptException()
        spin_once(timeout_sec=0.0)
        delay = self._next - time.monotonic()
        if delay > 0.0:
            time.sleep(delay)
        self._next = time.monotonic() + self.period


def spin_once(timeout_sec: float = 0.0) -> None:
    if not rclpy.ok() or _node is None:
        return
    try:
        rclpy.spin_once(_node, timeout_sec=timeout_sec)
    except (ExternalShutdownException, RuntimeError):
        pass


def spin_until_future_complete(future: Any, timeout_sec: Optional[float] = None) -> bool:
    if future is None:
        return False
    start = time.monotonic()
    while not is_shutdown() and not future.done():
        if timeout_sec is not None and time.monotonic() - start >= float(timeout_sec):
            return False
        spin_once(timeout_sec=0.05)
    return future.done()


def spin() -> None:
    if _node is None:
        return
    try:
        rclpy.spin(_node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def sleep(duration: Any) -> None:
    end = time.monotonic() + _duration_to_seconds(duration)
    while not is_shutdown() and time.monotonic() < end:
        spin_once(timeout_sec=min(0.05, max(0.0, end - time.monotonic())))


def is_shutdown() -> bool:
    return _shutdown_requested or not rclpy.ok()


def on_shutdown(callback: Callable[[], None]) -> None:
    _shutdown_callbacks.append(callback)


def signal_shutdown(reason: str = "") -> None:
    global _shutdown_requested
    _shutdown_requested = True
    if reason:
        loginfo("shutdown requested: %s", reason)
    _run_shutdown_callbacks()
    if rclpy.ok():
        rclpy.shutdown()


def _run_shutdown_callbacks() -> None:
    while _shutdown_callbacks:
        callback = _shutdown_callbacks.pop()
        try:
            callback()
        except Exception as exc:
            try:
                logwarn("shutdown callback failed: %s", exc)
            except Exception:
                pass


def myargv(argv: Optional[Iterable[str]] = None):
    source = list(sys.argv if argv is None else argv)
    filtered = remove_ros_args(args=source)
    return [token for token in filtered if not (":=" in token and token.split(":=", 1)[0].startswith("_"))]


def wait_for_service(name: str, timeout: Optional[float] = None) -> None:
    deadline = None if timeout is None else time.monotonic() + float(timeout)
    while not is_shutdown():
        services = dict(get_node().get_service_names_and_types())
        if name in services:
            return
        if deadline is not None and time.monotonic() >= deadline:
            raise ROSException(f"service not available: {name}")
        spin_once(timeout_sec=0.05)


class _ServiceProxy:
    def __init__(self, name: str, srv_type: Any):
        self.name = name
        self.srv_type = srv_type
        self.client = get_node().create_client(srv_type, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        request = self.srv_type.Request()
        slots = [slot[1:] if slot.startswith("_") else slot for slot in getattr(request, "__slots__", [])]
        for slot, value in zip(slots, args):
            setattr(request, slot, value)
        for key, value in kwargs.items():
            setattr(request, key, value)
        if not self.client.wait_for_service(timeout_sec=1.0):
            raise ROSException(f"service not available: {self.name}")
        future = self.client.call_async(request)
        if not spin_until_future_complete(future, timeout_sec=30.0):
            raise ROSException(f"service call timed out: {self.name}")
        return future.result()


def ServiceProxy(name: str, srv_type: Any) -> _ServiceProxy:
    return _ServiceProxy(name, srv_type)


def _split_seconds(value: float) -> tuple[int, int]:
    sec = math.floor(float(value))
    nsec = int(round((float(value) - sec) * 1_000_000_000))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    if nsec < 0:
        sec -= 1
        nsec += 1_000_000_000
    return int(sec), int(nsec)


def _make_time(secs: float = 0.0, nsecs: int = 0) -> TimeMsg:
    sec, nsec = _split_seconds(float(secs) + float(nsecs) * 1e-9)
    return TimeMsg(sec=sec, nanosec=nsec)


def _make_duration(secs: float = 0.0, nsecs: int = 0) -> DurationMsg:
    sec, nsec = _split_seconds(float(secs) + float(nsecs) * 1e-9)
    return DurationMsg(sec=sec, nanosec=nsec)


def _time_to_sec(self: TimeMsg) -> float:
    return float(self.sec) + float(self.nanosec) * 1e-9


def _duration_to_sec_msg(self: DurationMsg) -> float:
    return float(self.sec) + float(self.nanosec) * 1e-9


def _time_now() -> TimeMsg:
    return get_node().get_clock().now().to_msg()


def _time_sub(self: TimeMsg, other: Any) -> Any:
    if isinstance(other, TimeMsg):
        return _make_duration(_time_to_sec(self) - _time_to_sec(other))
    if isinstance(other, DurationMsg):
        return _make_time(_time_to_sec(self) - _duration_to_sec_msg(other))
    return NotImplemented


def _time_add(self: TimeMsg, other: Any) -> Any:
    if isinstance(other, DurationMsg):
        return _make_time(_time_to_sec(self) + _duration_to_sec_msg(other))
    return NotImplemented


def _duration_add(self: DurationMsg, other: Any) -> Any:
    if isinstance(other, TimeMsg):
        return _make_time(_duration_to_sec_msg(self) + _time_to_sec(other))
    if isinstance(other, DurationMsg):
        return _make_duration(_duration_to_sec_msg(self) + _duration_to_sec_msg(other))
    return NotImplemented


def _duration_sub(self: DurationMsg, other: Any) -> Any:
    if isinstance(other, DurationMsg):
        return _make_duration(_duration_to_sec_msg(self) - _duration_to_sec_msg(other))
    return NotImplemented


def _cmp_seconds(left: Any, right: Any, op: Callable[[float, float], bool]) -> bool:
    if isinstance(left, TimeMsg) and isinstance(right, TimeMsg):
        return op(_time_to_sec(left), _time_to_sec(right))
    if isinstance(left, DurationMsg) and isinstance(right, DurationMsg):
        return op(_duration_to_sec_msg(left), _duration_to_sec_msg(right))
    return NotImplemented


def _patch_time_duration() -> None:
    TimeMsg.to_sec = _time_to_sec
    TimeMsg.__sub__ = _time_sub
    TimeMsg.__add__ = _time_add
    TimeMsg.__le__ = lambda self, other: _cmp_seconds(self, other, lambda a, b: a <= b)
    TimeMsg.__lt__ = lambda self, other: _cmp_seconds(self, other, lambda a, b: a < b)
    TimeMsg.__ge__ = lambda self, other: _cmp_seconds(self, other, lambda a, b: a >= b)
    TimeMsg.__gt__ = lambda self, other: _cmp_seconds(self, other, lambda a, b: a > b)
    TimeMsg.__bool__ = lambda self: bool(self.sec or self.nanosec)

    DurationMsg.to_sec = _duration_to_sec_msg
    DurationMsg.__add__ = _duration_add
    DurationMsg.__radd__ = _duration_add
    DurationMsg.__sub__ = _duration_sub
    DurationMsg.__le__ = lambda self, other: _cmp_seconds(self, other, lambda a, b: a <= b)
    DurationMsg.__lt__ = lambda self, other: _cmp_seconds(self, other, lambda a, b: a < b)
    DurationMsg.__ge__ = lambda self, other: _cmp_seconds(self, other, lambda a, b: a >= b)
    DurationMsg.__gt__ = lambda self, other: _cmp_seconds(self, other, lambda a, b: a > b)
    DurationMsg.__bool__ = lambda self: bool(self.sec or self.nanosec)


class _TimeFactory:
    def __call__(self, secs: float = 0.0, nsecs: int = 0) -> TimeMsg:
        return _make_time(secs, nsecs)

    @staticmethod
    def now() -> TimeMsg:
        return _time_now()

    @staticmethod
    def from_sec(secs: float) -> TimeMsg:
        return _make_time(secs)


class _DurationFactory:
    def __call__(self, secs: float = 0.0, nsecs: int = 0) -> DurationMsg:
        return _make_duration(secs, nsecs)

    @staticmethod
    def from_sec(secs: float) -> DurationMsg:
        return _make_duration(secs)


_patch_time_duration()
Time = _TimeFactory()
Duration = _DurationFactory()


class timer:
    class TimerEvent:
        pass


def _shutdown_at_exit() -> None:
    if _node is not None:
        _run_shutdown_callbacks()
    if rclpy.ok():
        rclpy.shutdown()


atexit.register(_shutdown_at_exit)
