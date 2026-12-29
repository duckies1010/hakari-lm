import asyncio
import atexit
import ipaddress
import re
import socket
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

DNSResolver = Callable[[str, int], list[str]]

DNS_TIMEOUT_S = 5.0
DNS_BULKHEAD_WORKERS = 8
MAX_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
REDACTED_PLACEHOLDER = "[REDACTED]"
_JWT_RE = re.compile(
    r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")


class _DnsBulkheadState:
    executor: ThreadPoolExecutor | None = None


_DNS_STATE = _DnsBulkheadState()
_DNS_EXECUTOR_LOCK = threading.Lock()
_DNS_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def get_dns_executor() -> ThreadPoolExecutor:
    """Return the dedicated Bulkhead thread pool reserved strictly for DNS resolution."""
    with _DNS_EXECUTOR_LOCK:
        if _DNS_STATE.executor is None:
            _DNS_STATE.executor = ThreadPoolExecutor(
                max_workers=DNS_BULKHEAD_WORKERS,
                thread_name_prefix="hakari-dns",
            )
            atexit.register(_shutdown_dns_executor)
        return _DNS_STATE.executor


def _shutdown_dns_executor() -> None:
    with _DNS_EXECUTOR_LOCK:
        if _DNS_STATE.executor is not None:
            _DNS_STATE.executor.shutdown(wait=False, cancel_futures=True)
            _DNS_STATE.executor = None


def _get_dns_semaphore(loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
    sem = _DNS_SEMAPHORES.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(DNS_BULKHEAD_WORKERS)
        _DNS_SEMAPHORES[loop] = sem
    return sem


_BLOCKED_V4_NETWORKS = (
    ipaddress.ip_network("0.0.0.0/8"),  # Unspecified (routes to localhost on Linux)
    ipaddress.ip_network("10.0.0.0/8"),  # RFC 1918 private
    ipaddress.ip_network("100.64.0.0/10"),  # CGNAT / Alibaba Cloud Metadata (100.100.100.200)
    ipaddress.ip_network("127.0.0.0/8"),  # Loopback
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local / AWS-GCP-Azure Metadata
    ipaddress.ip_network("172.16.0.0/12"),  # RFC 1918 private
    ipaddress.ip_network("192.168.0.0/16"),  # RFC 1918 private
)

_BLOCKED_V6_NETWORKS = (
    ipaddress.ip_network("::/128"),  # Unspecified
    ipaddress.ip_network("::1/128"),  # Loopback
    ipaddress.ip_network("fc00::/7"),  # Unique Local Address (ULA, includes fd00:ec2::254)
    ipaddress.ip_network("fe80::/10"),  # Link-local
    ipaddress.ip_network("64:ff9b::/96"),  # NAT64 well-known prefix (is_global=True in Py 3.12)
    ipaddress.ip_network("64:ff9b:1::/48"),  # NAT64 local-use prefix (RFC 8215)
    ipaddress.ip_network("2002::/16"),  # 6to4 IPv6-to-IPv4 tunneling
)


def default_dns_resolver(hostname: str, port: int) -> list[str]:
    """Resolve hostname to unique IP strings via OS getaddrinfo."""
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Failed to resolve target hostname {hostname!r}: {exc}") from exc

    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        ip_str = str(sockaddr[0])
        if ip_str not in ips:
            ips.append(ip_str)
    if not ips:
        raise ValueError(f"DNS resolution returned no addresses for {hostname!r}")
    return ips


def _parse_ip_address(
    raw_ip: str,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Parse an IPv4 or IPv6 literal, stripping any IPv6 zone identifier (%eth0)."""
    cleaned = raw_ip.split("%", maxsplit=1)[0]
    return ipaddress.ip_address(cleaned)


def _check_resolved_ip(raw_ip: str, *, allow_remote: bool) -> None:
    """Enforce loopback-only (default) or public-only (--allow-remote) IP policy."""
    ip = _parse_ip_address(raw_ip)

    # Always unwrap IPv4-mapped IPv6 (e.g., ::ffff:169.254.169.254 -> 169.254.169.254)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if not allow_remote:
        if not ip.is_loopback:
            raise ValueError(
                f"Remote target address {raw_ip!r} blocked by default loopback-only policy "
                "(pass --allow-remote to scan authorized non-loopback targets)"
            )
        return

    # Remote mode: must be strictly globally routable and outside all blocked CIDRs
    if isinstance(ip, ipaddress.IPv4Address):
        if any(ip in net for net in _BLOCKED_V4_NETWORKS):
            raise ValueError(f"SSRF guard blocked internal IPv4 target: {raw_ip!r}")
    elif any(ip in net for net in _BLOCKED_V6_NETWORKS):
        raise ValueError(f"SSRF guard blocked internal IPv6 target: {raw_ip!r}")

    if (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise ValueError(f"SSRF guard blocked non-global target address: {raw_ip!r}")


def validate_target_url(
    target_url: str,
    *,
    allow_remote: bool = False,
    skip_dns: bool = False,
    resolver: DNSResolver | None = None,
) -> str:
    """Validate and normalize a target endpoint URL against SSRF (CWE-918)."""
    if not isinstance(target_url, str) or not target_url.strip():
        raise ValueError("Target URL must be a non-empty string")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in target_url):
        raise ValueError("Target URL must not contain control characters")
    if "\\" in target_url:
        raise ValueError("Target URL must not contain backslashes")

    cleaned = target_url.strip().rstrip("/")
    parsed = urlparse(cleaned)

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Unsupported or invalid target URL: {target_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Target URL must not contain embedded credentials")
    if parsed.fragment:
        raise ValueError("Target URL must not contain URL fragments")

    # Force explicit port range validation (raises ValueError if out of 1..65535)
    port = parsed.port
    resolved_port = port if port is not None else (443 if scheme == "https" else 80)

    if not skip_dns:
        resolve_fn = resolver or default_dns_resolver
        ips = resolve_fn(parsed.hostname, resolved_port)
        if not ips:
            raise ValueError(f"No IP addresses resolved for target host {parsed.hostname!r}")
        for raw_ip in ips:
            _check_resolved_ip(raw_ip, allow_remote=allow_remote)

    return cleaned


async def avalidate_target_url(
    target_url: str,
    *,
    allow_remote: bool = False,
    skip_dns: bool = False,
    resolver: DNSResolver | None = None,
    timeout_s: float = DNS_TIMEOUT_S,
) -> str:
    """Non-blocking SSRF check isolated inside a dedicated DNS Bulkhead pool.

    Runs synchronous ``socket.getaddrinfo()`` in a bounded ``hakari-dns`` thread
    pool gated by a per-loop ``asyncio.Semaphore`` so slow or hanging DNS
    servers can never starve Python's default ``asyncio.to_thread()`` executor.
    """
    if skip_dns:
        return validate_target_url(
            target_url,
            allow_remote=allow_remote,
            skip_dns=True,
            resolver=resolver,
        )

    loop = asyncio.get_running_loop()
    sem = _get_dns_semaphore(loop)

    def _call() -> str:
        return validate_target_url(
            target_url,
            allow_remote=allow_remote,
            skip_dns=False,
            resolver=resolver,
        )

    async def _run_in_bulkhead() -> str:
        async with sem:
            return await loop.run_in_executor(get_dns_executor(), _call)

    return await asyncio.wait_for(_run_in_bulkhead(), timeout=timeout_s)


def validate_env_var_name(name: str) -> str:
    """Validate an environment variable identifier used to load target credentials."""
    cleaned = name.strip()
    if not MAX_ENV_VAR_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid environment variable name {name!r}; expected [A-Z][A-Z0-9_]{{1,63}}"
        )
    return cleaned


def scrub_secret_value(text: str, secret_value: str | None) -> str:
    """Remove an exact resolved credential value from error or trace strings."""
    if not secret_value or len(secret_value) < 4:
        return text
    return text.replace(secret_value, REDACTED_PLACEHOLDER)


def scrub_auth_text(text: str) -> str:
    """Defense-in-depth scrubber removing Bearer headers and JWT tokens."""
    cleaned = _BEARER_RE.sub(f"Bearer {REDACTED_PLACEHOLDER}", text)
    return _JWT_RE.sub(REDACTED_PLACEHOLDER, cleaned)
