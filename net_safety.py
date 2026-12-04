"""Guards for URLs the server fetches on someone else's behalf.

Any URL that comes from a request body, a template, or LLM output must pass
assert_public_url() before the server connects to it. Without this, a caller
can point the server at internal addresses (loopback, the cloud metadata
server, private ranges) or at local files.

Residual risk: the hostname is resolved here and again by the HTTP client, so
a DNS-rebinding attacker could in theory answer differently the second time.
On Cloud Run the high-value internal target (the metadata server) also
requires a Metadata-Flavor header that these fetches never send.
"""
import ipaddress
import socket
from typing import Iterable, Optional
from urllib.parse import urlparse


class UnsafeURL(ValueError):
    """The URL is not one the server is allowed to fetch."""


DEFAULT_PORTS = {"https": 443, "http": 80}


def _is_public(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def assert_public_url(url: str, schemes: Iterable[str] = ("https",)) -> str:
    """Raise UnsafeURL unless `url` uses an allowed scheme on its default port
    and every address its host resolves to is a public IP. Returns the host."""
    if not isinstance(url, str) or not url.strip():
        raise UnsafeURL("URL is empty")
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in schemes:
        raise UnsafeURL(f"URL scheme '{scheme or '(none)'}' is not allowed")
    host = parsed.hostname
    if not host:
        raise UnsafeURL("URL has no host")
    if parsed.username or parsed.password:
        raise UnsafeURL("URLs with credentials are not allowed")
    try:
        port = parsed.port
    except ValueError:
        raise UnsafeURL("URL has an invalid port")
    if port not in (None, DEFAULT_PORTS.get(scheme)):
        raise UnsafeURL("Only the default port is allowed")

    try:
        infos = socket.getaddrinfo(host, DEFAULT_PORTS.get(scheme, 443), proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise UnsafeURL(f"Host '{host}' does not resolve")
    addresses = {info[4][0] for info in infos}
    if not addresses:
        raise UnsafeURL(f"Host '{host}' does not resolve")
    for addr in addresses:
        ip = ipaddress.ip_address(addr.split("%", 1)[0])
        if not _is_public(ip):
            raise UnsafeURL(f"Host '{host}' resolves to a non-public address")
    return host


async def fetch_public_bytes(
    url: str,
    *,
    max_bytes: int = 15 * 1024 * 1024,
    timeout: float = 30.0,
    content_type_prefix: Optional[str] = None,
) -> tuple:
    """GET a public https URL with a size cap and no redirects.

    Returns (body_bytes, content_type). Raises UnsafeURL for anything the
    server should not fetch or that breaks the limits.
    """
    import httpx  # local import: keeps this module importable without httpx

    assert_public_url(url)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        async with client.stream("GET", url) as resp:
            if resp.is_redirect:
                raise UnsafeURL("Redirects are not followed; use the final URL")
            if resp.status_code != 200:
                raise UnsafeURL(f"Fetching the URL returned HTTP {resp.status_code}")
            content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            if content_type_prefix and not content_type.startswith(content_type_prefix):
                raise UnsafeURL(f"Expected {content_type_prefix}* content, got '{content_type or 'none'}'")
            declared = resp.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > max_bytes:
                raise UnsafeURL(f"File is larger than {max_bytes // (1024 * 1024)} MB")
            chunks, total = [], 0
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise UnsafeURL(f"File is larger than {max_bytes // (1024 * 1024)} MB")
                chunks.append(chunk)
    return b"".join(chunks), content_type
