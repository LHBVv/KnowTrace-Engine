"""A self-signed certificate for the engine's gRPC port in development Compose (#23).

Usage: python scripts/dev_grpc_cert.py [--output storage/grpc-tls]

The engine refuses a plain port beyond loopback, so even the private Compose network gets TLS.
This writes server.crt and server.key; a client trusts server.crt itself. Development only: no
CA, one year, the names the engine is reached by. Existing files are left alone.
"""

import argparse
import ipaddress
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

NAMES = ("engine", "localhost")
ADDRESSES = ("127.0.0.1",)


def certificate(now=None):
    """(certificate PEM, private key PEM)."""
    now = now or datetime.now(UTC)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "knowtrace-engine-dev")])
    names = [x509.DNSName(value) for value in NAMES]
    names += [x509.IPAddress(ipaddress.ip_address(value)) for value in ADDRESSES]
    built = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(key, hashes.SHA256())
    )
    return (
        built.public_bytes(serialization.Encoding.PEM),
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("storage/grpc-tls"))
    args = parser.parse_args()
    crt, key = args.output / "server.crt", args.output / "server.key"
    if crt.exists() or key.exists():
        print("kept the existing certificate")
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    certificate_pem, key_pem = certificate()
    crt.write_bytes(certificate_pem)
    key.write_bytes(key_pem)
    key.chmod(0o640)
    print(f"wrote {crt} and {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
