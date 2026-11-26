#!/usr/bin/env bash
set -euo pipefail
# Development PKI only. Regeneration replaces this dedicated generated directory's keys.
ROOT="${1:-certs}"
mkdir -p "$ROOT/ca"
chmod 700 "$ROOT/ca"
umask 077
openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 30 \
  -keyout "$ROOT/ca/ca.key" -out "$ROOT/ca/ca.crt" -subj '/CN=fedtoy-development-ca' 2>/dev/null
for identity in broker coordinator hospital1 hospital2 hospital3; do
  mkdir -p "$ROOT/$identity"
  cp "$ROOT/ca/ca.crt" "$ROOT/$identity/ca.crt"
  openssl req -new -newkey rsa:2048 -nodes -keyout "$ROOT/$identity/$identity.key" \
    -out "$ROOT/$identity/request.csr" -subj "/CN=$identity" 2>/dev/null
  if [ "$identity" = broker ]; then
    printf 'subjectAltName=DNS:broker,DNS:localhost,IP:127.0.0.1\nextendedKeyUsage=serverAuth\n' > "$ROOT/$identity/extensions.cnf"
  else
    printf 'extendedKeyUsage=clientAuth\n' > "$ROOT/$identity/extensions.cnf"
  fi
  openssl x509 -req -in "$ROOT/$identity/request.csr" -CA "$ROOT/ca/ca.crt" \
    -CAkey "$ROOT/ca/ca.key" -CAcreateserial -out "$ROOT/$identity/$identity.crt" \
    -days 30 -sha256 -extfile "$ROOT/$identity/extensions.cnf" 2>/dev/null
  chmod 644 "$ROOT/$identity/ca.crt" "$ROOT/$identity/$identity.crt"
done
# Containers run as the host UID for mounted keys; broker alone uses a copied key in tmpfs.
printf 'Development certificates created in %s (30 days). Restart services after regeneration.\n' "$ROOT"
