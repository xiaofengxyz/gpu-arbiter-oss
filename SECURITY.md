# Security Policy

## Supported Versions

The latest `main` branch and latest minor release are actively supported with security updates.

## Reporting a Vulnerability

If you discover a security vulnerability (e.g., authentication bypass in `gateway.py`, path traversal in `comfy_pool.py`, or DoS in `proxy_io.py`), please **do not** open a public GitHub issue. Instead, report it privately via GitHub Security Advisories or contact the maintainer directly.

## Deployment Best Practices

- Never commit `api-keys.env` or real FRP/Nginx credentials to version control.
- Restrict `api-keys.env` permissions to `chmod 600`.
- Bind `arbiter.py` (`:8081`) and `llama-server` (`:18082`) strictly to `127.0.0.1` and expose external traffic only through `gateway.py` behind HTTPS/TLS.
