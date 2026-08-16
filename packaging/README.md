# Packaging (later phase)

Planned release process:

1. `pip-compile --generate-hashes` → hash-pinned `requirements.lock`
2. `pip-audit` + OSV scan in CI; fail build on known CVEs
3. Vendor datamapplot's static JS/CSS assets with recorded SHA-256 checksums
4. CycloneDX SBOM generation
5. PyInstaller one-dir build → code-signed executable (Windows/macOS)
6. Verify the built app makes zero network calls (offline smoke test)

Phase 1 ships version-pinned `requirements.txt` only.
