# Releases

ghost-mind distributes prebuilt binaries through GitHub Releases built from annotated `vX.Y.Z` tags.

## Version source and targets

- Version source: `[workspace.package]` `version` in `Cargo.toml`.
- Rust toolchain: pinned in `.github/workflows/validation.yml` and `.github/workflows/publish.yml` (`dtolnay/rust-toolchain`, Rust 1.99.1).
- Build command: `cargo build --release --locked --bin gmind`.
- Release targets:
  - `x86_64-unknown-linux-gnu` (`ubuntu-24.04`, `gmind-vX.Y.Z-x86_64-unknown-linux-gnu.tar.gz`)
  - `aarch64-apple-darwin` (`macos-15`, `gmind-vX.Y.Z-aarch64-apple-darwin.tar.gz`)
  - `x86_64-pc-windows-msvc` (`windows-2025`, `gmind-vX.Y.Z-x86_64-pc-windows-msvc.zip`)

Each archive contains the `gmind` binary (`gmind.exe` on Windows), the bundled `missions`, `LICENSE`, and `THIRD_PARTY_LICENSES.txt` with the licenses of the libraries in the binary. [cargo-about](https://github.com/EmbarkStudios/cargo-about) writes that file. Run it before a release and whenever a dependency is added or updated; a test fails when the file names a version that `Cargo.lock` does not have, or lacks a library that `Cargo.toml` names:

```bash
cargo about generate --locked -o THIRD_PARTY_LICENSES.txt about.hbs
```

## Release workflow

1. Enable immutable releases in the GitHub repository settings and configure the `Validated release tags` ruleset on `refs/tags/v*` requiring `release-eligible / validate`.
2. Commit the version bump in `Cargo.toml`, updated `Cargo.lock`, and committed release notes at `release-notes/vX.Y.Z.md` as `Release vX.Y.Z`.
3. Push `main` without tags and wait for `release-eligible / validate` to pass on that commit.
4. Create an annotated tag `git tag -a vX.Y.Z -m "Release vX.Y.Z"` on that exact commit and push only the tag (`git push origin vX.Y.Z`).
5. `.github/workflows/publish.yml` verifies the tag and notes, reruns `.github/workflows/validation.yml`, builds all three target archives on clean runners, and hands the combined artifact to `wakamex/release-actions/.github/workflows/binary-release.yml@stable` to generate `SHA256SUMS`, attest and verify every asset, and create the immutable GitHub Release.
6. After the GitHub Release exists, check out the release tag and run `packaging/sync-package-repos.sh vX.Y.Z --push` to render and push `Formula/gmind.rb` to `wakamex/homebrew-tap` and `bucket/gmind.json` to `wakamex/scoop-bucket` from the published `SHA256SUMS`.

## Verifying downloaded release assets

```bash
gh attestation verify gmind-vX.Y.Z-aarch64-apple-darwin.tar.gz \
  --repo wakamex/ghost-mind \
  --signer-workflow wakamex/release-actions/.github/workflows/binary-release.yml
gh release verify-asset vX.Y.Z gmind-vX.Y.Z-aarch64-apple-darwin.tar.gz --repo wakamex/ghost-mind
```
