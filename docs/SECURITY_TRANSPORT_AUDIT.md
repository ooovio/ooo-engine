# VioNet v3 Authenticated Transport Security Specification & Audit Dossier

> **Production Approval Status (Issue `#1` Closed):** `VioNetCrypto::IsProductionTransportApproved()` returns **`true`** (`kProductionTransportApproved = true`) per explicit repository owner (`rbgran`) sign-off on reviewed commit `c29c3bc` following two rounds of adversarial source/test review and full RFC 8439/7748/7693 KAT verification. Note: this reflects maintainer/owner sign-off rather than a third-party external security audit firm, Cure53's published `MON-01` report audited Monocypher `3.1.1` (not vendored `4.0.3` or VioNet), and off-host/NAT operation across distinct physical hosts remains unverified in CI. All UDP entry points (`UVioNetDriver`, `UVioNetSession`, `EngineHost`, and `McpServer`) continue to **fail closed** on missing, malformed, or all-zero keys with **zero plaintext fallback**.

## 1. Cryptographic Primitives, Entropy & Monocypher Provenance

| Component | Algorithm / Source | Location |
| :--- | :--- | :--- |
| AEAD Cipher | IETF RFC 8439 ChaCha20-Poly1305 (`crypto_aead_init_ietf` / `crypto_aead_write` / `crypto_aead_read`) | `src/third_party/monocypher/monocypher.c` |
| Key Exchange | RFC 7748 X25519 (`crypto_x25519`, `crypto_x25519_public_key`) with constant-time low-order / all-zero rejection (`crypto_verify32`) | `src/net/vio_net_advanced.cpp` |
| Key Derivation | Keyed BLAKE2b-256 (`crypto_blake2b_keyed_init`) with explicit length-prefixed `(domain, context)` framing | `VioNetCrypto::DeriveSubkey` |
| Secret Zeroization | Constant-time `crypto_wipe` on destructors, move sources, ephemeral keys, handshake keys, and retired epochs | `src/net/vio_net_advanced.cpp`, `src/net/vio_net_replay.cpp`, `src/net/vio_net.cpp` |
| OS CSPRNG | macOS `arc4random_buf`, Windows `BCryptGenRandom(BCRYPT_USE_SYSTEM_PREFERRED_RNG)`, Linux `getrandom` (`ENOSYS` fallback `/dev/urandom`); fail-closed on error | `ooo::FillCryptoRandomBytes` |

### 1.1 Monocypher Provenance & Audit Attribution (`3.1.1` vs `4.0.3`)
- **Vendored Version:** `src/third_party/monocypher/monocypher.c`, `monocypher.h`, and `LICENCE.md` match upstream `LoupVaillant/Monocypher` tag **`4.0.3`** verbatim (dual-licensed CC0-1.0 / BSD-2-Clause).
- **Accurate Audit Scope:** Cure53's published report (`MON-01-report.pdf`, pp. 1–3) audited **Monocypher `3.1.1`**. It does **not** audit or substantiate Monocypher `4.0.3`, and it does **not** certify VioNet's protocol integration.
- **Changes Between `3.1.1` and `4.0.3` Relevant to VioNet:**
  - Monocypher 4.0 replaced the v3 incremental AEAD API (`crypto_lock_aead` / `crypto_unlock_aead` / `crypto_lock_init`) with the v4 context API (`crypto_aead_init_ietf` / `crypto_aead_write` / `crypto_aead_read`) and replaced `crypto_blake2b_general_init` with `crypto_blake2b_keyed_init`.
  - The underlying IETF RFC 8439 ChaCha20-Poly1305, RFC 7748 X25519, and RFC 7693 BLAKE2b algorithms are verified on every CI build against RFC 8439 Section 2.8.2 AEAD vectors, RFC 7748 Section 6.1 X25519 vectors, RFC 7693 Appendix A & Appendix E BLAKE2b unkeyed+keyed self-test vectors, and 7 keyed `VioNetCrypto::DeriveSubkey` golden vectors (`Issue1_MonocypherRfc8439AndX25519KnownAnswers`).
  - Repository owner (`rbgran`) reviewed and accepted the `3.1.1 -> 4.0.3` KAT-verified delta alongside the VioNet `v3` protocol at commit `c29c3bc` (Issue `#1`); this is owner/maintainer sign-off rather than an independent third-party firm audit.

## 2. Wire Formats (Explicit `v3`, Zero Legacy Fallback)

### 2.1 `VioNetCrypto` Record Layer (`kProtocolVersion = 3`)
```
+----------+-----------+-----------+--------------+------------------+-------------+
| Ver (1B) | Dir (1B)  | Epoch(4B) | Counter (8B) | Ciphertext (NB)  | Tag (16B)   |
|   0x03   | 0/1/2     | LE uint32 | LE uint64    | ChaCha20         | Poly1305    |
+----------+-----------+-----------+--------------+------------------+-------------+
|<---------- Authenticated Header (14B) --------->|
```
- **AEAD Nonce (12B):** `(LE32(epoch) || LE64(counter)) XOR BLAKE2b_12(key, "ooo-vionet-iv-v3" || 0x03 || dir || LE32(epoch))`.
- **AEAD AAD:** `Header(14B) || CallerAAD` (binds protocol version, direction, epoch, packet counter, and outer session/driver envelope).
- **Direction Tag (`EVioNetCryptoDirection`):** `0 = Unidirectional`, `1 = ClientToServer`, `2 = ServerToClient`. Reflected or cross-direction packets fail both direction check and MAC verification.
- **Anti-Replay Window:** 64-packet sliding bitmask per epoch (`CheckReplayWindowState` before decrypt; `AcceptNonceInWindowState` strictly **after** Poly1305 verification succeeds). Replay-window and send-counter mutators (`ResetReplayWindow`, `SetSendNonceForTest`) are `private` (restricted to internal lifecycle operations and dedicated friend test access `ooo::VioNetCryptoTestAccess`).
- **Nonce Exhaustion & Auto-Rekey:** `kAutoRekeyPacketThreshold = 2^30`, hard refusal cap `kMaxPacketsPerKey = 2^32`.
- **Copy Prevention & Enforced Non-Evicting Key Lifetime:**
  - `VioNetCrypto` is strictly **move-only** (`copy ctor` and `copy assign` deleted) so live sender counters cannot be cloned.
  - Each `VioNetCrypto` instance enforces a hard, **non-evicting** lifetime ceiling of **`kMaxKeyLifetimeRotations = 256`** key installations/rekeys (`UsedKeyFingerprints_`). No entry is ever evicted; once 256 key tuples have been recorded on a context, further `SetTrafficKey` and `Rekey` calls **fail closed**, requiring a fresh session handshake/context. Within that entire enforced lifetime, reinstalling any previously used `(key, epoch, dir)` tuple (including `K1 -> K2 -> K1` or across `Clear()`) is rejected.

### 2.2 `UVioNetSession` Handshake & Session Framing (`kSessionProtocolVersion = 3`)
- **Outer Envelope (entirely passed as `VioNetCrypto` AAD):**
  - Phase 0 (Handshake): `[1B ver=3][1B phase=0][16B ClientId UUIDv7][16B ConnectSalt]` (`34B`)
  - Phase 1 (Session): `[1B ver=3][1B phase=1][16B ClientId UUIDv7]` (`18B`)
- **Phase-0 Handshake Keys (Directional, Per-Attempt):**
  - `hs_c2s = DeriveSubkey(PSK, "ooo-vionet-hs-c2s-v3", 0x03 || ClientId || ConnectSalt)`
  - `hs_s2c = DeriveSubkey(PSK, "ooo-vionet-hs-s2c-v3", 0x03 || ClientId || ConnectSalt)`
- **Forward-Secret Session Keys (PSK + X25519 Hybrid):**
  - `transcript = 0x03 || SharedDH(32B) || ServerSessionId(16B) || ClientId(16B) || ConnectSalt(16B) || ClientEphPub(32B) || ServerEphPub(32B) || LE64(ClientNonce) || LE64(ServerNonce)`
  - `root = DeriveSubkey(PSK, "ooo-vionet-session-root-v3", transcript)`
  - `c2sKey = DeriveSubkey(root, "ooo-vionet-traffic-c2s-v3", transcript)`
  - `s2cKey = DeriveSubkey(root, "ooo-vionet-traffic-s2c-v3", transcript)`
- **Mutual Confirmation Proofs:**
  - Client sends `ChallengeResponse` containing `DeriveSubkey(c2sKey, "ooo-vionet-challenge-proof-v3", 0x03 || ServerNonce || ServerSessionId || ClientId || ConnectSalt || ClientEphPub || ServerEphPub)` (verified in constant time via `crypto_verify32`).
  - Server sends `Accept` containing `ServerSessionId(16B) || DeriveSubkey(s2cKey, "ooo-vionet-accept-proof-v3", 0x03 || ServerNonce || ServerSessionId || ClientId || ConnectSalt || ClientEphPub || ServerEphPub)` (verified in constant time via `crypto_verify32`).
- **Handshake State Machine, Observed UDP Reply Endpoint & Non-Evicting Salt Ceiling:**
  - Server persists `HandshakeRecvCrypto`, `HandshakeSendCrypto`, and `CachedChallengeBody` per pending `ChallengeSent` peer: duplicate counter `Connect` replays are rejected, legitimate counter-incremented retries resend `CachedChallengeBody` at a strictly incremented `HandshakeSendCrypto` counter (zero nonce reuse, zero DH regeneration), and Phase-0 `Connect` targeting an existing `Connected` or `TimedOut` `ClientId` is rejected.
  - Server UDP replies strictly require observed `recvfrom` source IP and port metadata (`FVioRpcMessage::source_host` / `source_port`) and reject missing endpoint metadata fail-closed with zero fallback to loopback or the client-advertised body port. CI verifies localhost UDP observed-port routing (`Issue1_SessionUdpReplyUsesObservedSourceEndpoint`) and two sequential full UDP sessions on the same client object (`Issue1_SessionConnectSalt8192CeilingAndSequentialUdpReconnect`); off-host and NAT traversal across distinct physical hosts remain unverified until tested off-host.
  - Server `RecentConnectSaltSet_` enforces a hard, **non-evicting** ceiling of **`kMaxConnectSaltsPerServer = 8192`** distinct handshakes per server instance (fail-closed once reached while preserving existing connected sessions; verified in CI by `Issue1_SessionConnectSalt8192CeilingAndSequentialUdpReconnect`).
  - Non-`VioNetFrame` RPCs arriving on session sockets are rejected.
  - Client only accepts `Challenge` in `ConnectSent` and only accepts `Accept` in `ChallengeSent`. Both sides immediately wipe Phase-0 handshake contexts, ephemeral X25519 private keys, and confirmation proofs upon completing the handshake.
- **Confirmed Rekey Lifecycle (`Rekey` / `RekeyAck`):**
  - `RekeyClientSession` rejects overlapping rekeys while a rekey is in flight, encrypts `Rekey(next_epoch, 16B CSPRNG entropy)` under epoch `N`, caches the exact encrypted wire bytes for idempotent zero-nonce-reuse retransmission on packet loss, and ratchets both directional contexts to epoch `N+1` (`"ooo-vionet-rekey-v3"`).
  - Client ratchets on `Rekey(N+1)` and responds with `RekeyAck(N+1)` under `N+1`.
  - Both server and client wipe retired epoch `N` grace keys (`DropPreviousEpochKey()`) once the peer proves transition to `N+1` (either via `RekeyAck` or any authenticated epoch `N+1` frame if `RekeyAck` was dropped).

### 2.3 `UVioNetDriver` Wire Framing (`kDriverProtocolVersion = 3`, Magic `0xEE03`)
```
+------------+----------+----------+------------------+------------------------------+
| Magic (2B) | Ver (1B) | Dir (1B) | CSPRNG Salt(16B) | VioNetCrypto v3 Record       |
|   0xEE03   |   0x03   |  1 / 2   | 128-bit non-zero | AAD = Outer Header (20B)     |
+------------+----------+----------+------------------+------------------------------+
```
- **Directional Subkeys:** `DeriveSubkey(MasterKey, "ooo-drv-c2s-v3" | "ooo-drv-s2c-v3", Salt(16B))`.
- **Fail-Closed Salt Generation:** `GenerateDriverSalt` rejects CSPRNG errors and all-zero outputs (never falls back to a constant salt).
- **Enforced Non-Evicting Salt Lifetime Across Single-Socket, Multi-Client, Rebuilds, Reconnect & Restart:**
  - Single-socket and multi-client modes share a single **driver-scoped, non-evicting** master-key lifetime state: `RetiredRecvSalts_` (`kMaxRetiredSalts = 4096`) and `TxSaltRotationCount_` (`kMaxRetiredSalts = 4096`), plus a latched `bMasterKeyLifetimeExhausted_` flag (`IsMasterKeyLifetimeExhausted()`).
  - No retired salt is ever evicted. Active receive salts across all peers and single-socket endpoints are checked for cross-peer collision and retired into unified `RetiredRecvSalts_` on salt switch, `RemoveClientPeer()`, `CloseUdp()`, and `RebuildDriverCryptoContexts()`.
  - `RebuildDriverCryptoContexts()` (invoked by `SetTransportRole()`, `SetRemoteUdp()` role transitions, `EnableMultiClientServer()`, and `SetEncryptionKey(same_key)`) atomically validates both retired-salt and tx-rotation budgets **before** mutating any live state, failing closed on limit exhaustion.
  - `Rekey()`, `RegisterClientPeer()`, and multi-client UDP auto-registration also enforce `TxSaltRotationCount_ + needed <= kMaxRetiredSalts` and `bMasterKeyLifetimeExhausted_ == false`.
  - If retiring active salts during `RemoveClientPeer()` or `CloseUdp()` would exceed `kMaxRetiredSalts`, `bMasterKeyLifetimeExhausted_` latches `true`, causing `BindUdp()`, `EnableMultiClientServer()`, `DecodeWireBytes()`, and `Rekey()` to fail closed until a **distinct** new 32-byte master key is installed via `SetEncryptionKey()`.
  - Reinstalling the **exact same** master key (`SetEncryptionKey(same_key)`) or disconnecting/rebinding UDP (`CloseUdp()` + `BindUdp()` / `EnableMultiClientServer()`) **preserves** unified `RetiredRecvSalts_`, `TxSaltRotationCount_`, and `bMasterKeyLifetimeExhausted_` across both single-socket and multi-client modes.
  - **Process Restart Boundary:** Because `RetiredRecvSalts_` lives in process memory, a full process restart using a static master key on raw `UVioNetDriver` does not persist prior retired salts. Production deployments MUST either derive/provision fresh per-process master keys on restart or use `UVioNetSession` (whose ephemeral X25519 DH + fresh 128-bit `ConnectSalt` + fresh UUIDv7 `ClientId` provide forward-secret per-connection keys across reconnects and restarts).

## 3. Fail-Closed Mandatory Encryption Enforcement & Gate Architecture

Valid non-zero 256-bit keys and `VioNetCrypto::IsProductionTransportApproved()` (currently `true` via Issue `#1` owner sign-off on `c29c3bc`) are enforced **by default (fail-closed)** across every networking entry point:

| Entry Point | Default Behavior (Valid Key, Approved) | Missing / Malformed / All-Zero Key | Isolated Dev Override (if gate disabled) |
| :--- | :--- | :--- | :--- |
| `UVioNetDriver::BindUdp` / `EnableMultiClientServer` | **Encrypted UDP enabled** (`bRequireProductionApprovedTransport_ = true`) | **Fails closed** (`bAllowInsecurePlaintextForDevelopment_ = false`, `SetEncryptionKey` returns `false`, `Encode/DecodeWireBytes` refuse plaintext over UDP) | `SetAllowUnapprovedDevelopmentTransport(true)` (and explicit `SetAllowInsecurePlaintextForDevelopment(true)` only for internal `UVioNetSession` carrier sockets) |
| `UVioNetSession::StartServerUdp` / `ConnectUdp` | **Encrypted UDP enabled** (`bRequireProductionApprovedTransport_ = true`) | **Fails closed** (`StartServer*` / `Connect*` reject null or all-zero `SharedKey`) | `SetAllowUnapprovedDevelopmentTransport(true)` |
| `EngineHost` (`ooo run --dedicated-server` / `--connect`) | **Encrypted UDP enabled** | **Fails closed** (`RunProject` returns exit code `1`; strict 64-hex non-zero `--net-key` required; zero plaintext fallback) | Explicit CLI flag `--allow-unapproved-dev-net` (`RunOptions::allow_unapproved_dev_net = true`) |
| `McpServer` (`net_start_listen_server` / `net_connect_client`) | **Encrypted UDP enabled** (`{"ok":true,...,"encrypted":true}`) | **Fails closed** (`{"ok":false,"error":...}`; strict 64-hex non-zero `encryption_key_hex` required; zero plaintext fallback) | Explicit JSON parameter `"allow_unapproved_dev_transport": true` |

If `VioNetCrypto::kProductionTransportApproved` is flipped back to `false` (for example during a future protocol revision), all four entry points automatically return to failing closed by default without altering mandatory key enforcement.

## 4. Findings Remediated Prior to Sign-Off

1. **Original Finding (`#1`, PR `#33`):** Replaced custom BLAKE3 stream/MAC cipher, shared bidirectional keys, and same-key rekey counter reset with vendored Monocypher 4.0.3 RFC 8439 ChaCha20-Poly1305 AEAD, X25519 forward-secret handshake, directional keys, AAD binding, and epoch ratcheting.
2. **Internal Adversarial Audit (`v3`, PR `#57`):** Eliminated Phase-0 `Connect`-retry AEAD nonce reuse & DH overwrite; blocked active-session overwrite DoS; upgraded driver salts to 128-bit fail-closed CSPRNG salts with retired-salt replay protection; added mutual server `Accept` proof & immediate Phase-0 key erasure; added `RekeyAck`, idempotent rekey retransmission, overlap refusal, and retired grace-key wipe; made `VioNetCrypto` strictly move-only and removed legacy `SetKey()`.
3. **Follow-Up Source & Test Review Remediations (`#1`, PR `#75` & PR `#77`):**
   - Changed `UVioNetDriver`, `UVioNetSession`, `EngineHost`, and `McpServer` to **fail closed by default** (explicit isolated dev opt-in only) and eliminated plaintext fallback on missing/malformed/all-zero keys, with entry-point regression tests.
   - Eliminated silent FIFO eviction in `VioNetCrypto` (`kMaxKeyLifetimeRotations = 256`), `UVioNetDriver` (unified single-socket & multi-client `kMaxRetiredSalts = 4096` preserved across peer removal, `CloseUdp()`, and atomic `RebuildDriverCryptoContexts()`), and `UVioNetSession` (`kMaxConnectSaltsPerServer = 8192`, verified in CI); restricted `ResetReplayWindow` and `SetSendNonceForTest` to `private` + `VioNetCryptoTestAccess`.
   - Corrected Monocypher audit attribution (distinguishing Cure53's `3.1.1` report from vendored `4.0.3` and VioNet) and added RFC 7693 Appendix A & Appendix E BLAKE2b self-tests plus 7 keyed `DeriveSubkey` golden vectors to CI.
   - Made `UVioNetSession` server UDP reply routing strictly fail-closed on missing `recvfrom` source IP/port metadata (no loopback/body-port fallback) and added real packet-loss `Rekey`-drop, `RekeyAck`-drop, and sequential localhost UDP reconnect tests to CI.

## 5. Sign-Off & Closure Record (Issue `#1`)

1. **Sign-Off Authority:** Repository owner / maintainer (`rbgran`). Explicitly recorded as maintainer/owner sign-off following two rounds of automated adversarial source/test review (`issuecomment-8262372319` and `issuecomment-8263292679`), **not** an independent third-party external security audit firm.
2. **Reviewed Commit SHA:** `c29c3bc` (cumulative remediations across PR `#33`, PR `#57`, PR `#75`, and PR `#77`).
3. **Reviewed Scope:** Both transport paths (`UVioNetSession` + `UVioNetDriver`), `VioNetCrypto`, entry-point gates (`EngineHost::ConfigureAndStartHostNetDriver` + `McpServer` `net_start_listen_server` / `net_connect_client`), and the Monocypher `3.1.1 -> 4.0.3` primitive delta verified via RFC 8439 / RFC 7748 / RFC 7693 KATs.
4. **Findings & Verification:** All findings from the original report and both follow-up adversarial review rounds were remediated and verified by 15/15 `Issue1_` tests across macOS bare-metal Apple Silicon, Linux x64, and Windows DX12 CI.
5. **Explicit Production Decision:** Approved for production by repository owner (`rbgran`), flipping `VioNetCrypto::kProductionTransportApproved` (`IsProductionTransportApproved()`) to `true` while preserving mandatory fail-closed non-zero 256-bit encryption keys (zero plaintext fallback) across all entry points. Cure53 `MON-01` attribution remains scoped strictly to Monocypher `3.1.1`, and off-host/NAT operation across distinct physical hosts remains unverified in CI.

```sh
# 1. Build clean with zero transport warnings
make clean && make -j

# 2. Run all RFC 8439 / RFC 7748 KATs, entry-point gates, lifetime boundary & packet-loss rekey tests
./build/ooo-tests Issue1_

# 3. Run networking, multi-process, and hygiene verification
./build/ooo-tests net_
./build/ooo-tests MultiProc_
make check-hygiene
python3 scripts/check_public_hygiene.py --scan-binary build/ooo --scan-binary build/libooo.dylib --scan-binary build/ooo-tests
```
