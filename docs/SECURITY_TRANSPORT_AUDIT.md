# VioNet v3 Authenticated Transport Security Specification & Audit Dossier

> **Production Approval Gate:** `VioNetCrypto::IsProductionTransportApproved()` returns **`false`** (`kHasIndependentExternalSecurityReview = false`). Underlying cryptographic primitives are provided by verbatim Cure53-audited **Monocypher 4.0.3** (`src/third_party/monocypher/`), and all protocol-integration findings identified during internal adversarial review have been remediated and covered by automated regression tests. Production untrusted-internet deployment remains gated until an **independent human external security audit** signs off on this protocol integration (Issue `#1`).

## 1. Cryptographic Primitives & Entropy

| Component | Algorithm / Source | Location |
| :--- | :--- | :--- |
| AEAD Cipher | IETF RFC 8439 ChaCha20-Poly1305 (`crypto_aead_init_ietf` / `crypto_aead_write` / `crypto_aead_read`) | `src/third_party/monocypher/monocypher.c` |
| Key Exchange | RFC 7748 X25519 (`crypto_x25519`, `crypto_x25519_public_key`) with constant-time low-order / all-zero rejection (`crypto_verify32`) | `src/net/vio_net_advanced.cpp` |
| Key Derivation | Keyed BLAKE2b-256 (`crypto_blake2b_keyed_init`) with explicit length-prefixed `(domain, context)` framing | `VioNetCrypto::DeriveSubkey` |
| Secret Zeroization | Constant-time `crypto_wipe` on destructors, move sources, ephemeral keys, handshake keys, and retired epochs | `src/net/vio_net_advanced.cpp`, `src/net/vio_net_replay.cpp`, `src/net/vio_net.cpp` |
| OS CSPRNG | macOS `arc4random_buf`, Windows `BCryptGenRandom(BCRYPT_USE_SYSTEM_PREFERRED_RNG)`, Linux `getrandom` (`ENOSYS` fallback `/dev/urandom`); fail-closed on error | `ooo::FillCryptoRandomBytes` |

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
- **Anti-Replay Window:** 64-packet sliding bitmask per epoch (`CheckReplayWindowState` before decrypt; `AcceptNonceInWindowState` strictly **after** Poly1305 verification succeeds).
- **Nonce Exhaustion & Auto-Rekey:** `kAutoRekeyPacketThreshold = 2^30`, hard refusal cap `kMaxPacketsPerKey = 2^32`.
- **Copy Prevention & Key-Reuse Guard:** `VioNetCrypto` is strictly **move-only** (`copy ctor` and `copy assign` deleted) so live sender counters cannot be cloned. `SetTrafficKey` records a 16-byte keyed BLAKE2b fingerprint (`"ooo-vionet-keyfp-v3"`) of `(key, epoch, dir)` and rejects reinstalling any previously used tuple (blocking `K1 -> K2 -> K1` nonce reset).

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
- **Handshake State Machine & Key Erasure:**
  - Server persists `HandshakeRecvCrypto`, `HandshakeSendCrypto`, and `CachedChallengeBody` per pending `ChallengeSent` peer: duplicate counter `Connect` replays are rejected, legitimate counter-incremented retries resend `CachedChallengeBody` at a strictly incremented `HandshakeSendCrypto` counter (zero nonce reuse, zero DH regeneration), and Phase-0 `Connect` targeting an existing `Connected` or `TimedOut` `ClientId` is rejected.
  - Client only accepts `Challenge` in `ConnectSent` and only accepts `Accept` in `ChallengeSent`.
  - Both sides immediately wipe Phase-0 handshake contexts, ephemeral X25519 private keys, and confirmation proofs upon completing the handshake.
- **Confirmed Rekey Lifecycle (`Rekey` / `RekeyAck`):**
  - `RekeyClientSession` rejects overlapping rekeys while a rekey is in flight, encrypts `Rekey(next_epoch, 16B CSPRNG entropy)` under epoch `N`, caches the exact encrypted wire bytes for idempotent zero-nonce-reuse retransmission on packet loss, and ratchets both directional contexts to epoch `N+1` (`"ooo-vionet-rekey-v3"`).
  - Client ratchets on `Rekey(N+1)` and responds with `RekeyAck(N+1)` under `N+1`.
  - Both server and client wipe retired epoch `N` grace keys (`DropPreviousEpochKey()`) once the peer proves transition to `N+1`.

### 2.3 `UVioNetDriver` Wire Framing (`kDriverProtocolVersion = 3`, Magic `0xEE03`)
```
+------------+----------+----------+------------------+------------------------------+
| Magic (2B) | Ver (1B) | Dir (1B) | CSPRNG Salt(16B) | VioNetCrypto v3 Record       |
|   0xEE03   |   0x03   |  1 / 2   | 128-bit non-zero | AAD = Outer Header (20B)     |
+------------+----------+----------+------------------+------------------------------+
```
- **Directional Subkeys:** `DeriveSubkey(MasterKey, "ooo-drv-c2s-v3" | "ooo-drv-s2c-v3", Salt(16B))`.
- **Fail-Closed Salt Generation:** `GenerateDriverSalt` rejects CSPRNG errors and all-zero outputs (never falls back to a constant salt).
- **Salt-Oscillation Replay Prevention:** Each peer/driver maintains a retired-salt set (`kMaxRetiredSalts = 4096`). Switching to a new salt retires the previous salt permanently after AEAD verification; any packet referencing a retired salt is immediately rejected.

## 3. Fail-Closed Production Transport Gate

Both `UVioNetSession` and `UVioNetDriver` expose `SetRequireProductionApprovedTransport(bool)`:
- When enabled (`true`) while `VioNetCrypto::IsProductionTransportApproved() == false`, UDP network binding/connection (`StartServerUdp`, `ConnectUdp`, `BindUdp`, `EnableMultiClientServer`) fails closed and returns `false`.
- Flipping `VioNetCrypto::kHasIndependentExternalSecurityReview` to `true` is prohibited until an independent third-party security review completes and is recorded on Issue `#1`.

## 4. Findings Remediated Prior to External Audit

1. **Original Finding (`#1`):** Replaced custom BLAKE3 stream/MAC cipher, shared bidirectional keys, and same-key rekey counter reset with Monocypher 4.0.3 RFC 8439 ChaCha20-Poly1305 AEAD, X25519 forward-secret handshake, directional keys, AAD binding, and epoch ratcheting (PR `#33`).
2. **Follow-Up Internal Adversarial Audit Findings (Remediated in `v3`):**
   - Eliminated Phase-0 `Connect`-retry AEAD nonce reuse and DH overwrite on `UVioNetSession`.
   - Blocked active-session (`Connected` / `TimedOut`) overwrite DoS via Phase-0 `Connect` on `UVioNetSession`.
   - Upgraded `UVioNetDriver` salts from 32-bit (fail-open) to 128-bit fail-closed CSPRNG salts and eliminated salt-oscillation replay window bypass.
   - Added mutual server `Accept` confirmation proof, strict client handshake state checks, and immediate Phase-0 key erasure.
   - Added `RekeyAck`, idempotent lost-`Rekey` retransmission, overlap refusal, automatic rekey threshold, and post-rollover grace-key erasure.
   - Made `VioNetCrypto` strictly move-only, removed legacy `SetKey()`, and added key-tuple fingerprint reuse rejection.

## 5. External Auditor Verification Commands

```sh
# 1. Build clean with zero warnings
make clean && make -j

# 2. Run all RFC 8439 / RFC 7748 KATs and adversarial transport security regression tests
./build/ooo-tests Issue1_

# 3. Run full networking & security suite + repo/binary hygiene checks
./build/ooo-tests net_
make check-hygiene
python3 scripts/check_public_hygiene.py --scan-binary build/ooo --scan-binary build/libooo.dylib --scan-binary build/ooo-tests
```
